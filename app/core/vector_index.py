"""
Vector Index for Face Matching
================================
Provides an abstraction layer around face-embedding nearest-neighbour search.

Two backends
------------
FaissIndex (preferred)
    Uses ``faiss-cpu`` for fast approximate nearest-neighbour search.
    Falls back to ``LinearIndex`` if faiss is unavailable or disabled via
    ``VECTOR_INDEX_USE_FAISS = False``.

LinearIndex (fallback)
    Delegates to ``face_recognition.face_distance`` – the same linear scan
    used in the original implementation, guaranteeing identical results and
    full backward compatibility.

The ``build_index`` factory chooses the best available backend at runtime.

Distance convention
-------------------
Both backends return the *same* distance metric as ``face_recognition.face_distance``:
L2 Euclidean distance in [0, ∞).  A distance ≤ ``FACE_RECOGNITION_TOLERANCE``
(default 0.55) indicates a match.

Note: FAISS ``IndexFlatL2`` stores and returns *squared* L2 distances (D²).
``FaissIndex`` converts by taking ``sqrt`` before returning so the result is
directly comparable to the tolerance threshold.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Tuple

import numpy as np

from config import settings

if TYPE_CHECKING:
    from app.core.face_recognition_pipeline import EncodingsStore

logger = logging.getLogger(__name__)

# ── optional FAISS import ─────────────────────────────────────────────────────
try:
    import faiss  # type: ignore[import]
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False


class VectorIndex(ABC):
    """Abstract interface for face-embedding nearest-neighbour search."""

    @abstractmethod
    def search(self, encoding: np.ndarray) -> Tuple[int, float]:
        """
        Find the closest known encoding to *encoding*.

        Returns
        -------
        (best_index, best_distance)
            ``best_index`` is the position in the ``EncodingsStore`` lists.
            ``best_distance`` is the L2 Euclidean distance (same scale as
            ``face_recognition.face_distance``).
        """

    @abstractmethod
    def rebuild(self, store: "EncodingsStore") -> None:
        """Rebuild the index from *store* after encodings change."""


# ── Linear (fallback) backend ─────────────────────────────────────────────────

class LinearIndex(VectorIndex):
    """
    Brute-force linear scan using ``face_recognition.face_distance``.

    This is the original matching strategy; it is always available and
    produces bit-identical results to the pre-refactor code.
    """

    def __init__(self, store: "EncodingsStore") -> None:
        self._store = store

    def search(self, encoding: np.ndarray) -> Tuple[int, float]:
        if not self._store.encodings:
            return 0, float("inf")

        try:
            import face_recognition  # type: ignore[import]
            distances = face_recognition.face_distance(self._store.encodings, encoding)
        except ImportError:
            # Numpy fallback when face_recognition is mocked / unavailable
            matrix = np.vstack(self._store.encodings)
            distances = np.linalg.norm(matrix - encoding, axis=1)

        best_idx = int(np.argmin(distances))
        return best_idx, float(distances[best_idx])

    def rebuild(self, store: "EncodingsStore") -> None:
        self._store = store


# ── FAISS backend ─────────────────────────────────────────────────────────────

class FaissIndex(VectorIndex):
    """
    FAISS flat L2 index for O(n) exact nearest-neighbour search (with fast
    SIMD vectorisation).

    For very large stores (> ~10 k faces) consider switching to
    ``IndexIVFFlat`` for sub-linear search; flat L2 is sufficient for typical
    deployments.
    """

    _DIM = 128  # dlib face embedding dimensionality

    def __init__(self, store: "EncodingsStore") -> None:
        self._store = store
        self._index = faiss.IndexFlatL2(self._DIM)
        self._build(store)

    def _build(self, store: "EncodingsStore") -> None:
        self._index.reset()
        if store.encodings:
            matrix = np.vstack(store.encodings).astype(np.float32)
            self._index.add(matrix)
        logger.debug("FAISS index rebuilt with %d vectors", self._index.ntotal)

    def search(self, encoding: np.ndarray) -> Tuple[int, float]:
        if self._index.ntotal == 0:
            return 0, float("inf")

        query = encoding.astype(np.float32).reshape(1, -1)
        # FAISS returns squared L2 distances; convert to L2 distance
        distances_sq, indices = self._index.search(query, k=1)
        best_dist = float(np.sqrt(max(0.0, distances_sq[0, 0])))
        best_idx = int(indices[0, 0])
        return best_idx, best_dist

    def rebuild(self, store: "EncodingsStore") -> None:
        self._store = store
        self._build(store)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_index(store: "EncodingsStore") -> VectorIndex:
    """
    Return the best available :class:`VectorIndex` for *store*.

    Selection priority:
    1. ``FaissIndex``  – when faiss-cpu is installed **and**
       ``VECTOR_INDEX_USE_FAISS`` is ``True``.
    2. ``LinearIndex`` – always available fallback.
    """
    if _FAISS_AVAILABLE and settings.VECTOR_INDEX_USE_FAISS:
        logger.debug("Using FAISS vector index for face matching.")
        return FaissIndex(store)

    logger.debug("Using linear vector index for face matching.")
    return LinearIndex(store)
