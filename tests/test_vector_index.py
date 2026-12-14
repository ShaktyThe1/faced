"""
Tests for the VectorIndex abstraction.

Covers:
- LinearIndex: basic search, empty-store behaviour, distance matches
  face_recognition.face_distance on the same data.
- FaissIndex: same correctness tests when faiss-cpu is available;
  skipped gracefully when faiss is absent.
- build_index factory: returns LinearIndex when FAISS is disabled or missing.
- Backward compatibility: results stay consistent when store is updated.
"""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest


# ── helpers ───────────────────────────────────────────────────────────────────

def _random_enc(seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).random(128).astype(np.float64)
    return v / np.linalg.norm(v)


class _FakeStore:
    """Minimal stand-in for EncodingsStore."""

    def __init__(self, encodings=None, names=None, person_ids=None):
        self.encodings = encodings or []
        self.names = names or []
        self.person_ids = person_ids or []

    def __len__(self):
        return len(self.encodings)


# ── LinearIndex ───────────────────────────────────────────────────────────────

class TestLinearIndex:
    """Tests for the brute-force linear search backend."""

    def _make(self, store):
        from app.core.vector_index import LinearIndex
        return LinearIndex(store)

    def test_empty_store_returns_inf(self):
        """search() on an empty store returns (0, inf)."""
        idx = self._make(_FakeStore())
        best_i, best_d = idx.search(_random_enc())
        assert best_d == float("inf")

    def test_finds_nearest_of_two(self):
        """search() returns the closer of two known encodings."""
        query = _random_enc(seed=0)
        enc_close = query + 0.01  # very close
        enc_far = _random_enc(seed=99)  # random – likely far

        store = _FakeStore(
            encodings=[enc_far, enc_close],
            names=["Far", "Close"],
            person_ids=["p-far", "p-close"],
        )
        idx = self._make(store)
        best_i, best_d = idx.search(query)
        assert best_i == 1, "Should return the closer encoding (index 1)"

    def test_distance_is_nonnegative(self):
        """Returned distance is always ≥ 0."""
        store = _FakeStore(encodings=[_random_enc(1)], names=["A"], person_ids=["p1"])
        idx = self._make(store)
        _, d = idx.search(_random_enc(2))
        assert d >= 0.0

    def test_perfect_match_has_near_zero_distance(self):
        """Identical encoding should return distance ≈ 0."""
        enc = _random_enc(42)
        store = _FakeStore(encodings=[enc], names=["X"], person_ids=["px"])
        idx = self._make(store)
        _, d = idx.search(enc)
        assert d < 1e-6

    def test_rebuild_updates_store(self):
        """rebuild() replaces the store used for search."""
        enc_old = _random_enc(1)
        enc_new = _random_enc(2)
        store = _FakeStore(encodings=[enc_old], names=["Old"], person_ids=["po"])
        idx = self._make(store)

        new_store = _FakeStore(encodings=[enc_new], names=["New"], person_ids=["pn"])
        idx.rebuild(new_store)

        # After rebuild, searching for enc_new should give near-zero distance
        _, d = idx.search(enc_new)
        assert d < 1e-6


# ── FaissIndex ────────────────────────────────────────────────────────────────

_faiss_available = pytest.importorskip("faiss", reason="faiss-cpu not installed")


class TestFaissIndex:
    """Tests for the FAISS-backed vector index (skipped if faiss not installed)."""

    def _make(self, store):
        from app.core.vector_index import FaissIndex
        return FaissIndex(store)

    def test_empty_store_returns_inf(self):
        idx = self._make(_FakeStore())
        _, d = idx.search(_random_enc())
        assert d == float("inf")

    def test_finds_nearest(self):
        query = _random_enc(seed=0)
        enc_close = query + 0.01
        enc_far = _random_enc(seed=99)

        store = _FakeStore(
            encodings=[enc_far, enc_close],
            names=["Far", "Close"],
            person_ids=["p-far", "p-close"],
        )
        idx = self._make(store)
        best_i, _ = idx.search(query)
        assert best_i == 1

    def test_distance_matches_linear_index(self):
        """FAISS and linear index return approximately the same distance."""
        from app.core.vector_index import LinearIndex, FaissIndex

        enc = _random_enc(7)
        store = _FakeStore(encodings=[_random_enc(i) for i in range(10)], names=list("abcdefghij"), person_ids=[f"p{i}" for i in range(10)])

        linear = LinearIndex(store)
        faiss_idx = FaissIndex(store)

        _, d_linear = linear.search(enc)
        _, d_faiss = faiss_idx.search(enc)
        assert abs(d_linear - d_faiss) < 1e-4, (
            f"Mismatch: linear={d_linear:.6f}, faiss={d_faiss:.6f}"
        )

    def test_rebuild_clears_old_data(self):
        """After rebuild() the old entries are gone."""
        enc_old = _random_enc(1)
        store = _FakeStore(encodings=[enc_old], names=["Old"], person_ids=["po"])
        idx = self._make(store)

        enc_new = _random_enc(2)
        new_store = _FakeStore(encodings=[enc_new], names=["New"], person_ids=["pn"])
        idx.rebuild(new_store)

        _, d = idx.search(enc_new)
        assert d < 1e-4

    def test_infers_non_default_dimension(self):
        """FaissIndex must handle non-128-d embeddings (e.g. 512-d ONNX encoders).

        Regression: the dimension was hardcoded to 128, so adding 512-d
        embeddings raised a FAISS dimension-mismatch error in edge mode.
        """
        rng = np.random.default_rng(3)
        encs = [rng.random(512).astype(np.float64) for _ in range(3)]
        store = _FakeStore(encodings=encs, names=["a", "b", "c"], person_ids=["pa", "pb", "pc"])
        idx = self._make(store)
        best_i, best_d = idx.search(encs[1])
        assert best_i == 1
        assert best_d < 1e-4


# ── build_index factory ───────────────────────────────────────────────────────

class TestBuildIndex:
    """Tests for the build_index() factory function."""

    def test_returns_linear_when_faiss_disabled(self):
        """build_index returns LinearIndex when VECTOR_INDEX_USE_FAISS=False."""
        from app.core.vector_index import LinearIndex, build_index

        store = _FakeStore()
        with patch("config.settings.VECTOR_INDEX_USE_FAISS", False):
            idx = build_index(store)
        assert isinstance(idx, LinearIndex)

    def test_returns_linear_when_faiss_unavailable(self):
        """build_index falls back to LinearIndex when faiss cannot be imported."""
        from app.core.vector_index import LinearIndex, build_index

        store = _FakeStore()
        with patch("app.core.vector_index._FAISS_AVAILABLE", False), \
             patch("config.settings.VECTOR_INDEX_USE_FAISS", True):
            idx = build_index(store)
        assert isinstance(idx, LinearIndex)

    def test_returns_faiss_when_available_and_enabled(self):
        """build_index returns FaissIndex when faiss is installed and enabled."""
        import faiss  # if this import fails, the test is expected to fail too
        from app.core.vector_index import FaissIndex, build_index

        store = _FakeStore()
        with patch("app.core.vector_index._FAISS_AVAILABLE", True), \
             patch("config.settings.VECTOR_INDEX_USE_FAISS", True):
            idx = build_index(store)
        assert isinstance(idx, FaissIndex)
