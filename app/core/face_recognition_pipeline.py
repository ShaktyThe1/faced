"""
Face Recognition Pipeline
=========================
Handles:
- Loading / persisting face encodings
- Detecting faces in a frame
- Identifying faces against known encodings
- Registering new persons

Tech stack:
  - face_recognition (dlib under the hood, fast CPU inference)
  - OpenCV for frame I/O
  - numpy for array math

Design decisions
----------------
All encodings are stored in a single `.pkl` file next to individual face images.
The pkl file is reloaded lazily when the mtime changes, so hot-updates work
without restarting the server.
"""
from __future__ import annotations

import logging
import os
import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from app.core.onnx_inference import HybridInferencePipeline

try:
    import cv2  # type: ignore[import]
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False

try:
    import face_recognition  # type: ignore[import]
    _FACE_RECOGNITION_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FACE_RECOGNITION_AVAILABLE = False

import numpy as np

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """Result for a single face detected in a frame."""

    face_location: Tuple[int, int, int, int]  # top, right, bottom, left
    name: str                                  # "Unknown" if not recognised
    person_id: Optional[str]                   # None if unknown
    confidence: float                          # 0.0 – 1.0 (1 = perfect match)
    is_live: bool = True                       # False → likely spoof / replay
    liveness_score: float = 1.0               # heuristic score (higher = more live)


@dataclass
class EncodingsStore:
    """In-memory cache of all registered face encodings."""

    encodings: List[np.ndarray] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    person_ids: List[str] = field(default_factory=list)
    mtime: float = 0.0

    def __len__(self) -> int:
        return len(self.encodings)


class FaceRecognitionPipeline:
    """
    Thread-safe face recognition pipeline.

    Usage
    -----
    pipeline = FaceRecognitionPipeline()
    results = pipeline.process_frame(bgr_frame)
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._store = EncodingsStore()
        self._encodings_path = settings.ENCODINGS_DIR / settings.ENCODINGS_FILE
        self._load_encodings()

        # Lazy import to keep circular-dependency risk low
        from app.core.liveness import LivenessChecker
        from app.core.vector_index import build_index
        self._liveness = LivenessChecker()
        self._index = build_index(self._store)
        # Created lazily on first ONNX-mode frame so cloud deployments never
        # pay the ONNX Runtime initialisation cost.
        self._hybrid: Optional["HybridInferencePipeline"] = None

    # ── Public API ─────────────────────────────────────────────────────────

    def process_frame(self, bgr_frame: np.ndarray) -> List[RecognitionResult]:
        """
        Detect and recognise all faces in *bgr_frame*.

        Parameters
        ----------
        bgr_frame:
            Frame read by OpenCV (BGR colour space).

        Returns
        -------
        List of :class:`RecognitionResult`.
        """
        self._maybe_reload_encodings()

        if self._use_onnx():
            # Edge / hybrid mode: ONNX Runtime detection + encoding
            locations = self._hybrid.onnx_detector.detect(bgr_frame)  # type: ignore[union-attr]
            if not locations:
                return []
            encodings = self._hybrid.onnx_encoder.encode(bgr_frame, locations)  # type: ignore[union-attr]
        else:
            if not (_CV2_AVAILABLE and _FACE_RECOGNITION_AVAILABLE):
                raise RuntimeError(
                    "dlib/face_recognition not available and ONNX models are not "
                    "configured – cannot run face recognition. Install "
                    "face-recognition or set INFERENCE_MODE=edge with ONNX models."
                )
            # face_recognition works with RGB
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

            # Detect face bounding boxes
            locations = face_recognition.face_locations(
                rgb,
                number_of_times_to_upsample=settings.FACE_UPSAMPLING,
                model=settings.FACE_DETECTION_MODEL,
            )
            if not locations:
                return []

            # Compute 128-d embeddings for each face
            encodings = face_recognition.face_encodings(rgb, locations)

        results: List[RecognitionResult] = []
        for location, encoding in zip(locations, encodings):
            name, person_id, confidence = self._match(encoding)

            # Liveness check on the face region of interest
            is_live, liveness_score = self._liveness.check(bgr_frame, location)

            results.append(
                RecognitionResult(
                    face_location=location,
                    name=name,
                    person_id=person_id,
                    confidence=confidence,
                    is_live=is_live,
                    liveness_score=liveness_score,
                )
            )
        return results

    def register_face(
        self,
        bgr_frame: np.ndarray,
        name: str,
        person_id: str,
    ) -> bool:
        """
        Extract a face from *bgr_frame* and add it to the encodings store.

        Returns True on success, False if no face was detected.
        """
        with self._lock:
            if self._use_onnx():
                locations = self._hybrid.onnx_detector.detect(bgr_frame)  # type: ignore[union-attr]
                if not locations:
                    logger.warning("register_face: no face detected in frame for person '%s'", name)
                    return False
                encodings = self._hybrid.onnx_encoder.encode(bgr_frame, [locations[0]])  # type: ignore[union-attr]
                if not encodings:
                    logger.warning("register_face: failed to encode face for person '%s'", name)
                    return False
                encoding = encodings[0]
            else:
                rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                locations = face_recognition.face_locations(rgb)
                if not locations:
                    logger.warning("register_face: no face detected in frame for person '%s'", name)
                    return False

                # Use the first (largest) face only
                encoding = face_recognition.face_encodings(rgb, [locations[0]])[0]

            self._store.encodings.append(encoding)
            self._store.names.append(name)
            self._store.person_ids.append(person_id)

            self._save_encodings()
        logger.info("Registered face for '%s' (id=%s)", name, person_id)
        return True

    def register_face_from_file(
        self,
        image_path: str | Path,
        name: str,
        person_id: str,
    ) -> bool:
        """Load an image file and register the face in it."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.register_face(img, name, person_id)

    def remove_person(self, person_id: str) -> int:
        """Remove all encodings for *person_id*. Returns how many were removed."""
        with self._lock:
            indices = [i for i, pid in enumerate(self._store.person_ids) if pid == person_id]
            for i in reversed(indices):
                del self._store.encodings[i]
                del self._store.names[i]
                del self._store.person_ids[i]
            if indices:
                self._save_encodings()
        return len(indices)

    def reload(self) -> None:
        """Force reload of encodings from disk."""
        self._load_encodings(force=True)

    def known_count(self) -> int:
        """Number of known face encodings currently loaded."""
        return len(self._store)

    # ── Private helpers ─────────────────────────────────────────────────────

    def _match(
        self, encoding: np.ndarray
    ) -> Tuple[str, Optional[str], float]:
        """
        Compare *encoding* against the store using the vector index.

        Returns (name, person_id, confidence).
        Confidence is 1 - distance (higher = more similar).
        """
        with self._lock:
            if not self._store.encodings:
                return "Unknown", None, 0.0

            best_idx, best_dist = self._index.search(encoding)

            if best_dist > settings.FACE_RECOGNITION_TOLERANCE:
                return "Unknown", None, max(0.0, 1.0 - best_dist)

            confidence = max(0.0, 1.0 - best_dist)
            return (
                self._store.names[best_idx],
                self._store.person_ids[best_idx],
                confidence,
            )

    def _use_onnx(self) -> bool:
        """Whether to run ONNX inference for this frame (edge/hybrid mode)."""
        if settings.INFERENCE_MODE == "cloud":
            return False
        if self._hybrid is None:
            from app.core.onnx_inference import HybridInferencePipeline
            self._hybrid = HybridInferencePipeline()
        return self._hybrid.use_onnx

    def _load_encodings(self, force: bool = False) -> None:
        if not self._encodings_path.exists():
            logger.info("No encodings file found at %s – starting fresh.", self._encodings_path)
            return

        mtime = self._encodings_path.stat().st_mtime
        if not force and mtime == self._store.mtime:
            return  # nothing changed

        try:
            data = self._read_encodings_file()
            with self._lock:
                self._store.encodings = data.get("encodings", [])
                self._store.names = data.get("names", [])
                self._store.person_ids = data.get("person_ids", [])
                self._store.mtime = mtime
                # Rebuild the vector index after loading new encodings
                if hasattr(self, "_index"):
                    from app.core.vector_index import build_index
                    self._index = build_index(self._store)
            logger.info(
                "Loaded %d face encodings from %s",
                len(self._store),
                self._encodings_path,
            )
        except Exception as exc:
            logger.error("Failed to load encodings: %s", exc)

    def _maybe_reload_encodings(self) -> None:
        """Reload only when the file on disk has changed."""
        if self._encodings_path.exists():
            mtime = self._encodings_path.stat().st_mtime
            if mtime != self._store.mtime:
                self._load_encodings()

    def _save_encodings(self) -> None:
        data = {
            "encodings": self._store.encodings,
            "names": self._store.names,
            "person_ids": self._store.person_ids,
        }
        self._write_encodings_file(data)
        with self._lock:
            self._store.mtime = self._encodings_path.stat().st_mtime
            # Rebuild vector index to reflect new encodings
            from app.core.vector_index import build_index
            self._index = build_index(self._store)
        logger.debug("Saved %d encodings to %s", len(self._store), self._encodings_path)

    # ── Encodings file I/O (encrypted at rest when available) ────────────────

    def _read_encodings_file(self) -> dict:
        """Read the encodings file, decrypting when it is encrypted at rest."""
        if self._crypto_enabled():
            from app.core.secure_store import load_encodings
            return load_encodings(self._encodings_path)
        with open(self._encodings_path, "rb") as fh:
            return pickle.load(fh)

    def _write_encodings_file(self, data: dict) -> None:
        """Write the encodings file, encrypted at rest when available."""
        if self._crypto_enabled():
            from app.core.secure_store import save_encodings
            save_encodings(self._encodings_path, data)
            return
        self._encodings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._encodings_path.with_suffix(".tmp")
        with open(tmp_path, "wb") as fh:
            pickle.dump(data, fh)
        os.replace(tmp_path, self._encodings_path)  # atomic rename

    @staticmethod
    def _crypto_enabled() -> bool:
        try:
            from app.core.secure_store import _CRYPTO_AVAILABLE
            return bool(_CRYPTO_AVAILABLE)
        except Exception:
            return False


# ── Shared singleton ──────────────────────────────────────────────────────────
# The API layer (persons, websocket) and the per-camera processing workers all
# share one pipeline instance so face encodings are loaded in memory exactly
# once, and registrations are visible to every consumer immediately.

_shared_pipeline: Optional["FaceRecognitionPipeline"] = None
_shared_lock = threading.Lock()


def get_pipeline() -> FaceRecognitionPipeline:
    """Return the process-wide shared :class:`FaceRecognitionPipeline`."""
    global _shared_pipeline
    if _shared_pipeline is None:
        with _shared_lock:
            if _shared_pipeline is None:
                _shared_pipeline = FaceRecognitionPipeline()
    return _shared_pipeline


def draw_recognition_results(
    frame: np.ndarray,
    results: List[RecognitionResult],
    is_tagged: Optional[Callable[[Optional[str]], bool]] = None,
) -> np.ndarray:
    """
    Draw bounding boxes and name labels onto *frame* (in-place).

    Parameters
    ----------
    is_tagged:
        Optional predicate receiving a ``person_id`` and returning True when
        that person is currently tagged.  Tagged persons get a highlighted
        (cyan) box with a "★ TAGGED" badge so they stand out on screen.

    Returns the annotated frame.
    """
    if not _CV2_AVAILABLE:
        return frame
    for res in results:
        top, right, bottom, left = res.face_location
        tagged = is_tagged is not None and is_tagged(res.person_id)
        if tagged:
            color = (255, 255, 0)  # cyan for tagged persons
        elif not res.is_live:
            color = (0, 165, 255)  # orange for spoof
        elif res.name != "Unknown":
            color = (0, 255, 0)    # green for known live
        else:
            color = (0, 0, 255)    # red for unknown
        thickness = 3 if tagged else 2
        cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
        label = f"{res.name} ({res.confidence:.0%})"
        if not res.is_live:
            label += " [SPOOF?]"
        if tagged:
            label = f"* TAGGED: {label}"
        cv2.rectangle(frame, (left, bottom - 25), (right, bottom), color, cv2.FILLED)
        cv2.putText(
            frame,
            label,
            (left + 4, bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0) if tagged else (255, 255, 255),
            1,
        )
        if tagged:
            # Badge above the box so the tagged person is visible at a glance
            cv2.rectangle(frame, (left, top - 22), (left + 90, top), color, cv2.FILLED)
            cv2.putText(
                frame,
                "* TAGGED",
                (left + 4, top - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
            )
    return frame
