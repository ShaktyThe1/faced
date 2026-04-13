"""
Liveness / Anti-Spoofing Checker
=================================
Guards the recognition pipeline against printed-photo and simple replay
attacks.

Two operation modes
-------------------
heuristic (default)
    Uses the Laplacian variance of the face ROI.  Live faces have rich skin
    texture; a flat printout or screen-replay will have much lower high-
    frequency energy → low Laplacian variance → flagged as spoof.

model (optional)
    If ``LIVENESS_MODEL_PATH`` is set and the file exists, a pre-trained
    ONNX binary classifier is loaded.  Input: 64×64 BGR face crop (float32,
    0–255 range), output: a single score in [0, 1] where >0.5 means live.
    Falls back to the heuristic if the model cannot be loaded.

The heuristic is intentionally lightweight so the test suite can run without
any CV or ML dependencies beyond numpy.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from config import settings

logger = logging.getLogger(__name__)

# ── optional heavyweight imports ──────────────────────────────────────────────
try:
    import cv2  # type: ignore[import]
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False

try:
    import onnxruntime as ort  # type: ignore[import]
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False

# Input shape expected by the optional ONNX model
_MODEL_INPUT_SIZE = (64, 64)


class LivenessChecker:
    """
    Lightweight liveness / anti-spoof checker.

    Usage
    -----
    checker = LivenessChecker()
    is_live, score = checker.check(bgr_frame, face_location)
    """

    def __init__(self) -> None:
        self._session: Optional[object] = None  # onnxruntime.InferenceSession or None
        self._use_model = False

        if settings.LIVENESS_MODEL_PATH and _ONNX_AVAILABLE:
            self._try_load_model(settings.LIVENESS_MODEL_PATH)

    def check(
        self,
        bgr_frame: np.ndarray,
        face_location: Tuple[int, int, int, int],
    ) -> Tuple[bool, float]:
        """
        Decide whether the face in *face_location* is live.

        Parameters
        ----------
        bgr_frame:
            Full camera frame in BGR colour order.
        face_location:
            (top, right, bottom, left) bounding box as returned by
            ``face_recognition.face_locations``.

        Returns
        -------
        (is_live, score)
            ``is_live`` is ``True`` when the face passes the liveness test.
            ``score`` is a float in [0, 1] where higher means more live.
        """
        if not settings.LIVENESS_ENABLED:
            return True, 1.0

        top, right, bottom, left = face_location
        # Guard against degenerate bounding boxes
        if bottom <= top or right <= left:
            logger.debug("Liveness: degenerate bounding box – defaulting to live")
            return True, 1.0

        face_roi = bgr_frame[top:bottom, left:right]
        if face_roi.size == 0:
            return True, 1.0

        if self._use_model and self._session is not None:
            return self._model_check(face_roi)

        return self._heuristic_check(face_roi)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _heuristic_check(
        self, face_roi: np.ndarray
    ) -> Tuple[bool, float]:
        """
        Laplacian-variance heuristic.

        A flat, printed face has much lower high-frequency texture than a
        genuine live face.  We compute the variance of the Laplacian response
        on the greyscale ROI and compare it to the configured threshold.
        """
        if _CV2_AVAILABLE:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        else:
            # Pure-numpy fallback (less accurate but dependency-free)
            # Approximate Laplacian via finite differences on the mean channel
            gray = face_roi.mean(axis=2)
            d2y = np.diff(gray, n=2, axis=0)
            d2x = np.diff(gray, n=2, axis=1)
            lap_var = float(d2y.var() + d2x.var())

        threshold = settings.LIVENESS_LAPLACIAN_THRESHOLD
        # Normalise score to [0, 1]: score approaches 1 as variance grows
        score = min(1.0, lap_var / (threshold * 4.0))
        is_live = lap_var >= threshold
        logger.debug(
            "Liveness heuristic: lap_var=%.2f threshold=%.2f is_live=%s",
            lap_var, threshold, is_live,
        )
        return is_live, score

    def _model_check(
        self, face_roi: np.ndarray
    ) -> Tuple[bool, float]:
        """Run the ONNX model on the face ROI."""
        try:
            if _CV2_AVAILABLE:
                resized = cv2.resize(face_roi, _MODEL_INPUT_SIZE)
            else:
                # Fallback resize via numpy (nearest-neighbour)
                h, w = face_roi.shape[:2]
                nh, nw = _MODEL_INPUT_SIZE
                row_idx = (np.arange(nh) * h // nh).astype(int)
                col_idx = (np.arange(nw) * w // nw).astype(int)
                resized = face_roi[np.ix_(row_idx, col_idx)]

            inp = resized.astype(np.float32)[np.newaxis]  # (1, H, W, 3)
            input_name = self._session.get_inputs()[0].name  # type: ignore[union-attr]
            score_raw = float(
                self._session.run(None, {input_name: inp})[0].ravel()[0]  # type: ignore[union-attr]
            )
            score = max(0.0, min(1.0, score_raw))
            is_live = score > 0.5
            logger.debug("Liveness model score=%.4f is_live=%s", score, is_live)
            return is_live, score
        except Exception as exc:
            logger.warning("Liveness model inference failed (%s) – falling back to heuristic", exc)
            return self._heuristic_check(face_roi)

    def _try_load_model(self, model_path: str) -> None:
        from pathlib import Path

        path = Path(model_path)
        if not path.exists():
            logger.warning(
                "Liveness model not found at %s – using heuristic only.", model_path
            )
            return
        try:
            self._session = ort.InferenceSession(  # type: ignore[assignment]
                str(path), providers=["CPUExecutionProvider"]
            )
            self._use_model = True
            logger.info("Liveness model loaded from %s", model_path)
        except Exception as exc:
            logger.error("Failed to load liveness model: %s – using heuristic only.", exc)
