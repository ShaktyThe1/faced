"""
ONNX Edge Inference Pipeline
=============================
Provides an alternative face detection and recognition pipeline using ONNX
Runtime, enabling deployment on edge devices (Windows, Mac, Linux) without
requiring dlib compilation.

Architecture
------------
- Cloud mode  : Uses the original dlib-based face_recognition library.
- Edge mode   : Uses ONNX Runtime models for both detection and recognition.
- Hybrid mode : Prefers ONNX if models are available, falls back to dlib.

ONNX Runtime supports multiple execution providers:
- CPUExecutionProvider (all platforms)
- CoreMLExecutionProvider (macOS / Apple Silicon)
- DmlExecutionProvider (Windows DirectML / GPU)
- CUDAExecutionProvider (NVIDIA GPU)

The pipeline automatically selects the best available provider.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from config import settings

logger = logging.getLogger(__name__)

# ── Optional ONNX Runtime import ──────────────────────────────────────────────
try:
    import onnxruntime as ort  # type: ignore[import]
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False

# ── Optional OpenCV import ────────────────────────────────────────────────────
try:
    import cv2  # type: ignore[import]
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False


def _get_providers() -> List[str]:
    """
    Return the best available ONNX Runtime execution providers.

    Priority order:
    1. CoreMLExecutionProvider (Apple Silicon – Mac Mini M4)
    2. DmlExecutionProvider (Windows DirectML GPU)
    3. CUDAExecutionProvider (NVIDIA GPU)
    4. CPUExecutionProvider (universal fallback)
    """
    if not _ONNX_AVAILABLE:
        return []

    available = ort.get_available_providers()
    preferred = [
        "CoreMLExecutionProvider",
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in preferred if p in available]
    if not selected:
        selected = ["CPUExecutionProvider"]
    logger.info("ONNX execution providers: %s", selected)
    return selected


class ONNXFaceDetector:
    """
    Face detection using an ONNX model.

    Expects an ONNX model that takes a preprocessed image tensor and outputs
    bounding boxes in (top, right, bottom, left) format.

    If no model is available, provides a dummy implementation that returns
    empty results (allowing the system to function with face_recognition
    fallback in hybrid mode).
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self._session: Optional[object] = None
        path = model_path or settings.ONNX_FACE_DETECTION_MODEL

        if path and _ONNX_AVAILABLE:
            self._try_load(path)

    def detect(
        self, bgr_frame: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in *bgr_frame*.

        Returns list of (top, right, bottom, left) bounding boxes.
        """
        if self._session is None:
            return []

        try:
            # Preprocess: resize to model input, normalize
            input_meta = self._session.get_inputs()[0]  # type: ignore[union-attr]
            input_name = input_meta.name
            shape = input_meta.shape  # e.g., [1, 3, 640, 640]

            h, w = bgr_frame.shape[:2]

            if _CV2_AVAILABLE:
                resized = cv2.resize(bgr_frame, (shape[3], shape[2]))
            else:
                # Numpy nearest-neighbour resize fallback
                row_idx = (np.arange(shape[2]) * h // shape[2]).astype(int)
                col_idx = (np.arange(shape[3]) * w // shape[3]).astype(int)
                resized = bgr_frame[np.ix_(row_idx, col_idx)]

            # HWC → CHW, normalize to [0,1], add batch dim
            blob = resized.astype(np.float32).transpose(2, 0, 1)[np.newaxis] / 255.0

            outputs = self._session.run(None, {input_name: blob})  # type: ignore[union-attr]

            # Parse outputs (format depends on model architecture)
            return self._parse_detections(outputs, h, w, shape[2], shape[3])
        except Exception as exc:
            logger.warning("ONNX face detection failed: %s", exc)
            return []

    def _parse_detections(
        self,
        outputs: list,
        orig_h: int,
        orig_w: int,
        model_h: int,
        model_w: int,
        confidence_threshold: float = 0.5,
    ) -> List[Tuple[int, int, int, int]]:
        """Parse ONNX model detection outputs into bounding boxes."""
        faces: List[Tuple[int, int, int, int]] = []

        if not outputs or outputs[0].size == 0:
            return faces

        detections = outputs[0]
        # Handle common output shapes
        if detections.ndim == 3:
            detections = detections[0]  # Remove batch dim

        for det in detections:
            if len(det) < 5:
                continue
            score = float(det[4]) if len(det) > 4 else 1.0
            if score < confidence_threshold:
                continue

            # Scale from model coords to original image coords
            x1 = int(det[0] * orig_w / model_w)
            y1 = int(det[1] * orig_h / model_h)
            x2 = int(det[2] * orig_w / model_w)
            y2 = int(det[3] * orig_h / model_h)

            # Convert to (top, right, bottom, left) format
            top = max(0, y1)
            right = min(orig_w, x2)
            bottom = min(orig_h, y2)
            left = max(0, x1)

            if bottom > top and right > left:
                faces.append((top, right, bottom, left))

        return faces

    @property
    def is_available(self) -> bool:
        return self._session is not None

    def _try_load(self, model_path: str) -> None:
        path = Path(model_path)
        if not path.exists():
            logger.warning(
                "ONNX face detection model not found at %s", model_path
            )
            return
        try:
            self._session = ort.InferenceSession(
                str(path), providers=_get_providers()
            )
            logger.info("ONNX face detection model loaded from %s", model_path)
        except Exception as exc:
            logger.error("Failed to load ONNX face detection model: %s", exc)


class ONNXFaceEncoder:
    """
    Face encoding (embedding) using an ONNX model.

    Generates 128-d or 512-d face embeddings compatible with the existing
    vector index for nearest-neighbour matching.
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self._session: Optional[object] = None
        self._embedding_dim: int = 128
        path = model_path or settings.ONNX_FACE_RECOGNITION_MODEL

        if path and _ONNX_AVAILABLE:
            self._try_load(path)

    def encode(
        self,
        bgr_frame: np.ndarray,
        face_locations: List[Tuple[int, int, int, int]],
    ) -> List[np.ndarray]:
        """
        Generate face embeddings for each face location.

        Parameters
        ----------
        bgr_frame : Full image in BGR colour space.
        face_locations : List of (top, right, bottom, left) bounding boxes.

        Returns
        -------
        List of 1-D numpy arrays (face embeddings).
        """
        if self._session is None:
            return []

        encodings: List[np.ndarray] = []
        for top, right, bottom, left in face_locations:
            try:
                face_roi = bgr_frame[top:bottom, left:right]
                if face_roi.size == 0:
                    continue

                input_meta = self._session.get_inputs()[0]  # type: ignore[union-attr]
                input_name = input_meta.name
                target_h = input_meta.shape[2] if len(input_meta.shape) > 2 else 112
                target_w = input_meta.shape[3] if len(input_meta.shape) > 3 else 112

                if _CV2_AVAILABLE:
                    face_resized = cv2.resize(face_roi, (target_w, target_h))
                else:
                    fh, fw = face_roi.shape[:2]
                    row_idx = (np.arange(target_h) * fh // target_h).astype(int)
                    col_idx = (np.arange(target_w) * fw // target_w).astype(int)
                    face_resized = face_roi[np.ix_(row_idx, col_idx)]

                # Normalize and transpose: HWC → CHW
                blob = (
                    face_resized.astype(np.float32).transpose(2, 0, 1)[np.newaxis]
                    / 255.0
                )

                outputs = self._session.run(None, {input_name: blob})  # type: ignore[union-attr]
                embedding = outputs[0].ravel().astype(np.float64)

                # Normalize embedding to unit length (L2 normalization)
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

                encodings.append(embedding)
            except Exception as exc:
                logger.warning("ONNX face encoding failed for a face: %s", exc)

        return encodings

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def is_available(self) -> bool:
        return self._session is not None

    def _try_load(self, model_path: str) -> None:
        path = Path(model_path)
        if not path.exists():
            logger.warning(
                "ONNX face recognition model not found at %s", model_path
            )
            return
        try:
            self._session = ort.InferenceSession(
                str(path), providers=_get_providers()
            )
            # Determine embedding dimension from model output shape
            output_meta = self._session.get_outputs()[0]
            if output_meta.shape and len(output_meta.shape) >= 2:
                self._embedding_dim = output_meta.shape[-1]
            logger.info(
                "ONNX face recognition model loaded from %s (dim=%d)",
                model_path,
                self._embedding_dim,
            )
        except Exception as exc:
            logger.error("Failed to load ONNX face recognition model: %s", exc)


class HybridInferencePipeline:
    """
    Hybrid inference pipeline that selects between ONNX (edge) and
    dlib (cloud) based on model availability and configuration.

    This enables the same codebase to run on:
    - Cloud servers (full dlib + face_recognition)
    - Edge devices like Mac Mini M4 (ONNX Runtime with CoreML)
    - Windows machines (ONNX Runtime with DirectML)
    """

    def __init__(self) -> None:
        self._onnx_detector = ONNXFaceDetector()
        self._onnx_encoder = ONNXFaceEncoder()
        self._mode = settings.INFERENCE_MODE  # "cloud", "edge", "hybrid"

        logger.info(
            "Hybrid inference pipeline: mode=%s, onnx_detector=%s, onnx_encoder=%s",
            self._mode,
            self._onnx_detector.is_available,
            self._onnx_encoder.is_available,
        )

    @property
    def use_onnx(self) -> bool:
        """Whether ONNX inference should be used for the current request."""
        if self._mode == "edge":
            return True
        if self._mode == "hybrid":
            return (
                self._onnx_detector.is_available
                and self._onnx_encoder.is_available
            )
        return False  # "cloud" mode

    @property
    def onnx_detector(self) -> ONNXFaceDetector:
        return self._onnx_detector

    @property
    def onnx_encoder(self) -> ONNXFaceEncoder:
        return self._onnx_encoder

    def get_runtime_info(self) -> dict:
        """Return runtime info about the inference pipeline."""
        providers = []
        if _ONNX_AVAILABLE:
            providers = ort.get_available_providers()

        return {
            "mode": self._mode,
            "onnx_available": _ONNX_AVAILABLE,
            "onnx_providers": providers,
            "onnx_detector_loaded": self._onnx_detector.is_available,
            "onnx_encoder_loaded": self._onnx_encoder.is_available,
            "use_onnx": self.use_onnx,
        }
