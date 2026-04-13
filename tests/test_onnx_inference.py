"""
Tests for ONNX inference pipeline.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestONNXFaceDetector:
    """Test ONNX face detection (without requiring actual ONNX models)."""

    def test_detector_without_model_returns_empty(self):
        from app.core.onnx_inference import ONNXFaceDetector

        detector = ONNXFaceDetector(model_path="")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = detector.detect(frame)
        assert faces == []
        assert detector.is_available is False

    def test_detector_with_missing_model_returns_empty(self):
        from app.core.onnx_inference import ONNXFaceDetector

        detector = ONNXFaceDetector(model_path="/nonexistent/model.onnx")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = detector.detect(frame)
        assert faces == []

    def test_parse_detections_empty(self):
        from app.core.onnx_inference import ONNXFaceDetector

        detector = ONNXFaceDetector(model_path="")
        result = detector._parse_detections(
            outputs=[np.array([])],
            orig_h=480,
            orig_w=640,
            model_h=640,
            model_w=640,
        )
        assert result == []

    def test_parse_detections_valid(self):
        from app.core.onnx_inference import ONNXFaceDetector

        detector = ONNXFaceDetector(model_path="")
        # Simulated detection: [x1, y1, x2, y2, score]
        detections = np.array([[100, 100, 200, 200, 0.95]])
        result = detector._parse_detections(
            outputs=[detections],
            orig_h=480,
            orig_w=640,
            model_h=640,
            model_w=640,
        )
        assert len(result) == 1
        top, right, bottom, left = result[0]
        assert top >= 0
        assert left >= 0
        assert bottom > top
        assert right > left

    def test_parse_detections_low_confidence_filtered(self):
        from app.core.onnx_inference import ONNXFaceDetector

        detector = ONNXFaceDetector(model_path="")
        detections = np.array([[100, 100, 200, 200, 0.1]])  # low confidence
        result = detector._parse_detections(
            outputs=[detections],
            orig_h=480,
            orig_w=640,
            model_h=640,
            model_w=640,
            confidence_threshold=0.5,
        )
        assert result == []


class TestONNXFaceEncoder:
    """Test ONNX face encoding (without requiring actual ONNX models)."""

    def test_encoder_without_model_returns_empty(self):
        from app.core.onnx_inference import ONNXFaceEncoder

        encoder = ONNXFaceEncoder(model_path="")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        encodings = encoder.encode(frame, [(100, 200, 200, 100)])
        assert encodings == []
        assert encoder.is_available is False

    def test_encoder_embedding_dim_default(self):
        from app.core.onnx_inference import ONNXFaceEncoder

        encoder = ONNXFaceEncoder(model_path="")
        assert encoder.embedding_dim == 128


class TestHybridInferencePipeline:
    """Test the hybrid inference pipeline mode selection."""

    def test_cloud_mode(self):
        with patch("app.core.onnx_inference.settings") as mock_settings:
            mock_settings.INFERENCE_MODE = "cloud"
            mock_settings.ONNX_FACE_DETECTION_MODEL = ""
            mock_settings.ONNX_FACE_RECOGNITION_MODEL = ""

            from app.core.onnx_inference import HybridInferencePipeline
            pipeline = HybridInferencePipeline()
            assert pipeline.use_onnx is False

    def test_edge_mode(self):
        with patch("app.core.onnx_inference.settings") as mock_settings:
            mock_settings.INFERENCE_MODE = "edge"
            mock_settings.ONNX_FACE_DETECTION_MODEL = ""
            mock_settings.ONNX_FACE_RECOGNITION_MODEL = ""

            from app.core.onnx_inference import HybridInferencePipeline
            pipeline = HybridInferencePipeline()
            assert pipeline.use_onnx is True

    def test_runtime_info(self):
        with patch("app.core.onnx_inference.settings") as mock_settings:
            mock_settings.INFERENCE_MODE = "cloud"
            mock_settings.ONNX_FACE_DETECTION_MODEL = ""
            mock_settings.ONNX_FACE_RECOGNITION_MODEL = ""

            from app.core.onnx_inference import HybridInferencePipeline
            pipeline = HybridInferencePipeline()
            info = pipeline.get_runtime_info()
            assert "mode" in info
            assert "onnx_available" in info
            assert "use_onnx" in info
