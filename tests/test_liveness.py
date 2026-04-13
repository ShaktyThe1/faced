"""
Tests for the LivenessChecker.

These tests cover:
- Heuristic path (Laplacian-variance) with cv2 mocked to control the result.
- Liveness disabled via settings flag.
- Degenerate bounding boxes (zero-area ROI).
- Model-based path stays out-of-scope here (requires actual ONNX file).
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _blank_frame(h: int = 120, w: int = 160) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _face_location() -> tuple:
    """Return a valid (top, right, bottom, left) bounding box."""
    return (10, 110, 80, 10)  # 70px tall, 100px wide


class TestLivenessChecker:
    """Unit tests for LivenessChecker."""

    def _make_checker(self):
        from app.core.liveness import LivenessChecker
        return LivenessChecker()

    # ── disabled ──────────────────────────────────────────────────────────────

    def test_disabled_always_live(self):
        """When LIVENESS_ENABLED=False every face is considered live."""
        with patch("config.settings.LIVENESS_ENABLED", False):
            checker = self._make_checker()
            is_live, score = checker.check(_blank_frame(), _face_location())
        assert is_live is True
        assert score == 1.0

    # ── heuristic (cv2 path) ──────────────────────────────────────────────────

    def test_high_variance_is_live(self):
        """High Laplacian variance → face is considered live."""
        # Make cv2.Laplacian return an array with high variance
        high_var_arr = np.random.default_rng(1).standard_normal((70, 100)) * 100.0
        with patch("config.settings.LIVENESS_ENABLED", True), \
             patch("config.settings.LIVENESS_LAPLACIAN_THRESHOLD", 40.0), \
             patch("app.core.liveness._CV2_AVAILABLE", True), \
             patch("app.core.liveness.cv2") as mock_cv2:
            mock_cv2.COLOR_BGR2GRAY = 6
            mock_cv2.CV_64F = 6
            mock_cv2.cvtColor.return_value = np.zeros((70, 100), dtype=np.uint8)
            mock_cv2.Laplacian.return_value = high_var_arr

            checker = self._make_checker()
            is_live, score = checker.check(_blank_frame(), _face_location())

        assert is_live is True
        assert score > 0.0

    def test_low_variance_is_spoof(self):
        """Low Laplacian variance → face is flagged as potential spoof."""
        # Make cv2.Laplacian return a flat (low-variance) array
        flat_arr = np.ones((70, 100), dtype=np.float64) * 2.0
        with patch("config.settings.LIVENESS_ENABLED", True), \
             patch("config.settings.LIVENESS_LAPLACIAN_THRESHOLD", 40.0), \
             patch("app.core.liveness._CV2_AVAILABLE", True), \
             patch("app.core.liveness.cv2") as mock_cv2:
            mock_cv2.COLOR_BGR2GRAY = 6
            mock_cv2.CV_64F = 6
            mock_cv2.cvtColor.return_value = np.zeros((70, 100), dtype=np.uint8)
            mock_cv2.Laplacian.return_value = flat_arr

            checker = self._make_checker()
            is_live, score = checker.check(_blank_frame(), _face_location())

        assert is_live is False
        assert score < 1.0

    # ── numpy fallback (no cv2) ───────────────────────────────────────────────

    def test_numpy_fallback_live(self):
        """Numpy-only path correctly classifies a textured frame as live."""
        with patch("config.settings.LIVENESS_ENABLED", True), \
             patch("config.settings.LIVENESS_LAPLACIAN_THRESHOLD", 5.0), \
             patch("app.core.liveness._CV2_AVAILABLE", False):
            checker = self._make_checker()
            # Create a frame with alternating pixel values (high texture)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            frame[::2, ::2] = 200  # checkerboard pattern
            is_live, score = checker.check(frame, _face_location())

        assert is_live is True

    def test_numpy_fallback_spoof(self):
        """Numpy-only path correctly classifies a flat frame as spoof."""
        with patch("config.settings.LIVENESS_ENABLED", True), \
             patch("config.settings.LIVENESS_LAPLACIAN_THRESHOLD", 100.0), \
             patch("app.core.liveness._CV2_AVAILABLE", False):
            checker = self._make_checker()
            # Perfectly uniform frame → zero variance
            flat_frame = np.full((120, 160, 3), 128, dtype=np.uint8)
            is_live, score = checker.check(flat_frame, _face_location())

        assert is_live is False

    # ── degenerate bounding box ───────────────────────────────────────────────

    def test_zero_area_bbox_defaults_to_live(self):
        """A degenerate bounding box (bottom<=top) defaults to is_live=True."""
        checker = self._make_checker()
        # Pass a bbox where bottom == top (zero height)
        is_live, score = checker.check(_blank_frame(), (50, 100, 50, 10))
        assert is_live is True

    # ── score bounds ──────────────────────────────────────────────────────────

    def test_score_within_bounds(self):
        """Liveness score is always in [0.0, 1.0]."""
        with patch("config.settings.LIVENESS_ENABLED", True), \
             patch("config.settings.LIVENESS_LAPLACIAN_THRESHOLD", 40.0), \
             patch("app.core.liveness._CV2_AVAILABLE", False):
            checker = self._make_checker()
            for seed in range(5):
                rng = np.random.default_rng(seed)
                frame = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
                _, score = checker.check(frame, _face_location())
                assert 0.0 <= score <= 1.0, f"Score out of range: {score}"
