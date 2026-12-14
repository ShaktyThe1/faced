"""
Tests for the gesture detection module.
"""
from __future__ import annotations

import collections
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestGestureDetector:
    """Unit tests for GestureDetector wave detection."""

    def _make_detector(self):
        """Return a GestureDetector with MediaPipe mocked out."""
        with patch.dict("sys.modules", {
            "mediapipe": MagicMock(),
            "mediapipe.solutions": MagicMock(),
            "mediapipe.solutions.hands": MagicMock(),
            "mediapipe.solutions.drawing_utils": MagicMock(),
        }):
            from app.core.gesture_detection import GestureDetector
            return GestureDetector()

    def _blank_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def test_no_hand_detected_returns_none_gesture(self):
        """NONE gesture when MediaPipe sees no hands."""
        from app.core.gesture_detection import Gesture, GestureState, _MEDIAPIPE_AVAILABLE

        if not _MEDIAPIPE_AVAILABLE:
            # Without MediaPipe, process_frame always returns NONE – verify that
            from app.core.gesture_detection import GestureDetector
            detector = GestureDetector()
            gesture, _ = detector.process_frame(self._blank_frame(), "cam-1")
            assert gesture == Gesture.NONE
            return

        detector = self._make_detector()
        # Simulate no hands
        mock_result = MagicMock()
        mock_result.multi_hand_landmarks = None
        detector._hands.process.return_value = mock_result

        gesture, _ = detector.process_frame(self._blank_frame(), "cam-1")
        assert gesture == Gesture.NONE

    def test_wave_detected_after_oscillations(self):
        """WAVE is detected after sufficient left-right oscillations."""
        from app.core.gesture_detection import GestureDetector, GestureState, Gesture

        detector = self._make_detector()
        state = GestureState()
        # Simulate left-right-left-right pattern (strong oscillation)
        xs = [0.3, 0.4, 0.3, 0.4, 0.3, 0.4, 0.3, 0.4, 0.3, 0.4]
        for x in xs:
            state.wrist_x_history.append(x)

        result = detector._classify_wave(state, 640)
        assert result == Gesture.WAVE

    def test_no_wave_with_steady_hand(self):
        """NONE is returned when the wrist barely moves."""
        from app.core.gesture_detection import GestureDetector, GestureState, Gesture

        detector = self._make_detector()
        state = GestureState()
        # Tiny movements (below threshold)
        for x in [0.50, 0.501, 0.500, 0.501, 0.500, 0.500, 0.501]:
            state.wrist_x_history.append(x)

        result = detector._classify_wave(state, 640)
        assert result == Gesture.NONE

    def test_gesture_state_resets_after_wave(self):
        """History is cleared after a wave is detected to prevent re-triggering."""
        from app.core.gesture_detection import GestureDetector, GestureState, Gesture

        detector = self._make_detector()
        state = GestureState()
        xs = [0.3, 0.4, 0.3, 0.4, 0.3, 0.4, 0.3, 0.4, 0.3, 0.4]
        for x in xs:
            state.wrist_x_history.append(x)

        result = detector._classify_wave(state, 640)
        assert result == Gesture.WAVE
        assert len(state.wrist_x_history) == 0

    def test_disabled_detector_state_is_initialized(self):
        """When MediaPipe is unavailable the detector must still be safely usable.

        Regression: __init__ returned early without initialising _states, so
        reset() raised AttributeError on a disabled detector.
        """
        from app.core.gesture_detection import Gesture, GestureDetector

        with patch.dict("sys.modules", {"mediapipe": None}):  # forces ImportError
            detector = GestureDetector()

        detector.reset("cam-x")  # must not raise
        gesture, _ = detector.process_frame(self._blank_frame(), "cam-x")
        assert gesture == Gesture.NONE

    def test_tasks_api_branch_uses_stored_module(self):
        """Regression: the Tasks API path referenced `mp` from __init__'s local
        scope, raising NameError at runtime.  It must use the stored module."""
        from app.core.gesture_detection import Gesture, GestureDetector

        detector = object.__new__(GestureDetector)
        detector._hands = None
        detector._hand_landmarker = MagicMock()
        detector._mp = MagicMock()
        detector._mp_drawing = None
        detector._mp_hands_module = None
        detector._states = {}
        detector._frame_ts_ms = 0

        result = MagicMock()
        result.hand_landmarks = []
        detector._hand_landmarker.detect_for_video.return_value = result

        gesture, _ = detector.process_frame(self._blank_frame(), "cam-tasks")
        assert gesture == Gesture.NONE
        # The Tasks API path must have built an image via the stored module
        assert detector._mp.Image.called
