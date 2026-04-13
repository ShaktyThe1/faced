"""
Gesture Detection Module
========================
Uses MediaPipe Hands to detect a "wave" gesture, which is used to trigger
a sign-out event.

Wave Detection Algorithm
------------------------
A wave is detected when the wrist X-coordinate oscillates left-right more
than WAVE_OSCILLATION_COUNT times within a short sliding window of frames.

The wave state is tracked per-camera-stream (keyed by camera_id).
"""
from __future__ import annotations

import collections
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, Optional, Tuple

import numpy as np

try:
    import cv2 as cv2 # type: ignore[import]
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False

try:
    import mediapipe as mp
    _MEDIAPIPE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _MEDIAPIPE_AVAILABLE = False

from config import settings

logger = logging.getLogger(__name__)

# Number of direction reversals needed in the window to count as a wave
_WAVE_REVERSALS_REQUIRED = 4
# Sliding window size (frames)
_WAVE_WINDOW_SIZE = 30
# Minimum X movement (fraction of frame width) per segment to count
_MIN_MOVEMENT_FRACTION = 0.03


class Gesture(str, Enum):
    NONE = "NONE"
    WAVE = "WAVE"


@dataclass
class GestureState:
    """Per-stream state used to track wave detection."""

    wrist_x_history: Deque[float] = field(
        default_factory=lambda: collections.deque(maxlen=_WAVE_WINDOW_SIZE)
    )
    wave_confirmed_frames: int = 0
    last_gesture: Gesture = Gesture.NONE


class GestureDetector:
    """
    Detects hand-wave gestures in video frames using MediaPipe Hands.

    Usage
    -----
    detector = GestureDetector()
    gesture = detector.process_frame(frame, camera_id="cam1")
    if gesture == Gesture.WAVE:
        # trigger sign-out
    """

    def __init__(self) -> None:
        if not _MEDIAPIPE_AVAILABLE:
            logger.warning(
                "mediapipe is not installed – gesture detection disabled."
            )
            self._hands = None
            return

        _mp_hands = mp.solutions.hands  # type: ignore[attr-defined]
        self._hands = _mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=settings.GESTURE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=settings.GESTURE_MIN_TRACKING_CONFIDENCE,
        )
        self._mp_drawing = mp.solutions.drawing_utils  # type: ignore[attr-defined]
        self._mp_hands_module = _mp_hands

        # Per-stream gesture state
        self._states: Dict[str, GestureState] = {}

    # ── Public API ─────────────────────────────────────────────────────────

    def process_frame(
        self, bgr_frame: np.ndarray, camera_id: str = "default"
    ) -> Tuple[Gesture, np.ndarray]:
        """
        Detect gestures in *bgr_frame* for the given *camera_id*.

        Returns (Gesture, annotated_frame).
        """
        if self._hands is None:
            return Gesture.NONE, bgr_frame

        state = self._states.setdefault(camera_id, GestureState())

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)  # type: ignore[name-defined]
        results = self._hands.process(rgb)

        annotated = bgr_frame.copy()

        if not results.multi_hand_landmarks:
            # No hand visible – reset wave tracking
            state.wrist_x_history.clear()
            state.wave_confirmed_frames = 0
            return Gesture.NONE, annotated

        # Use the first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]
        self._mp_drawing.draw_landmarks(
            annotated,
            hand_landmarks,
            self._mp_hands_module.HAND_CONNECTIONS,
        )

        h, w = bgr_frame.shape[:2]
        wrist_x = hand_landmarks.landmark[0].x  # normalised 0–1

        state.wrist_x_history.append(wrist_x)

        gesture = self._classify_wave(state, w)
        return gesture, annotated

    def reset(self, camera_id: str) -> None:
        """Reset gesture state for a specific camera stream."""
        self._states.pop(camera_id, None)

    # ── Private helpers ─────────────────────────────────────────────────────

    def _classify_wave(self, state: GestureState, frame_width: int) -> Gesture:
        """
        Analyse wrist X history to detect a wave.

        A wave requires the wrist direction to reverse at least
        ``_WAVE_REVERSALS_REQUIRED`` times within the window.
        """
        history = list(state.wrist_x_history)
        if len(history) < 6:
            return Gesture.NONE

        # Compute direction of each step: +1 = right, -1 = left
        directions = []
        for i in range(1, len(history)):
            diff = history[i] - history[i - 1]
            if abs(diff) > _MIN_MOVEMENT_FRACTION:
                directions.append(1 if diff > 0 else -1)

        # Count direction reversals
        reversals = sum(
            1
            for i in range(1, len(directions))
            if directions[i] != directions[i - 1]
        )

        if reversals >= _WAVE_REVERSALS_REQUIRED:
            state.wrist_x_history.clear()  # prevent repeated triggering
            return Gesture.WAVE

        return Gesture.NONE
