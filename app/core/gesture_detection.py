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
import importlib
import logging
import pathlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore[import]
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False

_MEDIAPIPE_AVAILABLE = False
_USE_LEGACY_API = False


def _detect_mediapipe_api():
    """Return the active MediaPipe module and whether the legacy Hands API is available."""
    global _MEDIAPIPE_AVAILABLE, _USE_LEGACY_API
    try:
        mp = importlib.import_module("mediapipe")
    except ImportError:  # pragma: no cover
        _MEDIAPIPE_AVAILABLE = False
        _USE_LEGACY_API = False
        return None, False

    _MEDIAPIPE_AVAILABLE = True
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        _USE_LEGACY_API = True
        return mp, True
    _USE_LEGACY_API = False
    return mp, False

from config import settings

logger = logging.getLogger(__name__)

# Number of direction reversals needed in the window to count as a wave
_WAVE_REVERSALS_REQUIRED = 4
# Sliding window size (frames)
_WAVE_WINDOW_SIZE = 30
# Minimum X movement (fraction of frame width) per segment to count
_MIN_MOVEMENT_FRACTION = 0.03

# Path to the downloaded hand_landmarker.task model
_MODEL_PATH = pathlib.Path(settings.DATA_DIR) / "models" / "hand_landmarker.task"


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
        self._hands = None            # legacy API handle
        self._hand_landmarker = None  # new Tasks API handle
        self._mp_drawing = None
        self._mp_hands_module = None
        self._mp = None               # mediapipe module reference

        # Per-stream gesture state (initialised before any early return so
        # reset()/process_frame() are always safe on a disabled detector)
        self._states: Dict[str, GestureState] = {}
        # Frame counter for Tasks API VIDEO mode (needs monotonic timestamps)
        self._frame_ts_ms: int = 0

        mp, use_legacy = _detect_mediapipe_api()

        if mp is None:
            logger.warning(
                "mediapipe is not installed – gesture detection disabled."
            )
            return
        self._mp = mp

        if use_legacy:
            # mediapipe < 0.10.14 with mp.solutions
            _mp_hands = mp.solutions.hands  # type: ignore[attr-defined]
            self._hands = _mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=settings.GESTURE_MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=settings.GESTURE_MIN_TRACKING_CONFIDENCE,
            )
            self._mp_drawing = mp.solutions.drawing_utils  # type: ignore[attr-defined]
            self._mp_hands_module = _mp_hands
        else:
            # mediapipe >= 0.10.14 – Tasks API
            if not _MODEL_PATH.exists():
                logger.warning(
                    "Hand landmarker model not found at %s – gesture detection disabled. "
                    "Download from https://storage.googleapis.com/mediapipe-models/"
                    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
                    _MODEL_PATH,
                )
                return
            try:
                BaseOptions = mp.tasks.BaseOptions
                HandLandmarker = mp.tasks.vision.HandLandmarker
                HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
                VisionRunningMode = mp.tasks.vision.RunningMode

                options = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
                    running_mode=VisionRunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=settings.GESTURE_MIN_DETECTION_CONFIDENCE,
                    min_tracking_confidence=settings.GESTURE_MIN_TRACKING_CONFIDENCE,
                )
                self._hand_landmarker = HandLandmarker.create_from_options(options)
                logger.info("Gesture detection enabled (Tasks API, model: %s)", _MODEL_PATH.name)
            except Exception as exc:
                logger.warning("Failed to initialise hand landmarker: %s", exc)
                self._hand_landmarker = None
                return

    # ── Public API ─────────────────────────────────────────────────────────

    def process_frame(
        self, bgr_frame: np.ndarray, camera_id: str = "default"
    ) -> Tuple[Gesture, np.ndarray]:
        """
        Detect gestures in *bgr_frame* for the given *camera_id*.

        Returns (Gesture, annotated_frame).
        """
        if self._hands is None and self._hand_landmarker is None:
            return Gesture.NONE, bgr_frame

        state = self._states.setdefault(camera_id, GestureState())
        annotated = bgr_frame.copy()

        wrist_x: Optional[float] = None

        if self._hands is not None:
            # Legacy mp.solutions API
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            results = self._hands.process(rgb)

            if not results.multi_hand_landmarks:
                state.wrist_x_history.clear()
                state.wave_confirmed_frames = 0
                return Gesture.NONE, annotated

            hand_landmarks = results.multi_hand_landmarks[0]
            if self._mp_drawing and self._mp_hands_module:
                self._mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self._mp_hands_module.HAND_CONNECTIONS,
                )
            wrist_x = hand_landmarks.landmark[0].x

        elif self._hand_landmarker is not None:
            # New Tasks API (VIDEO mode)
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            self._frame_ts_ms += 33  # ~30 fps monotonic timestamp
            try:
                result = self._hand_landmarker.detect_for_video(mp_image, self._frame_ts_ms)
            except Exception:
                return Gesture.NONE, annotated

            if not result.hand_landmarks:
                state.wrist_x_history.clear()
                state.wave_confirmed_frames = 0
                return Gesture.NONE, annotated

            hand_lms = result.hand_landmarks[0]
            wrist_x = hand_lms[0].x  # wrist is landmark 0

            # Draw landmarks on the annotated frame
            h, w = bgr_frame.shape[:2]
            for lm in hand_lms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(annotated, (cx, cy), 3, (0, 255, 0), -1)

        if wrist_x is None:
            return Gesture.NONE, annotated

        state.wrist_x_history.append(wrist_x)

        h, w = bgr_frame.shape[:2]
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
