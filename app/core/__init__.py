"""
Core package.

Heavy CV dependencies (cv2, face_recognition, mediapipe) are imported lazily
inside the sub-modules that need them so that importing any single sub-module
(e.g. attendance_logic) does not pull in the full OpenCV stack.
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "FaceRecognitionPipeline",
    "RecognitionResult",
    "Gesture",
    "GestureDetector",
    "CameraStream",
    "CameraManager",
    "camera_manager",
    "AttendanceEngine",
    "attendance_engine",
]


def __getattr__(name: str) -> Any:
    """Lazy-load submodule symbols on first access."""
    _map = {
        "FaceRecognitionPipeline": ("app.core.face_recognition_pipeline", "FaceRecognitionPipeline"),
        "RecognitionResult": ("app.core.face_recognition_pipeline", "RecognitionResult"),
        "Gesture": ("app.core.gesture_detection", "Gesture"),
        "GestureDetector": ("app.core.gesture_detection", "GestureDetector"),
        "CameraStream": ("app.core.camera_stream", "CameraStream"),
        "CameraManager": ("app.core.camera_stream", "CameraManager"),
        "camera_manager": ("app.core.camera_stream", "camera_manager"),
        "AttendanceEngine": ("app.core.attendance_logic", "AttendanceEngine"),
        "attendance_engine": ("app.core.attendance_logic", "attendance_engine"),
    }
    if name in _map:
        import importlib
        mod_name, attr = _map[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module 'app.core' has no attribute {name!r}")
