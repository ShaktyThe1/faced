"""
Core package – exports commonly used components.
"""
from app.core.face_recognition_pipeline import FaceRecognitionPipeline, RecognitionResult
from app.core.gesture_detection import Gesture, GestureDetector
from app.core.camera_stream import CameraStream, CameraManager, camera_manager
from app.core.attendance_logic import AttendanceEngine, attendance_engine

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
