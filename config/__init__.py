"""
Application settings loaded from environment variables or .env file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the attendance system."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "FaceAttend"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    SECRET_KEY: str = "change-me-in-production-use-a-long-random-string"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 8  # 8 hours

    # ── Login brute-force protection ────────────────────────────────────────
    LOGIN_MAX_ATTEMPTS: int = 5
    LOGIN_WINDOW_SECONDS: int = 300  # 5 minutes

    # ── Admin credentials ────────────────────────────────────────────────────
    # Override via ADMIN_USERNAME / ADMIN_PASSWORD environment variables.
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = "changeme"  # noqa: S105

    # ── Database ─────────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/attendance.db"

    # ── Paths ─────────────────────────────────────────────────────────────────
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    FACES_DIR: Path = DATA_DIR / "faces"
    ENCODINGS_DIR: Path = DATA_DIR / "encodings"
    REPORTS_DIR: Path = BASE_DIR / "reports" / "output"

    # ── Face Recognition ─────────────────────────────────────────────────────
    FACE_RECOGNITION_TOLERANCE: float = 0.55
    FACE_DETECTION_MODEL: str = "hog"          # "hog" (CPU) or "cnn" (GPU)
    FACE_UPSAMPLING: int = 1
    ENCODINGS_FILE: str = "encodings.pkl"
    # Key used to encrypt face encodings at rest (AES-GCM).  Provide a 44-char
    # url-safe base64 32-byte key, or any passphrase (derived via SHA-256).
    # Leave empty to auto-generate a development key under data/encodings/.key.
    ENCODINGS_KEY: str = ""

    # ── Attendance Logic ──────────────────────────────────────────────────────
    ATTENDANCE_COOLDOWN_SECONDS: int = 30      # minimum gap between same-person events
    MARK_IN_ON_ENTRY: bool = True
    GESTURE_SIGNOUT_ENABLED: bool = True

    # ── Gesture Detection ────────────────────────────────────────────────────
    GESTURE_MIN_DETECTION_CONFIDENCE: float = 0.7
    GESTURE_MIN_TRACKING_CONFIDENCE: float = 0.5
    WAVE_FRAME_THRESHOLD: int = 12             # consecutive frames required

    # ── Camera ───────────────────────────────────────────────────────────────
    DEFAULT_FRAME_WIDTH: int = 640
    DEFAULT_FRAME_HEIGHT: int = 480
    DEFAULT_FPS: int = 15
    CAMERA_RECONNECT_DELAY: int = 5            # seconds

    # ── Alerts ───────────────────────────────────────────────────────────────
    ALERT_UNKNOWN_FACE: bool = True
    # Minimum seconds between repeated alerts with the same (type, camera, person)
    # key.  Prevents alert spam when an unknown/spoofed face stays in view.
    ALERT_THROTTLE_SECONDS: int = 60
    ALERT_EMAIL_ENABLED: bool = False
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    ALERT_EMAIL_FROM: str = ""
    ALERT_EMAIL_TO: List[str] = []

    # ── Liveness / Anti-Spoofing ──────────────────────────────────────────────
    LIVENESS_ENABLED: bool = True
    # Laplacian variance threshold: faces below this value are flagged as spoof.
    # Tune higher (e.g. 80) in high-noise environments, lower (e.g. 20) to reduce
    # false positives on legitimate low-resolution cameras.
    LIVENESS_LAPLACIAN_THRESHOLD: float = 40.0
    # Optional path to an ONNX binary-classifier model (input: 64×64 BGR face crop,
    # output: float score in [0,1] where >0.5 means live).  Leave empty to use the
    # heuristic only.
    LIVENESS_MODEL_PATH: str = ""

    # ── Vector Index (face matching) ──────────────────────────────────────────
    # When faiss-cpu is installed, use FAISS for O(n) nearest-neighbour search
    # with SIMD vectorisation, which is significantly faster in practice than
    # the pure-numpy linear scan.
    # Set to False to force the linear fallback even if FAISS is available.
    VECTOR_INDEX_USE_FAISS: bool = True

    # ── Photo uploads ─────────────────────────────────────────────────────────
    PHOTO_MAX_UPLOAD_MB: int = 10
    PHOTO_ALLOWED_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

    # ── WebSocket streaming ───────────────────────────────────────────────────
    # When True, /ws/stream/{camera_id} requires a valid JWT passed as the
    # ``token`` query parameter (browsers cannot set Authorization headers on
    # native WebSocket connections).
    WS_AUTH_REQUIRED: bool = True

    # ── CORS ──────────────────────────────────────────────────────────────────
    CORS_ORIGINS: List[str] = ["*"]

    # ── Geo-Fencing ──────────────────────────────────────────────────────────
    GEO_FENCE_ENABLED: bool = True
    GEO_FENCE_DEFAULT_RADIUS_METERS: float = 100.0
    # Attendance from mobile devices requires being within a geo-zone
    GEO_FENCE_ENFORCE_MOBILE: bool = True

    # ── ONNX Edge Inference ──────────────────────────────────────────────────
    ONNX_FACE_DETECTION_MODEL: str = ""
    ONNX_FACE_RECOGNITION_MODEL: str = ""
    # "cloud" = full dlib pipeline, "edge" = ONNX-only, "hybrid" = ONNX preferred
    INFERENCE_MODE: str = "cloud"

    # ── Edge Sync ────────────────────────────────────────────────────────────
    EDGE_DEVICE_SYNC_ENABLED: bool = False
    EDGE_SYNC_INTERVAL_SECONDS: int = 300

    def ensure_dirs(self) -> None:
        """Create required directories if they don't exist."""
        for directory in (
            self.DATA_DIR,
            self.FACES_DIR,
            self.ENCODINGS_DIR,
            self.REPORTS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
