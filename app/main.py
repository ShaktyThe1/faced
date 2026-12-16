"""
FaceAttend – FastAPI Application Entry Point
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import (
    attendance,
    alerts,
    cameras,
    geo_zones,
    mobile,
    persons,
    reports,
    tags,
)
from app.api.auth_router import router as auth_router
from app.api.edge_sync import router as edge_router
from app.api.websocket import router as ws_router
from app.core.camera_stream import camera_manager
from app.models.database import init_db
from config import settings

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


_DEFAULT_SECRET = "change-me-in-production-use-a-long-random-string"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)
    app.state.started_at = time.time()

    if settings.SECRET_KEY == _DEFAULT_SECRET:
        logger.warning(
            "SECURITY: SECRET_KEY is set to the built-in default. "
            "Set a long random SECRET_KEY environment variable for production."
        )
    if settings.ADMIN_PASSWORD == "changeme":
        logger.warning(
            "SECURITY: ADMIN_PASSWORD is set to the built-in default. "
            "Set the ADMIN_PASSWORD environment variable for production."
        )

    await init_db()
    logger.info("Database initialised.")
    yield
    # ── Shutdown ──────────────────────────────────────────────────────────
    camera_manager.stop_all()
    logger.info("All camera streams stopped.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Face Recognition-based Attendance Management System",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Security headers ──────────────────────────────────────────────────────────
@app.middleware("http")
async def security_headers_middleware(request, call_next):
    response = await call_next(request)
    from app.core.security import get_security_headers
    is_https = request.url.scheme == "https" or (
        request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    for key, value in get_security_headers(is_https).items():
        response.headers.setdefault(key, value)
    return response

# ── API Routers ───────────────────────────────────────────────────────────────
API_PREFIX = "/api"

app.include_router(auth_router, prefix=API_PREFIX)
app.include_router(persons.router, prefix=API_PREFIX)
app.include_router(cameras.router, prefix=API_PREFIX)
app.include_router(attendance.router, prefix=API_PREFIX)
app.include_router(alerts.router, prefix=API_PREFIX)
app.include_router(reports.router, prefix=API_PREFIX)
app.include_router(tags.router, prefix=API_PREFIX)
app.include_router(geo_zones.router, prefix=API_PREFIX)
app.include_router(mobile.router, prefix=API_PREFIX)
app.include_router(edge_router, prefix=API_PREFIX)
app.include_router(ws_router)  # WebSocket routes don't get the /api prefix


# ── Health check (must be registered before the static catch-all) ─────────────
@app.get("/api/health")
async def health_check():
    camera_states = camera_manager.list_cameras()
    running = sum(1 for is_running in camera_states.values() if is_running)

    known_faces = None
    try:
        from app.core.face_recognition_pipeline import get_pipeline
        known_faces = get_pipeline().known_count()
    except Exception:  # pragma: no cover - pipeline unavailable (e.g. no CV stack)
        pass

    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "inference_mode": settings.INFERENCE_MODE,
        "cameras": {"configured": len(camera_states), "running": running},
        "known_faces": known_faces,
        "uptime_seconds": round(time.time() - getattr(app.state, "started_at", time.time()), 1),
    }


# ── Static Frontend (catch-all – must come last) ─────────────────────────────
try:
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
except (FileNotFoundError, RuntimeError):
    logger.warning("Frontend static files not found – skipping static mount.")
