"""
FaceAttend – FastAPI Application Entry Point
"""
from __future__ import annotations

import logging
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)
    await init_db()
    logger.info("Database initialised.")
    yield
    # ── Shutdown ──────────────────────────────────────────────────────────
    from app.core.camera_stream import camera_manager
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
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "inference_mode": settings.INFERENCE_MODE,
        "cameras": {"configured": len(camera_states), "running": running},
    }


# ── Static Frontend (catch-all – must come last) ─────────────────────────────
try:
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
except (FileNotFoundError, RuntimeError):
    logger.warning("Frontend static files not found – skipping static mount.")
