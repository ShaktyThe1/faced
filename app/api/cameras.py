"""
Camera management endpoints.
"""
from __future__ import annotations

from typing import Any, Dict, List

import cv2
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import CameraCreate, CameraOut, CameraUpdate
from app.core.camera_stream import camera_manager
from app.core.security import CameraSourceError, get_audit_logger, validate_camera_source
from app.models import Camera, CameraStatus
from app.models.database import get_db
from app.services.alert_service import alert_service
from app.services.recognition_service import ProcessingWorker

router = APIRouter(prefix="/cameras", tags=["cameras"])

# Keep references to workers so we can stop them
_workers: Dict[str, ProcessingWorker] = {}


@router.get("", response_model=List[CameraOut])
async def list_cameras(
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    result = await db.execute(select(Camera).order_by(Camera.name))
    return result.scalars().all()


@router.post("", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
async def create_camera(
    payload: CameraCreate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    try:
        validate_camera_source(payload.source)
    except CameraSourceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    camera = Camera(**payload.model_dump())
    db.add(camera)
    await db.flush()
    get_audit_logger().log("camera_created", camera_id=camera.id, name=camera.name)
    return camera


@router.get("/{camera_id}", response_model=CameraOut)
async def get_camera(
    camera_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera


@router.patch("/{camera_id}", response_model=CameraOut)
async def update_camera(
    camera_id: str,
    payload: CameraUpdate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    for field, value in payload.model_dump(exclude_none=True).items():
        setattr(camera, field, value)
    await db.flush()
    return camera


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(
    camera_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    _stop_camera(camera_id)
    await db.delete(camera)


@router.post("/{camera_id}/start", response_model=Dict[str, Any])
async def start_camera(
    camera_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    # Stop any existing worker before starting a new one
    old_worker = _workers.pop(camera_id, None)
    if old_worker:
        old_worker.stop()

    camera_manager.add_camera(
        camera_id=camera_id,
        source=camera.source,
        fps=camera.fps,
        width=camera.width,
        height=camera.height,
        auto_start=True,
    )

    worker = ProcessingWorker(camera_id=camera_id, alert_callback=alert_service.trigger)
    worker.start()
    _workers[camera_id] = worker

    camera.status = CameraStatus.ACTIVE
    await db.flush()
    return {"status": "started", "camera_id": camera_id}


@router.post("/{camera_id}/stop", response_model=Dict[str, Any])
async def stop_camera(
    camera_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    _stop_camera(camera_id)

    camera.status = CameraStatus.INACTIVE
    await db.flush()
    return {"status": "stopped", "camera_id": camera_id}


@router.get("/{camera_id}/stats", response_model=Dict[str, Any])
async def camera_stats(
    camera_id: str,
    _: dict = Depends(get_current_user),
):
    stream = camera_manager.get_stream(camera_id)
    if stream is None:
        return {"camera_id": camera_id, "is_running": False}
    s = stream.stats
    return {
        "camera_id": camera_id,
        "is_running": stream.is_running,
        "frames_read": s.frames_read,
        "frames_dropped": s.frames_dropped,
        "errors": s.errors,
        "last_frame_ts": s.last_frame_ts,
    }


def _stop_camera(camera_id: str) -> None:
    worker = _workers.pop(camera_id, None)
    if worker:
        worker.stop()
    camera_manager.remove_camera(camera_id)
