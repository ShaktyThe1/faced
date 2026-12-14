"""
Edge Device Sync endpoints
===========================
Enables cloud ↔ edge synchronization for hybrid deployments.

Edge devices (Mac Mini M4, Windows PCs) run ONNX inference locally
and periodically sync attendance records with the cloud server.
The cloud pushes updated face encodings to edge devices.
"""
from __future__ import annotations

import logging
import pickle
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import (
    EdgeDeviceOut,
    EdgeDeviceRegister,
    EdgeSyncRequest,
    EdgeSyncResponse,
)
from app.models import AttendanceEvent, AttendanceLog
from app.models.database import get_db
from config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/edge", tags=["edge"])

# In-memory device registry (production would use DB)
_devices: Dict[str, dict] = {}


@router.post("/register", response_model=EdgeDeviceOut, status_code=status.HTTP_201_CREATED)
async def register_device(
    payload: EdgeDeviceRegister,
    _: dict = Depends(get_current_user),
):
    """Register an edge device for sync."""
    _devices[payload.device_id] = {
        "device_id": payload.device_id,
        "device_name": payload.device_name,
        "device_type": payload.device_type,
        "capabilities": payload.capabilities,
        "last_sync": None,
        "is_active": True,
    }
    logger.info("Edge device registered: %s (%s)", payload.device_id, payload.device_name)
    return EdgeDeviceOut(**_devices[payload.device_id])


@router.get("/devices", response_model=List[EdgeDeviceOut])
async def list_devices(
    _: dict = Depends(get_current_user),
):
    """List all registered edge devices."""
    return [EdgeDeviceOut(**d) for d in _devices.values()]


@router.post("/sync", response_model=EdgeSyncResponse)
async def sync_attendance(
    payload: EdgeSyncRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """
    Sync attendance records from an edge device to the cloud.

    Edge devices send locally-recorded attendance events.
    The server merges them into the main database.
    """
    device = _devices.get(payload.device_id)
    if not device:
        raise HTTPException(
            status_code=404,
            detail=f"Edge device '{payload.device_id}' not registered",
        )

    synced = 0
    skipped_duplicates = 0
    for record in payload.attendance_records:
        try:
            person_id = record.get("person_id")
            event_str = record.get("event", "IN")
            timestamp_str = record.get("timestamp")
            confidence = record.get("confidence", 1.0)
            notes = record.get("notes", "Edge device sync")
            latitude = record.get("latitude")
            longitude = record.get("longitude")

            if not person_id:
                continue

            event = AttendanceEvent(event_str)
            timestamp = (
                datetime.fromisoformat(timestamp_str)
                if timestamp_str
                else datetime.now(timezone.utc)
            )
            # Normalise to naive UTC for consistent storage and comparison
            if timestamp.tzinfo is not None:
                timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)

            # Idempotency: skip records that were already synced (e.g. when an
            # edge device retries a batch after a network failure)
            existing = await db.execute(
                select(AttendanceLog.id)
                .where(
                    AttendanceLog.person_id == person_id,
                    AttendanceLog.event == event,
                    AttendanceLog.timestamp == timestamp,
                )
                .limit(1)
            )
            if existing.scalar_one_or_none() is not None:
                skipped_duplicates += 1
                continue

            log = AttendanceLog(
                person_id=person_id,
                event=event,
                timestamp=timestamp,
                confidence=confidence,
                latitude=latitude,
                longitude=longitude,
                notes=notes,
            )
            db.add(log)
            synced += 1
        except (ValueError, KeyError) as exc:
            logger.warning("Skipping invalid edge sync record: %s", exc)

    if synced:
        await db.flush()

    # Update device sync timestamp
    now = datetime.now(timezone.utc)
    device["last_sync"] = now

    # Check if encodings need updating
    encodings_updated = False
    encodings_path = settings.ENCODINGS_DIR / settings.ENCODINGS_FILE
    if payload.last_sync_timestamp and encodings_path.exists():
        file_mtime = datetime.fromtimestamp(
            encodings_path.stat().st_mtime, tz=timezone.utc
        )
        if file_mtime > payload.last_sync_timestamp.replace(tzinfo=timezone.utc):
            encodings_updated = True

    await db.commit()

    logger.info(
        "Edge sync complete: device=%s synced=%d skipped_duplicates=%d encodings_updated=%s",
        payload.device_id,
        synced,
        skipped_duplicates,
        encodings_updated,
    )

    return EdgeSyncResponse(
        synced_records=synced,
        skipped_duplicates=skipped_duplicates,
        updated_encodings=encodings_updated,
        server_timestamp=now,
    )


@router.get("/encodings")
async def download_encodings(
    _: dict = Depends(get_current_user),
):
    """
    Download the current face encodings for edge device deployment.

    Returns the encodings file as binary data that edge devices can
    use for local face recognition with ONNX Runtime.
    """
    from fastapi.responses import Response

    encodings_path = settings.ENCODINGS_DIR / settings.ENCODINGS_FILE
    if not encodings_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No encodings file found. Register faces first.",
        )

    data = encodings_path.read_bytes()
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{settings.ENCODINGS_FILE}"',
        },
    )


@router.get("/runtime-info")
async def runtime_info(
    _: dict = Depends(get_current_user),
):
    """Return information about the current inference runtime configuration."""
    from app.core.onnx_inference import HybridInferencePipeline

    pipeline = HybridInferencePipeline()
    info = pipeline.get_runtime_info()
    info["inference_mode"] = settings.INFERENCE_MODE
    info["edge_sync_enabled"] = settings.EDGE_DEVICE_SYNC_ENABLED
    info["edge_sync_interval"] = settings.EDGE_SYNC_INTERVAL_SECONDS
    return info
