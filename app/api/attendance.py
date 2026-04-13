"""
Attendance log endpoints.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import AttendanceLogOut
from app.models import AttendanceLog
from app.models.database import get_db

router = APIRouter(prefix="/attendance", tags=["attendance"])


def _to_out(log: AttendanceLog) -> AttendanceLogOut:
    return AttendanceLogOut(
        id=log.id,
        person_id=log.person_id,
        person_name=log.person.name if log.person else None,
        camera_id=log.camera_id,
        camera_name=log.camera.name if log.camera else None,
        event=log.event.value,
        timestamp=log.timestamp,
        confidence=log.confidence,
        latitude=log.latitude,
        longitude=log.longitude,
        geo_zone_id=log.geo_zone_id,
        notes=log.notes,
    )


@router.get("", response_model=List[AttendanceLogOut])
async def list_logs(
    person_id: Optional[str] = Query(None),
    camera_id: Optional[str] = Query(None),
    event: Optional[str] = Query(None),
    start: Optional[datetime] = Query(None),
    end: Optional[datetime] = Query(None),
    limit: int = Query(200, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    q = (
        select(AttendanceLog)
        .options(
            selectinload(AttendanceLog.person),
            selectinload(AttendanceLog.camera),
        )
        .order_by(AttendanceLog.timestamp.desc())
        .limit(limit)
        .offset(offset)
    )
    if person_id:
        q = q.where(AttendanceLog.person_id == person_id)
    if camera_id:
        q = q.where(AttendanceLog.camera_id == camera_id)
    if event:
        q = q.where(AttendanceLog.event == event)
    if start:
        q = q.where(AttendanceLog.timestamp >= start)
    if end:
        q = q.where(AttendanceLog.timestamp <= end)

    result = await db.execute(q)
    return [_to_out(log) for log in result.scalars().all()]


@router.get("/today", response_model=List[AttendanceLogOut])
async def today_logs(
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    today = datetime.now(timezone.utc).date()
    start_dt = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
    q = (
        select(AttendanceLog)
        .options(
            selectinload(AttendanceLog.person),
            selectinload(AttendanceLog.camera),
        )
        .where(AttendanceLog.timestamp >= start_dt)
        .order_by(AttendanceLog.timestamp.desc())
    )
    result = await db.execute(q)
    return [_to_out(log) for log in result.scalars().all()]
