"""
Mobile API endpoints
====================
React Native-friendly endpoints for mobile attendance views and check-ins.
Designed to be consumed by a React Native app with features:
- Dashboard summary
- Attendance check-in with geo-fencing + face recognition
- Personal attendance history
- Per-person attendance summary for a date range
"""
from __future__ import annotations

import base64
import logging
from datetime import datetime, date, timezone, timedelta
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import select, func, and_, case
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import (
    AttendanceLogOut,
    DashboardSummary,
    MobileCheckinRequest,
    MobileCheckinResponse,
    PersonAttendanceSummary,
)
from app.models import (
    AttendanceEvent,
    AttendanceLog,
    Alert,
    Camera,
    CameraStatus,
    GeoZone,
    Person,
)
from app.models.database import get_db
from app.services.alert_service import alert_service, alert_throttle
from app.services.geo_fence_service import geo_fence_service
from config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/mobile", tags=["mobile"])


def _ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime has UTC timezone info."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


async def _geo_fence_violation_alert(
    db, person: Person, distance: float, event: str
) -> None:
    """Record a throttled GEO_FENCE_VIOLATION alert for a rejected check-in/out."""
    if not alert_throttle.should_send(("GEO_FENCE_VIOLATION", person.id)):
        return
    await alert_service.trigger(
        "GEO_FENCE_VIOLATION",
        person_id=person.id,
        camera_id=None,
        message=(
            f"Mobile {event} rejected for '{person.name}': outside geo-fence "
            f"boundary ({distance:.0f} m from nearest zone)."
        ),
        db=db,
    )


@router.get("/dashboard", response_model=DashboardSummary)
async def dashboard(
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Mobile dashboard summary – counts for today."""
    today = datetime.now(timezone.utc).date()
    start_dt = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)

    # Total persons
    total_result = await db.execute(
        select(func.count()).select_from(Person).where(Person.is_active.is_(True))
    )
    total_persons = total_result.scalar() or 0

    # Checked-in today (distinct persons with an IN event today)
    in_result = await db.execute(
        select(func.count(func.distinct(AttendanceLog.person_id))).where(
            and_(
                AttendanceLog.timestamp >= start_dt,
                AttendanceLog.event == AttendanceEvent.IN,
            )
        )
    )
    checked_in = in_result.scalar() or 0

    # Checked-out today
    out_result = await db.execute(
        select(func.count(func.distinct(AttendanceLog.person_id))).where(
            and_(
                AttendanceLog.timestamp >= start_dt,
                AttendanceLog.event == AttendanceEvent.OUT,
            )
        )
    )
    checked_out = out_result.scalar() or 0

    # Active cameras
    cam_result = await db.execute(
        select(func.count()).select_from(Camera).where(
            Camera.status == CameraStatus.ACTIVE
        )
    )
    active_cameras = cam_result.scalar() or 0

    # Active geo-zones
    geo_result = await db.execute(
        select(func.count()).select_from(GeoZone).where(GeoZone.is_active.is_(True))
    )
    active_geo_zones = geo_result.scalar() or 0

    # Recent unacknowledged alerts
    alert_result = await db.execute(
        select(func.count()).select_from(Alert).where(
            Alert.is_acknowledged.is_(False)
        )
    )
    recent_alerts = alert_result.scalar() or 0

    return DashboardSummary(
        total_persons=total_persons,
        checked_in_today=checked_in,
        checked_out_today=checked_out,
        active_cameras=active_cameras,
        active_geo_zones=active_geo_zones,
        recent_alerts=recent_alerts,
    )


@router.post("/checkin", response_model=MobileCheckinResponse)
async def mobile_checkin(
    payload: MobileCheckinRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """
    Mobile attendance check-in combining geo-fencing + face recognition.

    The mobile app sends the person_id and device GPS coordinates.
    Face verification is assumed to have been done on-device (edge) or
    can be done via the /api/persons/{id}/photo endpoint.
    """
    # Verify person exists
    person = await db.get(Person, payload.person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    if not person.is_active:
        return MobileCheckinResponse(
            success=False,
            message="Person is inactive",
            geo_verified=False,
        )

    # Geo-fence check
    geo_verified = True
    distance = 0.0
    geo_zone_id: Optional[str] = None

    if settings.GEO_FENCE_ENABLED and settings.GEO_FENCE_ENFORCE_MOBILE:
        is_inside, zone_id, distance = await geo_fence_service.check_location(
            db,
            latitude=payload.latitude,
            longitude=payload.longitude,
            geo_zone_id=payload.geo_zone_id,
        )
        geo_verified = is_inside
        geo_zone_id = zone_id

        if not is_inside:
            await _geo_fence_violation_alert(db, person, distance, "check-in")
            return MobileCheckinResponse(
                success=False,
                message=(
                    f"Outside geo-fence boundary. "
                    f"Distance: {distance:.0f}m from nearest zone."
                ),
                geo_verified=False,
                distance_meters=round(distance, 2),
            )

    # Mark attendance
    from app.core.attendance_logic import attendance_engine

    log = await attendance_engine.mark(
        db,
        person_id=payload.person_id,
        camera_id=None,
        event=AttendanceEvent.IN,
        confidence=1.0,
        notes="Mobile check-in",
    )

    if log:
        # Update geo fields on the log
        log.latitude = payload.latitude
        log.longitude = payload.longitude
        log.geo_zone_id = geo_zone_id
        await db.flush()

    await db.commit()

    if log is None:
        return MobileCheckinResponse(
            success=False,
            message="Check-in suppressed (cooldown period active)",
            geo_verified=geo_verified,
            distance_meters=round(distance, 2),
        )

    return MobileCheckinResponse(
        success=True,
        event="IN",
        message=f"Successfully checked in {person.name}",
        geo_verified=geo_verified,
        distance_meters=round(distance, 2),
    )


@router.post("/checkout", response_model=MobileCheckinResponse)
async def mobile_checkout(
    payload: MobileCheckinRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Mobile attendance check-out with geo-fencing."""
    person = await db.get(Person, payload.person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    # Geo-fence check
    geo_verified = True
    distance = 0.0
    geo_zone_id: Optional[str] = None

    if settings.GEO_FENCE_ENABLED and settings.GEO_FENCE_ENFORCE_MOBILE:
        is_inside, zone_id, distance = await geo_fence_service.check_location(
            db,
            latitude=payload.latitude,
            longitude=payload.longitude,
            geo_zone_id=payload.geo_zone_id,
        )
        geo_verified = is_inside
        geo_zone_id = zone_id

        if not is_inside:
            await _geo_fence_violation_alert(db, person, distance, "check-out")
            return MobileCheckinResponse(
                success=False,
                message=(
                    f"Outside geo-fence boundary. "
                    f"Distance: {distance:.0f}m from nearest zone."
                ),
                geo_verified=False,
                distance_meters=round(distance, 2),
            )

    from app.core.attendance_logic import attendance_engine

    log = await attendance_engine.mark(
        db,
        person_id=payload.person_id,
        camera_id=None,
        event=AttendanceEvent.OUT,
        confidence=1.0,
        notes="Mobile check-out",
    )

    if log:
        log.latitude = payload.latitude
        log.longitude = payload.longitude
        log.geo_zone_id = geo_zone_id
        await db.flush()

    await db.commit()

    if log is None:
        return MobileCheckinResponse(
            success=False,
            message="Check-out suppressed (cooldown period active)",
            geo_verified=geo_verified,
            distance_meters=round(distance, 2),
        )

    return MobileCheckinResponse(
        success=True,
        event="OUT",
        message=f"Successfully checked out {person.name}",
        geo_verified=geo_verified,
        distance_meters=round(distance, 2),
    )


@router.get("/attendance/history", response_model=List[AttendanceLogOut])
async def attendance_history(
    person_id: str = Query(...),
    start: Optional[date] = Query(None),
    end: Optional[date] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Get attendance history for a specific person (mobile-friendly)."""
    q = (
        select(AttendanceLog)
        .options(
            selectinload(AttendanceLog.person),
            selectinload(AttendanceLog.camera),
        )
        .where(AttendanceLog.person_id == person_id)
        .order_by(AttendanceLog.timestamp.desc())
        .limit(limit)
    )
    if start:
        start_dt = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
        q = q.where(AttendanceLog.timestamp >= start_dt)
    if end:
        end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc)
        q = q.where(AttendanceLog.timestamp <= end_dt)

    result = await db.execute(q)
    logs = result.scalars().all()

    return [
        AttendanceLogOut(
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
        for log in logs
    ]


@router.get("/attendance/summary", response_model=List[PersonAttendanceSummary])
async def attendance_summary(
    target_date: Optional[date] = Query(None, alias="date"),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """
    Per-person attendance summary for a given date (defaults to today).
    Shows first-in, last-out, total hours, and current status.
    """
    if target_date is None:
        target_date = datetime.now(timezone.utc).date()

    start_dt = datetime(
        target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc
    )
    end_dt = start_dt + timedelta(days=1)

    # Get all active persons
    persons_result = await db.execute(
        select(Person).where(Person.is_active.is_(True)).order_by(Person.name)
    )
    persons = persons_result.scalars().all()

    summaries: List[PersonAttendanceSummary] = []
    for person in persons:
        # Get all logs for this person today
        logs_result = await db.execute(
            select(AttendanceLog)
            .where(
                and_(
                    AttendanceLog.person_id == person.id,
                    AttendanceLog.timestamp >= start_dt,
                    AttendanceLog.timestamp < end_dt,
                )
            )
            .order_by(AttendanceLog.timestamp)
        )
        logs = logs_result.scalars().all()

        if not logs:
            summaries.append(
                PersonAttendanceSummary(
                    person_id=person.id,
                    person_name=person.name,
                    status="ABSENT",
                )
            )
            continue

        first_in = None
        last_out = None
        total_seconds = 0.0
        current_in_ts = None

        for log in logs:
            if log.event == AttendanceEvent.IN:
                if first_in is None:
                    first_in = log.timestamp
                current_in_ts = log.timestamp
            elif log.event == AttendanceEvent.OUT:
                last_out = log.timestamp
                if current_in_ts:
                    in_ts = _ensure_utc(current_in_ts)
                    out_ts = _ensure_utc(log.timestamp)
                    delta = (out_ts - in_ts).total_seconds()
                    if delta > 0:
                        total_seconds += delta
                    current_in_ts = None

        # Determine current status
        last_log = logs[-1]
        current_status = "IN" if last_log.event == AttendanceEvent.IN else "OUT"

        total_hours = round(total_seconds / 3600.0, 2) if total_seconds > 0 else None

        summaries.append(
            PersonAttendanceSummary(
                person_id=person.id,
                person_name=person.name,
                first_in=first_in,
                last_out=last_out,
                total_hours=total_hours,
                status=current_status,
            )
        )

    return summaries
