"""
Alert endpoints.
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.auth import get_current_user
from app.api.schemas import AlertOut
from app.models import Alert
from app.models.database import get_db

router = APIRouter(prefix="/alerts", tags=["alerts"])


def _to_out(alert: Alert) -> AlertOut:
    return AlertOut(
        id=alert.id,
        alert_type=alert.alert_type.value,
        person_id=alert.person_id,
        person_name=alert.person.name if alert.person else None,
        camera_id=alert.camera_id,
        camera_name=alert.camera.name if alert.camera else None,
        message=alert.message,
        snapshot_path=alert.snapshot_path,
        is_acknowledged=alert.is_acknowledged,
        created_at=alert.created_at,
    )


@router.get("", response_model=List[AlertOut])
async def list_alerts(
    unacknowledged_only: bool = Query(False),
    limit: int = Query(100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    q = (
        select(Alert)
        .options(selectinload(Alert.person), selectinload(Alert.camera))
        .order_by(Alert.created_at.desc())
        .limit(limit)
    )
    if unacknowledged_only:
        q = q.where(Alert.is_acknowledged.is_(False))
    result = await db.execute(q)
    return [_to_out(a) for a in result.scalars().all()]


@router.post("/{alert_id}/acknowledge", response_model=AlertOut)
async def acknowledge_alert(
    alert_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    alert = await db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.is_acknowledged = True
    await db.flush()
    return _to_out(alert)


@router.post("/acknowledge-all", response_model=dict)
async def acknowledge_all_alerts(
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Mark every unacknowledged alert as acknowledged."""
    result = await db.execute(
        update(Alert)
        .where(Alert.is_acknowledged.is_(False))
        .values(is_acknowledged=True)
    )
    await db.flush()
    return {"acknowledged": result.rowcount or 0}


@router.delete("/{alert_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_alert(
    alert_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    alert = await db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    await db.delete(alert)
    await db.flush()
