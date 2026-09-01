"""
Alert endpoints.
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import AlertOut
from app.models import Alert
from app.models.database import get_db

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("", response_model=List[AlertOut])
async def list_alerts(
    unacknowledged_only: bool = Query(False),
    limit: int = Query(100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    q = select(Alert).order_by(Alert.created_at.desc()).limit(limit)
    if unacknowledged_only:
        q = q.where(Alert.is_acknowledged.is_(False))
    result = await db.execute(q)
    return result.scalars().all()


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
    return alert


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
