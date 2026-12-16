"""
Geo-Zone management endpoints.
"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import (
    GeoCheckRequest,
    GeoCheckResponse,
    GeoZoneCreate,
    GeoZoneOut,
    GeoZoneUpdate,
)
from app.core.security import get_audit_logger
from app.models import GeoZone
from app.models.database import get_db
from app.services.geo_fence_service import geo_fence_service

router = APIRouter(prefix="/geo-zones", tags=["geo-zones"])


@router.get("", response_model=List[GeoZoneOut])
async def list_geo_zones(
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    result = await db.execute(select(GeoZone).order_by(GeoZone.name))
    return result.scalars().all()


@router.post("", response_model=GeoZoneOut, status_code=status.HTTP_201_CREATED)
async def create_geo_zone(
    payload: GeoZoneCreate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    zone = GeoZone(**payload.model_dump())
    db.add(zone)
    await db.flush()
    get_audit_logger().log("geo_zone_created", zone_id=zone.id, name=zone.name)
    return zone


@router.get("/{zone_id}", response_model=GeoZoneOut)
async def get_geo_zone(
    zone_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    zone = await db.get(GeoZone, zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Geo-zone not found")
    return zone


@router.patch("/{zone_id}", response_model=GeoZoneOut)
async def update_geo_zone(
    zone_id: str,
    payload: GeoZoneUpdate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    zone = await db.get(GeoZone, zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Geo-zone not found")
    for field, value in payload.model_dump(exclude_none=True).items():
        setattr(zone, field, value)
    await db.flush()
    get_audit_logger().log("geo_zone_updated", zone_id=zone.id)
    return zone


@router.delete("/{zone_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_geo_zone(
    zone_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    zone = await db.get(GeoZone, zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Geo-zone not found")
    await db.delete(zone)
    get_audit_logger().log("geo_zone_deleted", zone_id=zone_id)


@router.post("/check", response_model=GeoCheckResponse)
async def check_location(
    payload: GeoCheckRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Check if a location is within any active geo-zone."""
    is_inside, zone_id, distance = await geo_fence_service.check_location(
        db,
        latitude=payload.latitude,
        longitude=payload.longitude,
        geo_zone_id=payload.geo_zone_id,
    )
    return GeoCheckResponse(
        is_inside=is_inside,
        zone_id=zone_id,
        distance_meters=round(distance, 2),
    )
