"""
Geo-Fencing Service
===================
Provides geographic boundary checks using the haversine formula.
Determines whether a device location (latitude, longitude) falls within
a configured geo-zone.
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import GeoZone
from config import settings

logger = logging.getLogger(__name__)

# Earth's mean radius in metres
_EARTH_RADIUS_M = 6_371_000.0


def haversine_distance(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """
    Calculate the great-circle distance between two points on Earth.

    Parameters
    ----------
    lat1, lon1 : Latitude/longitude of point 1 in decimal degrees.
    lat2, lon2 : Latitude/longitude of point 2 in decimal degrees.

    Returns
    -------
    Distance in **metres**.
    """
    lat1_r, lon1_r = math.radians(lat1), math.radians(lon1)
    lat2_r, lon2_r = math.radians(lat2), math.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return _EARTH_RADIUS_M * c


def is_within_zone(
    latitude: float,
    longitude: float,
    zone_lat: float,
    zone_lon: float,
    radius_meters: float,
) -> bool:
    """Return True if (latitude, longitude) is within *radius_meters* of the zone centre."""
    distance = haversine_distance(latitude, longitude, zone_lat, zone_lon)
    return distance <= radius_meters


class GeoFenceService:
    """
    Validates device locations against registered geo-zones.
    """

    async def check_location(
        self,
        db: AsyncSession,
        latitude: float,
        longitude: float,
        geo_zone_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], float]:
        """
        Check whether (latitude, longitude) falls inside a geo-zone.

        Parameters
        ----------
        db : Database session.
        latitude, longitude : Device coordinates.
        geo_zone_id : If provided, check against this specific zone only.

        Returns
        -------
        (is_inside, zone_id, distance_metres)
        """
        if not settings.GEO_FENCE_ENABLED:
            return True, None, 0.0

        if geo_zone_id:
            zone = await db.get(GeoZone, geo_zone_id)
            if zone and zone.is_active:
                dist = haversine_distance(
                    latitude, longitude, zone.latitude, zone.longitude
                )
                return dist <= zone.radius_meters, zone.id, dist
            return False, geo_zone_id, float("inf")

        # Check all active zones – user is "inside" if they match any
        result = await db.execute(
            select(GeoZone).where(GeoZone.is_active.is_(True))
        )
        zones: List[GeoZone] = list(result.scalars().all())

        if not zones:
            # No zones configured → allow
            logger.debug("No active geo-zones configured; allowing location.")
            return True, None, 0.0

        best_zone: Optional[GeoZone] = None
        best_dist = float("inf")

        for zone in zones:
            dist = haversine_distance(
                latitude, longitude, zone.latitude, zone.longitude
            )
            if dist < best_dist:
                best_dist = dist
                best_zone = zone

        if best_zone is not None and best_dist <= best_zone.radius_meters:
            return True, best_zone.id, best_dist

        return False, best_zone.id if best_zone else None, best_dist


geo_fence_service = GeoFenceService()
