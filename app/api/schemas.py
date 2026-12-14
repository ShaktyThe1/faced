"""
Pydantic schemas used by the API layer.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

# Lightweight email sanity check (avoids the email-validator dependency that
# pydantic's EmailStr requires).
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_email(v: Optional[str]) -> Optional[str]:
    if v is not None and v != "" and not _EMAIL_RE.match(v):
        raise ValueError("invalid email address")
    return v or None


# ── Person ─────────────────────────────────────────────────────────────────

class PersonCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    employee_id: Optional[str] = None
    department: Optional[str] = None
    email: Optional[str] = None

    @field_validator("email")
    @classmethod
    def _check_email(cls, v: Optional[str]) -> Optional[str]:
        return _validate_email(v)


class PersonUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    employee_id: Optional[str] = None
    department: Optional[str] = None
    email: Optional[str] = None
    is_active: Optional[bool] = None

    @field_validator("email")
    @classmethod
    def _check_email(cls, v: Optional[str]) -> Optional[str]:
        return _validate_email(v)


class PersonOut(BaseModel):
    id: str
    name: str
    employee_id: Optional[str]
    department: Optional[str]
    email: Optional[str]
    photo_path: Optional[str]
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Person Tagging ────────────────────────────────────────────────────────────

class PersonTagCreate(BaseModel):
    """Tag (pin) a person so they stay highlighted on screen."""
    person_id: str
    camera_id: Optional[str] = None  # None → applies to every camera / view


class PersonTagOut(BaseModel):
    person_id: str
    person_name: str
    camera_id: Optional[str]
    tagged_at: float


# ── Camera ─────────────────────────────────────────────────────────────────

class CameraCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    source: str = Field(..., description="Device index, RTSP URL, or file path")
    zone: Optional[str] = None
    location: Optional[str] = None
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    geo_zone_id: Optional[str] = None
    fps: int = Field(15, ge=1, le=60)
    width: int = Field(640, ge=160, le=3840)
    height: int = Field(480, ge=120, le=2160)


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    source: Optional[str] = None
    zone: Optional[str] = None
    location: Optional[str] = None
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    geo_zone_id: Optional[str] = None
    fps: Optional[int] = Field(None, ge=1, le=60)
    width: Optional[int] = None
    height: Optional[int] = None
    is_active: Optional[bool] = None


class CameraOut(BaseModel):
    id: str
    name: str
    source: str
    zone: Optional[str]
    location: Optional[str]
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geo_zone_id: Optional[str] = None
    status: str
    fps: int
    width: int
    height: int
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Attendance ─────────────────────────────────────────────────────────────

class AttendanceLogOut(BaseModel):
    id: str
    person_id: str
    person_name: Optional[str] = None
    camera_id: Optional[str]
    camera_name: Optional[str] = None
    event: str
    timestamp: datetime
    confidence: Optional[float]
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geo_zone_id: Optional[str] = None
    notes: Optional[str]

    model_config = {"from_attributes": True}


class AttendanceFilter(BaseModel):
    person_id: Optional[str] = None
    camera_id: Optional[str] = None
    event: Optional[str] = None
    start: Optional[datetime] = None
    end: Optional[datetime] = None


# ── Alert ──────────────────────────────────────────────────────────────────

class AlertOut(BaseModel):
    id: str
    alert_type: str
    person_id: Optional[str]
    person_name: Optional[str] = None
    camera_id: Optional[str]
    camera_name: Optional[str] = None
    message: str
    snapshot_path: Optional[str]
    is_acknowledged: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Auth ───────────────────────────────────────────────────────────────────

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    username: str
    password: str


# ── Geo-Zone ──────────────────────────────────────────────────────────────

class GeoZoneCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    radius_meters: float = Field(100.0, gt=0.0, le=100_000.0)
    description: Optional[str] = None


class GeoZoneUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    radius_meters: Optional[float] = Field(None, gt=0.0, le=100_000.0)
    is_active: Optional[bool] = None
    description: Optional[str] = None


class GeoZoneOut(BaseModel):
    id: str
    name: str
    latitude: float
    longitude: float
    radius_meters: float
    is_active: bool
    description: Optional[str]
    created_at: datetime

    model_config = {"from_attributes": True}


class GeoCheckRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    geo_zone_id: Optional[str] = None


class GeoCheckResponse(BaseModel):
    is_inside: bool
    zone_id: Optional[str]
    distance_meters: float


# ── Mobile ────────────────────────────────────────────────────────────────

class MobileCheckinRequest(BaseModel):
    """Mobile attendance check-in with face image + location."""
    person_id: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    geo_zone_id: Optional[str] = None


class MobileCheckinResponse(BaseModel):
    success: bool
    event: Optional[str] = None
    message: str
    geo_verified: bool
    distance_meters: float = 0.0


class DashboardSummary(BaseModel):
    total_persons: int
    checked_in_today: int
    checked_out_today: int
    active_cameras: int
    active_geo_zones: int
    recent_alerts: int


class PersonAttendanceSummary(BaseModel):
    person_id: str
    person_name: str
    first_in: Optional[datetime] = None
    last_out: Optional[datetime] = None
    total_hours: Optional[float] = None
    status: str  # "IN", "OUT", or "ABSENT"


# ── Edge Sync ─────────────────────────────────────────────────────────────

class EdgeDeviceRegister(BaseModel):
    device_id: str = Field(..., min_length=1, max_length=255)
    device_name: str = Field(..., min_length=1, max_length=255)
    device_type: str = Field("generic", max_length=100)
    capabilities: List[str] = Field(default_factory=list)


class EdgeDeviceOut(BaseModel):
    device_id: str
    device_name: str
    device_type: str
    capabilities: List[str]
    last_sync: Optional[datetime] = None
    is_active: bool


class EdgeSyncRequest(BaseModel):
    device_id: str
    attendance_records: List[dict] = Field(default_factory=list)
    last_sync_timestamp: Optional[datetime] = None


class EdgeSyncResponse(BaseModel):
    synced_records: int
    skipped_duplicates: int
    updated_encodings: bool
    server_timestamp: datetime
