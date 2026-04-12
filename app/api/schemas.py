"""
Pydantic schemas used by the API layer.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, EmailStr, Field


# ── Person ─────────────────────────────────────────────────────────────────

class PersonCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    employee_id: Optional[str] = None
    department: Optional[str] = None
    email: Optional[str] = None


class PersonUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    employee_id: Optional[str] = None
    department: Optional[str] = None
    email: Optional[str] = None
    is_active: Optional[bool] = None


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


# ── Camera ─────────────────────────────────────────────────────────────────

class CameraCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    source: str = Field(..., description="Device index, RTSP URL, or file path")
    zone: Optional[str] = None
    location: Optional[str] = None
    fps: int = Field(15, ge=1, le=60)
    width: int = Field(640, ge=160, le=3840)
    height: int = Field(480, ge=120, le=2160)


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    source: Optional[str] = None
    zone: Optional[str] = None
    location: Optional[str] = None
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
    camera_id: Optional[str]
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
