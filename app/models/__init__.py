"""
ORM models: Person, Attendance, Camera, Alert.
"""
from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


# ── Enumerations ─────────────────────────────────────────────────────────────

class AttendanceEvent(str, enum.Enum):
    IN = "IN"
    OUT = "OUT"


class AlertType(str, enum.Enum):
    UNKNOWN_FACE = "UNKNOWN_FACE"
    PERSON_IN_ZONE = "PERSON_IN_ZONE"
    GESTURE_SIGNOUT = "GESTURE_SIGNOUT"
    SPOOF_ATTEMPT = "SPOOF_ATTEMPT"
    GEO_FENCE_VIOLATION = "GEO_FENCE_VIOLATION"
    SYSTEM = "SYSTEM"


class CameraStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    ERROR = "ERROR"


# ── Models ────────────────────────────────────────────────────────────────────

class Person(Base):
    """Registered person with face encodings."""

    __tablename__ = "persons"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    employee_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, unique=True)
    department: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    face_encoding_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    photo_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=func.now(), onupdate=func.now())

    attendance_records: Mapped[List["AttendanceLog"]] = relationship(
        "AttendanceLog", back_populates="person", cascade="all, delete-orphan"
    )
    alerts: Mapped[List["Alert"]] = relationship(
        "Alert", back_populates="person"
    )

    def __repr__(self) -> str:
        return f"<Person id={self.id} name={self.name}>"


class Camera(Base):
    """Camera / stream configuration."""

    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[str] = mapped_column(String(500), nullable=False)  # 0, "rtsp://...", url
    zone: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    geo_zone_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("geo_zones.id"), nullable=True
    )
    status: Mapped[CameraStatus] = mapped_column(
        Enum(CameraStatus), default=CameraStatus.INACTIVE
    )
    fps: Mapped[int] = mapped_column(Integer, default=15)
    width: Mapped[int] = mapped_column(Integer, default=640)
    height: Mapped[int] = mapped_column(Integer, default=480)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())

    attendance_records: Mapped[List["AttendanceLog"]] = relationship(
        "AttendanceLog", back_populates="camera"
    )
    alerts: Mapped[List["Alert"]] = relationship(
        "Alert", back_populates="camera"
    )
    geo_zone: Mapped[Optional["GeoZone"]] = relationship(
        "GeoZone", foreign_keys=[geo_zone_id]
    )

    def __repr__(self) -> str:
        return f"<Camera id={self.id} name={self.name} zone={self.zone}>"


class AttendanceLog(Base):
    """Attendance event (IN or OUT) for a person."""

    __tablename__ = "attendance_logs"
    __table_args__ = (
        Index("ix_attendance_person_ts", "person_id", "timestamp"),
        Index("ix_attendance_camera", "camera_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    person_id: Mapped[str] = mapped_column(String(36), ForeignKey("persons.id"), nullable=False)
    camera_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("cameras.id"), nullable=True
    )
    event: Mapped[AttendanceEvent] = mapped_column(Enum(AttendanceEvent), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=func.now(), nullable=False)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    geo_zone_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("geo_zones.id"), nullable=True
    )
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    person: Mapped["Person"] = relationship("Person", back_populates="attendance_records")
    camera: Mapped[Optional["Camera"]] = relationship("Camera", back_populates="attendance_records")

    def __repr__(self) -> str:
        return f"<AttendanceLog person={self.person_id} event={self.event} ts={self.timestamp}>"


class Alert(Base):
    """System alert triggered by recognition or gesture events."""

    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    alert_type: Mapped[AlertType] = mapped_column(Enum(AlertType), nullable=False)
    person_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("persons.id"), nullable=True
    )
    camera_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("cameras.id"), nullable=True
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    is_acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())

    person: Mapped[Optional["Person"]] = relationship("Person", back_populates="alerts")
    camera: Mapped[Optional["Camera"]] = relationship("Camera", back_populates="alerts")

    def __repr__(self) -> str:
        return f"<Alert type={self.alert_type} ts={self.created_at}>"


class GeoZone(Base):
    """Geographic zone for geo-fenced attendance."""

    __tablename__ = "geo_zones"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    radius_meters: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())

    def __repr__(self) -> str:
        return f"<GeoZone id={self.id} name={self.name} ({self.latitude}, {self.longitude})>"
