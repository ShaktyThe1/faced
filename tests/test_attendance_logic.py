"""
Tests for the attendance logic engine.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models import AttendanceEvent


@pytest.fixture
def engine():
    from app.core.attendance_logic import AttendanceEngine
    return AttendanceEngine()


@pytest.fixture
def mock_db():
    """Minimal async session mock."""
    db = AsyncMock()
    db.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=None)))
    db.add = MagicMock()
    db.flush = AsyncMock()
    return db


class TestAttendanceEngine:
    """Unit tests for AttendanceEngine."""

    @pytest.mark.asyncio
    async def test_first_event_is_always_recorded(self, engine, mock_db):
        """First IN event for a new person should always be accepted."""
        log = await engine.mark(mock_db, "p-1", "cam-1", AttendanceEvent.IN, 0.9)
        assert log is not None
        assert log.event == AttendanceEvent.IN

    @pytest.mark.asyncio
    async def test_duplicate_event_within_cooldown_is_suppressed(self, engine, mock_db):
        """Identical event within cooldown period should return None."""
        # First mark
        await engine.mark(mock_db, "p-2", "cam-1", AttendanceEvent.IN, 0.9)
        # Second mark immediately – should be suppressed
        log = await engine.mark(mock_db, "p-2", "cam-1", AttendanceEvent.IN, 0.9)
        assert log is None

    @pytest.mark.asyncio
    async def test_different_event_allowed_after_in(self, engine, mock_db):
        """OUT event after IN should not be suppressed (different event type)."""
        await engine.mark(mock_db, "p-3", "cam-1", AttendanceEvent.IN, 0.9)
        log = await engine.mark(mock_db, "p-3", "cam-1", AttendanceEvent.OUT, 0.85)
        assert log is not None
        assert log.event == AttendanceEvent.OUT

    @pytest.mark.asyncio
    async def test_event_allowed_after_cooldown_expires(self, engine, mock_db):
        """Same event type is allowed after the cooldown period."""
        await engine.mark(mock_db, "p-4", "cam-1", AttendanceEvent.IN, 0.9)
        # Manually set last_ts to be older than cooldown
        state = engine._states["p-4"]
        state.last_ts = datetime.now(timezone.utc) - timedelta(seconds=60)

        log = await engine.mark(mock_db, "p-4", "cam-1", AttendanceEvent.IN, 0.9)
        assert log is not None

    @pytest.mark.asyncio
    async def test_invalidate_removes_cached_state(self, engine, mock_db):
        """invalidate() forces re-hydration from DB on next access."""
        await engine.mark(mock_db, "p-5", "cam-1", AttendanceEvent.IN, 0.9)
        assert "p-5" in engine._states
        engine.invalidate("p-5")
        assert "p-5" not in engine._states

    @pytest.mark.asyncio
    async def test_confidence_stored_on_log(self, engine, mock_db):
        """Confidence value is stored on the AttendanceLog object."""
        log = await engine.mark(mock_db, "p-6", "cam-1", AttendanceEvent.IN, 0.93)
        assert log.confidence == pytest.approx(0.93)
