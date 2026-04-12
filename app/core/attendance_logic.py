"""
Attendance Logic
================
Encapsulates the business rules for marking IN/OUT events:

- Cooldown: the same person cannot generate two events of the same type
  within ``ATTENDANCE_COOLDOWN_SECONDS``.
- Auto IN: first sighting of a person → mark IN.
- Wave gesture → mark OUT.
- Duplicate suppression: if the last event for a person is already IN,
  another IN is ignored (and vice-versa for OUT).

All state is in-memory plus persisted in the database via the async session.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AttendanceEvent, AttendanceLog
from config import settings

logger = logging.getLogger(__name__)


class _PersonState:
    """Tracks the last event type and timestamp for one person."""

    __slots__ = ("last_event", "last_ts")

    def __init__(self) -> None:
        self.last_event: Optional[AttendanceEvent] = None
        self.last_ts: Optional[datetime] = None


class AttendanceEngine:
    """
    Stateful attendance marking engine.

    Keeps a lightweight in-memory cache (``_states``) to avoid querying the
    database on every frame.  The cache is hydrated lazily on first access
    for each person.

    Usage
    -----
    engine = AttendanceEngine()
    log = await engine.mark(db, person_id, camera_id, AttendanceEvent.IN, confidence)
    """

    def __init__(self) -> None:
        self._states: Dict[str, _PersonState] = {}

    # ── Public API ─────────────────────────────────────────────────────────

    async def mark(
        self,
        db: AsyncSession,
        person_id: str,
        camera_id: Optional[str],
        event: AttendanceEvent,
        confidence: float = 1.0,
        notes: Optional[str] = None,
    ) -> Optional[AttendanceLog]:
        """
        Try to mark an attendance event.

        Returns the created :class:`AttendanceLog` or ``None`` if the event
        was suppressed by the cooldown / deduplication rules.
        """
        state = await self._get_state(db, person_id)
        now = datetime.now(timezone.utc)

        # ── Deduplication ──────────────────────────────────────────────────
        if state.last_event == event:
            if state.last_ts is not None:
                elapsed = (now - state.last_ts.replace(tzinfo=timezone.utc)).total_seconds()
                if elapsed < settings.ATTENDANCE_COOLDOWN_SECONDS:
                    logger.debug(
                        "Attendance suppressed: person=%s event=%s elapsed=%.1fs",
                        person_id, event, elapsed,
                    )
                    return None

        # ── Create record ──────────────────────────────────────────────────
        log = AttendanceLog(
            person_id=person_id,
            camera_id=camera_id,
            event=event,
            timestamp=now,
            confidence=confidence,
            notes=notes,
        )
        db.add(log)
        await db.flush()

        # Update in-memory state
        state.last_event = event
        state.last_ts = now

        logger.info(
            "Attendance marked: person=%s event=%s ts=%s cam=%s",
            person_id, event, now.isoformat(), camera_id,
        )
        return log

    async def get_last_event(
        self, db: AsyncSession, person_id: str
    ) -> Tuple[Optional[AttendanceEvent], Optional[datetime]]:
        """Return (last_event, last_timestamp) for a person."""
        state = await self._get_state(db, person_id)
        return state.last_event, state.last_ts

    def invalidate(self, person_id: str) -> None:
        """Remove cached state for a person (forces DB reload on next access)."""
        self._states.pop(person_id, None)

    # ── Private helpers ────────────────────────────────────────────────────

    async def _get_state(self, db: AsyncSession, person_id: str) -> _PersonState:
        if person_id in self._states:
            return self._states[person_id]

        # Hydrate from DB: find the most recent log for this person
        result = await db.execute(
            select(AttendanceLog)
            .where(AttendanceLog.person_id == person_id)
            .order_by(AttendanceLog.timestamp.desc())
            .limit(1)
        )
        last_log = result.scalar_one_or_none()

        state = _PersonState()
        if last_log:
            state.last_event = last_log.event
            state.last_ts = last_log.timestamp

        self._states[person_id] = state
        return state


# Module-level singleton
attendance_engine = AttendanceEngine()
