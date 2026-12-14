"""
Alert Service
=============
Creates alert records in the database and optionally sends email/push
notifications.
"""
from __future__ import annotations

import asyncio
import logging
import smtplib
import threading
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, Hashable, List, Optional
from datetime import datetime, timezone

import cv2
import numpy as np

from app.models import Alert, AlertType
from app.models.database import AsyncSessionLocal
from config import settings

logger = logging.getLogger(__name__)

try:
    import aiosmtplib  # type: ignore[import]
    _AIOSMTPLIB_AVAILABLE = True
except ImportError:
    _AIOSMTPLIB_AVAILABLE = False


class AlertThrottle:
    """
    Rate-limits repeated alerts with the same key.

    A camera pointed at an unknown person would otherwise generate an alert
    (and a snapshot, and an email) for every processed frame.  The throttle
    suppresses repeats of the same key for ``cooldown_seconds``.
    """

    def __init__(self, cooldown_seconds: float) -> None:
        self._cooldown = cooldown_seconds
        self._last_sent: Dict[Hashable, float] = {}
        self._lock = threading.Lock()

    def should_send(self, key: Hashable) -> bool:
        """Return True (and record the send) if *key* is not in cooldown."""
        if self._cooldown <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            last = self._last_sent.get(key)
            if last is not None and now - last < self._cooldown:
                return False
            self._last_sent[key] = now
            return True

    def reset(self, key: Optional[Hashable] = None) -> None:
        """Clear one key, or every key when *key* is None."""
        with self._lock:
            if key is None:
                self._last_sent.clear()
            else:
                self._last_sent.pop(key, None)


# Module-level throttle shared by all processing workers
alert_throttle = AlertThrottle(settings.ALERT_THROTTLE_SECONDS)


class AlertService:
    """Creates DB alert records and dispatches notifications."""

    async def trigger(
        self,
        alert_type: str,
        message: str,
        person_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        snapshot: Optional[bytes] = None,
        db=None,
    ) -> Alert:
        snapshot_path = None
        if snapshot:
            snapshot_path = self._save_snapshot(snapshot, alert_type)

        alert = Alert(
            alert_type=AlertType(alert_type),
            person_id=person_id,
            camera_id=camera_id,
            message=message,
            snapshot_path=str(snapshot_path) if snapshot_path else None,
        )

        if db is not None:
            db.add(alert)
            await db.flush()
        else:
            async with AsyncSessionLocal() as session:
                session.add(alert)
                await session.commit()
                await session.refresh(alert)

        logger.info("Alert triggered: type=%s msg=%s", alert_type, message)

        if settings.ALERT_EMAIL_ENABLED:
            await self._send_email(alert_type, message, snapshot_path)

        return alert

    # ── Private helpers ─────────────────────────────────────────────────────

    def _save_snapshot(self, jpeg_bytes: bytes, alert_type: str) -> Optional[Path]:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        path = settings.DATA_DIR / "snapshots" / f"{alert_type}_{ts}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.write_bytes(jpeg_bytes)
            return path
        except OSError as exc:
            logger.error("Failed to save snapshot: %s", exc)
            return None

    async def _send_email(
        self,
        alert_type: str,
        message: str,
        snapshot_path: Optional[Path],
    ) -> None:
        if not settings.SMTP_USERNAME or not settings.ALERT_EMAIL_TO:
            return

        msg = MIMEMultipart()
        msg["From"] = settings.ALERT_EMAIL_FROM or settings.SMTP_USERNAME
        msg["To"] = ", ".join(settings.ALERT_EMAIL_TO)
        msg["Subject"] = f"[FaceAttend Alert] {alert_type}"
        body = f"Alert: {alert_type}\n\n{message}"
        if snapshot_path:
            body += f"\n\nSnapshot saved at: {snapshot_path}"
        msg.attach(MIMEText(body, "plain"))

        try:
            if _AIOSMTPLIB_AVAILABLE:
                await aiosmtplib.send(
                    msg,
                    hostname=settings.SMTP_HOST,
                    port=settings.SMTP_PORT,
                    username=settings.SMTP_USERNAME,
                    password=settings.SMTP_PASSWORD,
                    start_tls=True,
                    timeout=10,
                )
            else:
                # Fallback: run the blocking smtplib send in a thread so the
                # async event loop is never stalled by SMTP I/O.
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._send_email_sync, msg)
            logger.info("Alert email sent for %s", alert_type)
        except Exception as exc:
            logger.error("Failed to send alert email: %s", exc)

    @staticmethod
    def _send_email_sync(msg: MIMEMultipart) -> None:
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=10) as smtp:
            smtp.starttls()
            smtp.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
            smtp.sendmail(
                msg["From"],
                settings.ALERT_EMAIL_TO,
                msg.as_string(),
            )


alert_service = AlertService()
