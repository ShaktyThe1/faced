"""
Alert Service
=============
Creates alert records in the database and optionally sends email/push
notifications.
"""
from __future__ import annotations

import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import List, Optional
from datetime import datetime, timezone

import cv2
import numpy as np

from app.models import Alert, AlertType
from app.models.database import AsyncSessionLocal
from config import settings

logger = logging.getLogger(__name__)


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
        try:
            msg = MIMEMultipart()
            msg["From"] = settings.ALERT_EMAIL_FROM or settings.SMTP_USERNAME
            msg["To"] = ", ".join(settings.ALERT_EMAIL_TO)
            msg["Subject"] = f"[FaceAttend Alert] {alert_type}"
            body = f"Alert: {alert_type}\n\n{message}"
            if snapshot_path:
                body += f"\n\nSnapshot saved at: {snapshot_path}"
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=10) as smtp:
                smtp.starttls()
                smtp.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
                smtp.sendmail(
                    msg["From"],
                    settings.ALERT_EMAIL_TO,
                    msg.as_string(),
                )
            logger.info("Alert email sent for %s", alert_type)
        except Exception as exc:
            logger.error("Failed to send alert email: %s", exc)


alert_service = AlertService()
