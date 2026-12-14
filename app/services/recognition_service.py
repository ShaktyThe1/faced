"""
Recognition Service
===================
Ties together the face recognition pipeline, gesture detector,
attendance engine, and alert service into a single processing worker
for one camera stream.

ProcessingWorker.run() is meant to be executed in a background thread.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from app.core.attendance_logic import attendance_engine
from app.core.camera_stream import camera_manager
from app.core.face_recognition_pipeline import get_pipeline
from app.core.gesture_detection import Gesture, GestureDetector
from app.models import AttendanceEvent
from app.models.database import AsyncSessionLocal
from app.services.alert_service import alert_throttle
from config import settings

logger = logging.getLogger(__name__)


class ProcessingWorker:
    """
    One processing worker per camera stream.

    Reads frames → runs face recognition + gesture detection →
    calls the attendance engine → triggers alerts.
    """

    def __init__(
        self,
        camera_id: str,
        alert_callback=None,
    ) -> None:
        self.camera_id = camera_id
        self._alert_callback = alert_callback
        self._stop_event = threading.Event()
        # Shared pipeline: encodings live in memory once per process, not per camera
        self._face_pipeline = get_pipeline()
        self._gesture_detector = GestureDetector()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self) -> threading.Thread:
        """Start the worker in a background daemon thread."""
        t = threading.Thread(
            target=self._run_sync,
            name=f"worker-{self.camera_id}",
            daemon=True,
        )
        t.start()
        return t

    def stop(self) -> None:
        self._stop_event.set()

    # ── Internal ────────────────────────────────────────────────────────────

    def _run_sync(self) -> None:
        """Entry point for the worker thread.  Creates its own event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._process_loop())
        finally:
            self._loop.close()

    async def _process_loop(self) -> None:
        logger.info("Processing worker started for camera %s", self.camera_id)

        while not self._stop_event.is_set():
            frame = camera_manager.get_frame(self.camera_id, timeout=0.5)
            if frame is None:
                continue

            try:
                await self._process_frame(frame)
            except Exception as exc:
                logger.error(
                    "Processing error for camera %s: %s", self.camera_id, exc,
                    exc_info=True,
                )
                # Brief pause to avoid a tight error loop, then continue
                await asyncio.sleep(1)

        logger.info("Processing worker stopped for camera %s", self.camera_id)

    async def _process_frame(self, frame: np.ndarray) -> None:
        # ── Face recognition ────────────────────────────────────────────────
        results = self._face_pipeline.process_frame(frame)

        async with AsyncSessionLocal() as db:
            for res in results:
                # ── Liveness gate ────────────────────────────────────────────
                if not res.is_live:
                    logger.warning(
                        "Spoof/liveness failure: person=%s score=%.2f cam=%s",
                        res.name, res.liveness_score, self.camera_id,
                    )
                    if self._alert_callback and alert_throttle.should_send(
                        ("SPOOF_ATTEMPT", self.camera_id, res.person_id)
                    ):
                        snapshot = self._snapshot(frame)
                        await self._alert_callback(
                            "SPOOF_ATTEMPT",
                            person_id=res.person_id,
                            camera_id=self.camera_id,
                            message=(
                                f"Liveness check failed for '{res.name}' "
                                f"(score={res.liveness_score:.2f})"
                            ),
                            snapshot=snapshot,
                            db=db,
                        )
                    continue  # do NOT mark attendance for spoofed faces

                if res.person_id is None:
                    # Unknown face – trigger alert (throttled per camera so a
                    # stranger standing in view doesn't flood the alert log)
                    if settings.ALERT_UNKNOWN_FACE and self._alert_callback:
                        if alert_throttle.should_send(("UNKNOWN_FACE", self.camera_id)):
                            snapshot = self._snapshot(frame)
                            await self._alert_callback(
                                "UNKNOWN_FACE",
                                person_id=None,
                                camera_id=self.camera_id,
                                message="Unknown face detected",
                                snapshot=snapshot,
                                db=db,
                            )
                    continue

                # Mark IN automatically on entry
                if settings.MARK_IN_ON_ENTRY:
                    await attendance_engine.mark(
                        db,
                        person_id=res.person_id,
                        camera_id=self.camera_id,
                        event=AttendanceEvent.IN,
                        confidence=res.confidence,
                    )

            # ── Gesture detection ────────────────────────────────────────────
            if settings.GESTURE_SIGNOUT_ENABLED:
                gesture, _ = self._gesture_detector.process_frame(frame, self.camera_id)
                if gesture == Gesture.WAVE:
                    # Attribute the wave to the most-recently-seen live person
                    live_results = [r for r in results if r.is_live and r.person_id]
                    if live_results:
                        best = live_results[0]
                        await attendance_engine.mark(
                            db,
                            person_id=best.person_id,
                            camera_id=self.camera_id,
                            event=AttendanceEvent.OUT,
                            confidence=best.confidence,
                            notes="Gesture sign-out (wave)",
                        )

            await db.commit()

    @staticmethod
    def _snapshot(frame: np.ndarray) -> Optional[bytes]:
        """Encode frame as JPEG bytes for alert snapshots."""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return bytes(buf) if ok else None
