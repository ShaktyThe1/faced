"""
WebSocket endpoint for streaming MJPEG frames with live annotations.

Clients connect to /ws/stream/{camera_id} and receive base64-encoded
JPEG frames as JSON messages.

Face recognition runs in a background thread so frames are streamed
continuously without blocking the async event loop.
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import logging
from typing import Any, Dict, List

import cv2
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.camera_stream import camera_manager
from app.core.face_recognition_pipeline import FaceRecognitionPipeline, draw_recognition_results
from app.core.person_tags import person_tag_store

logger = logging.getLogger(__name__)
router = APIRouter()

_pipeline = FaceRecognitionPipeline()
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="face")


def _process_and_encode(frame: np.ndarray, camera_id: str) -> tuple:
    """Run face recognition + JPEG encode in a worker thread."""
    results = _pipeline.process_frame(frame)
    annotated = draw_recognition_results(
        frame.copy(),
        results,
        is_tagged=lambda pid: person_tag_store.is_tagged(pid, camera_id),
    )
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
    b64 = base64.b64encode(bytes(buf)).decode()
    faces = [
        {
            "name": r.name,
            "confidence": round(r.confidence, 3),
            "is_tagged": person_tag_store.is_tagged(r.person_id, camera_id),
        }
        for r in results
    ]
    return b64, faces


@router.websocket("/ws/stream/{camera_id}")
async def video_stream(websocket: WebSocket, camera_id: str):
    """
    Stream annotated JPEG frames over WebSocket.

    Protocol
    --------
    Client connects, server sends JSON messages::

        {
          "camera_id": "...",
          "frame": "<base64 JPEG>",
          "faces": [{"name": "Alice", "confidence": 0.92, "is_tagged": true}, ...],
          "tagged": [{"person_id": "...", "person_name": "Alice"}, ...]
        }

    ``tagged`` lists the persons currently pinned for this view; each face in
    ``faces`` carries an ``is_tagged`` flag so clients can keep the tagged
    person highlighted until the tag is removed.  Works the same for live
    cameras and playback streams (a camera whose source is a video file).
    """
    await websocket.accept()
    logger.info("WebSocket client connected for camera %s", camera_id)

    loop = asyncio.get_event_loop()
    # Most recent recognition results (updated asynchronously)
    latest_faces: List[dict] = []
    pending_task: asyncio.Future | None = None
    no_frame_count = 0

    try:
        while True:
            frame = camera_manager.get_frame(camera_id, timeout=0.5)
            if frame is None:
                no_frame_count += 1
                # Keep the WS alive even when camera is reconnecting
                if no_frame_count > 100:  # ~5 seconds of no frames
                    # Send a keepalive so the browser doesn't disconnect
                    try:
                        await websocket.send_json(
                            {"camera_id": camera_id, "frame": "", "faces": [], "status": "reconnecting"}
                        )
                    except Exception:
                        break
                await asyncio.sleep(0.05)
                continue

            no_frame_count = 0

            # If a recognition task finished, grab its results
            if pending_task is not None and pending_task.done():
                try:
                    _, latest_faces = pending_task.result()
                except Exception as exc:
                    logger.warning("Face processing error: %s", exc)
                pending_task = None

            # Kick off face recognition in background (non-blocking)
            if pending_task is None:
                pending_task = loop.run_in_executor(
                    _executor, _process_and_encode, frame.copy(), camera_id
                )

            # Always send the current frame immediately (fast path)
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64 = base64.b64encode(bytes(buf)).decode()

            tagged = [
                {"person_id": t.person_id, "person_name": t.person_name}
                for t in person_tag_store.list_tags(camera_id)
            ]
            await websocket.send_json(
                {"camera_id": camera_id, "frame": b64, "faces": latest_faces, "tagged": tagged}
            )
            await asyncio.sleep(1 / 15)  # ~15 fps to client

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected from camera %s", camera_id)
    except Exception as exc:
        logger.error("WebSocket error for camera %s: %s", camera_id, exc)
        try:
            await websocket.close()
        except Exception:
            pass
