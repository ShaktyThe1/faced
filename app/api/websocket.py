"""
WebSocket endpoint for streaming MJPEG frames with live annotations.

Clients connect to /ws/stream/{camera_id} and receive base64-encoded
JPEG frames as JSON messages.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, Dict

import cv2

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.camera_stream import camera_manager
from app.core.face_recognition_pipeline import FaceRecognitionPipeline, draw_recognition_results

logger = logging.getLogger(__name__)
router = APIRouter()

_pipeline = FaceRecognitionPipeline()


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
          "faces": [{"name": "Alice", "confidence": 0.92}, ...]
        }
    """
    await websocket.accept()
    logger.info("WebSocket client connected for camera %s", camera_id)

    try:
        while True:
            frame = camera_manager.get_frame(camera_id, timeout=0.5)
            if frame is None:
                await asyncio.sleep(0.05)
                continue

            results = _pipeline.process_frame(frame)
            annotated = draw_recognition_results(frame.copy(), results)

            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64 = base64.b64encode(bytes(buf)).decode()

            faces = [
                {"name": r.name, "confidence": round(r.confidence, 3)}
                for r in results
            ]

            await websocket.send_json(
                {"camera_id": camera_id, "frame": b64, "faces": faces}
            )
            await asyncio.sleep(1 / 15)  # ~15 fps to client

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected from camera %s", camera_id)
    except Exception as exc:
        logger.error("WebSocket error for camera %s: %s", camera_id, exc)
        await websocket.close()
