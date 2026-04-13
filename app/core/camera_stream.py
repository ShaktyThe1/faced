"""
Camera Stream Processing
========================
Handles one or more camera/RTSP streams concurrently using a thread-per-camera
design backed by a thread-safe frame queue.

Each CameraStream:
- Reads frames in a dedicated thread at its configured FPS
- Puts the latest frame into a bounded queue (drop oldest on overflow)
- Provides a ``read()`` method for the processing worker to consume frames

CameraManager:
- Manages a dict of running streams keyed by camera_id
- Provides start / stop / restart operations
- Exposes a ``get_frame(camera_id)`` convenience method
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import settings

logger = logging.getLogger(__name__)

# Maximum frames held in memory per camera (older frames are dropped)
_QUEUE_MAXSIZE = 2


@dataclass
class StreamStats:
    frames_read: int = 0
    frames_dropped: int = 0
    errors: int = 0
    last_frame_ts: float = 0.0


class CameraStream:
    """
    Wraps a single OpenCV VideoCapture and reads frames in a background thread.

    Parameters
    ----------
    camera_id:  Unique identifier (matches the database Camera.id).
    source:     Anything accepted by cv2.VideoCapture (int index, file path,
                RTSP / HTTP URL, etc.)
    fps:        Target capture rate.  Reading is throttled to this value.
    """

    def __init__(
        self,
        camera_id: str,
        source: str | int,
        fps: int = 15,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.camera_id = camera_id
        self.source = source
        self.fps = max(1, fps)
        self.width = width
        self.height = height

        self._cap: Optional[cv2.VideoCapture] = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.stats = StreamStats()
        self.is_running = False

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"cam-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        self.is_running = True
        logger.info("Camera stream started: id=%s source=%s", self.camera_id, self.source)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=8)
        # Ensure capture is fully released (thread may have already released it)
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self.is_running = False
        logger.info("Camera stream stopped: id=%s", self.camera_id)

    def restart(self) -> None:
        self.stop()
        time.sleep(1)
        self.start()

    # ── Frame Access ───────────────────────────────────────────────────────

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """
        Return the most recent frame, or None if the stream is empty/dead.
        Blocks for up to *timeout* seconds.
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # ── Background Thread ──────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        interval = 1.0 / self.fps
        consecutive_failures = 0
        max_backoff = 30  # seconds

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._open_capture()
                if self._cap is None:
                    # Exponential backoff: 5s, 10s, 20s, 30s (capped)
                    delay = min(settings.CAMERA_RECONNECT_DELAY * (2 ** consecutive_failures), max_backoff)
                    consecutive_failures += 1
                    logger.info(
                        "Camera %s: reconnecting in %ds (attempt %d)",
                        self.camera_id, delay, consecutive_failures,
                    )
                    self._stop_event.wait(delay)
                    continue
                else:
                    consecutive_failures = 0  # reset on successful open

            t0 = time.monotonic()
            try:
                ret, frame = self._cap.read()
            except Exception as exc:
                logger.warning("Camera %s: read exception: %s", self.camera_id, exc)
                ret, frame = False, None

            if not ret or frame is None:
                self.stats.errors += 1
                consecutive_failures += 1
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
                # Brief wait before reconnect
                delay = min(settings.CAMERA_RECONNECT_DELAY * (2 ** min(consecutive_failures, 4)), max_backoff)
                logger.warning(
                    "Camera %s: frame read failed, reconnecting in %ds.",
                    self.camera_id, delay,
                )
                self._stop_event.wait(delay)
                continue

            consecutive_failures = 0
            self.stats.frames_read += 1
            self.stats.last_frame_ts = time.time()

            # Resize to configured resolution
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

            # Non-blocking put; drop oldest frame if full
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.stats.frames_dropped += 1
                except queue.Empty:
                    pass
            self._queue.put_nowait(frame)

            # Throttle to target FPS
            elapsed = time.monotonic() - t0
            sleep_for = interval - elapsed
            if sleep_for > 0:
                self._stop_event.wait(sleep_for)

    def _open_capture(self) -> None:
        try:
            src = int(self.source) if str(self.source).isdigit() else self.source
            # For RTSP streams: use TCP transport and set timeouts
            if isinstance(src, str) and src.startswith("rtsp"):
                # Force TCP transport via environment variable (avoids FFmpeg threading issues)
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                # Prefer TCP for reliable LAN streaming
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)
            else:
                cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                logger.error("Camera %s: cannot open source '%s'.", self.camera_id, self.source)
                self.stats.errors += 1
                self._cap = None
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            # Reduce RTSP buffer to avoid stale frames
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap
            logger.info("Camera %s: opened source '%s'.", self.camera_id, self.source)
        except Exception as exc:
            logger.error("Camera %s: error opening capture: %s", self.camera_id, exc)
            self._cap = None


class CameraManager:
    """
    Manages multiple concurrent camera streams.

    Thread-safe: all public methods acquire a lock.
    """

    def __init__(self) -> None:
        self._streams: Dict[str, CameraStream] = {}
        self._lock = threading.Lock()

    def add_camera(
        self,
        camera_id: str,
        source: str | int,
        fps: int = 15,
        width: int = 640,
        height: int = 480,
        auto_start: bool = True,
    ) -> CameraStream:
        with self._lock:
            if camera_id in self._streams:
                old = self._streams.pop(camera_id)
                logger.warning("Camera %s already registered, stopping old stream.", camera_id)
                old.stop()
                # Give FFmpeg time to fully release resources
                time.sleep(1)

            stream = CameraStream(
                camera_id=camera_id,
                source=source,
                fps=fps,
                width=width,
                height=height,
            )
            self._streams[camera_id] = stream
            if auto_start:
                stream.start()
            return stream

    def remove_camera(self, camera_id: str) -> None:
        with self._lock:
            stream = self._streams.pop(camera_id, None)
            if stream:
                stream.stop()

    def get_frame(self, camera_id: str, timeout: float = 1.0) -> Optional[np.ndarray]:
        with self._lock:
            stream = self._streams.get(camera_id)
        if stream is None:
            return None
        return stream.read(timeout=timeout)

    def get_stream(self, camera_id: str) -> Optional[CameraStream]:
        with self._lock:
            return self._streams.get(camera_id)

    def list_cameras(self) -> Dict[str, bool]:
        """Returns {camera_id: is_running} mapping."""
        with self._lock:
            return {cid: s.is_running for cid, s in self._streams.items()}

    def stop_all(self) -> None:
        with self._lock:
            for stream in self._streams.values():
                stream.stop()
            self._streams.clear()

    def stats(self) -> Dict[str, StreamStats]:
        with self._lock:
            return {cid: s.stats for cid, s in self._streams.items()}


# Module-level singleton – imported by the API and processing workers
camera_manager = CameraManager()
