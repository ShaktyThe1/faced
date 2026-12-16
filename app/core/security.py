"""
Security helpers
================
Self-contained primitives used across the app:

- :func:`validate_camera_source` — allowlist validation of camera/RTSP/file
  sources before they are handed to OpenCV/FFmpeg.  Mitigates SSRF and
  local-file-read abuse (e.g. FFmpeg RTSP-redirect CVE-2026-107698) by
  rejecting unexpected schemes outright.
- :func:`get_security_headers` — OWASP-aligned response headers.
- :class:`AuditLogger` — append-only JSONL audit trail for security-relevant
  events (logins, CRUD on persons/cameras/geo-zones, alert acknowledgement).
"""
from __future__ import annotations

import ipaddress
import json
import logging
import socket
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ── Camera source validation ──────────────────────────────────────────────────

# Network schemes we accept for remote streams.  Everything else (file://,
# tcp://, udp://, gopher://, data://, …) is rejected so a malicious source
# cannot make FFmpeg fetch internal services or local files.
_ALLOWED_STREAM_SCHEMES = {"rtsp", "rtsps", "rtmp", "http", "https"}

# Local file extensions accepted for playback sources
_ALLOWED_FILE_EXTENSIONS = {
    ".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".mpg", ".mpeg", ".ts",
}


class CameraSourceError(ValueError):
    """Raised when a camera source fails validation."""


def validate_camera_source(source: str) -> str:
    """
    Validate a camera source string.

    Accepts:
    - a device index (``"0"``, ``"1"``, …)
    - a network stream URL with an allow-listed scheme
      (``rtsp://``, ``rtsps://``, ``rtmp://``, ``http://``, ``https://``)
    - a local video-file path with a known media extension (playback)

    Raises :class:`CameraSourceError` for anything else.
    """
    if source is None:
        raise CameraSourceError("Camera source is required")
    source = str(source).strip()
    if not source:
        raise CameraSourceError("Camera source must not be empty")
    if len(source) > 2048:
        raise CameraSourceError("Camera source is too long")

    # Device index (webcam)
    if source.isdigit():
        return source

    parsed = urlparse(source)

    # Network stream URLs
    if parsed.scheme:
        scheme = parsed.scheme.lower()
        if scheme in _ALLOWED_STREAM_SCHEMES:
            if not parsed.hostname:
                raise CameraSourceError("Stream URL must include a host")
            return source
        if len(scheme) == 1:
            # Windows drive letter (C:\...) → treat as a local file path
            return _validate_file_source(source)
        raise CameraSourceError(
            f"Unsupported source scheme '{scheme}://'. "
            f"Allowed: {', '.join(sorted(_ALLOWED_STREAM_SCHEMES))}"
        )

    # No scheme → local file path (playback)
    return _validate_file_source(source)


def _validate_file_source(source: str) -> str:
    suffix = Path(source).suffix.lower()
    if suffix not in _ALLOWED_FILE_EXTENSIONS:
        raise CameraSourceError(
            f"Unsupported file type '{suffix or '(none)'}' for a local source. "
            "Provide a device index, an rtsp/http(s) URL, or a video file."
        )
    return source


def is_private_host(hostname: str) -> bool:
    """
    Return True if *hostname* resolves to a private/loopback/link-local address.

    Useful as an optional SSRF guard for remote streams; disabled by default
    because legitimate cameras normally live on private LAN addresses.
    """
    try:
        infos = socket.getaddrinfo(hostname, None)
    except (socket.gaierror, UnicodeError):
        return True
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return True
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return True
    return False


# ── Security headers ──────────────────────────────────────────────────────────

def get_security_headers(is_https: bool) -> Dict[str, str]:
    """Return OWASP-aligned security response headers."""
    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "X-XSS-Protection": "0",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        # Restrictive CSP.  The admin SPA loads Bootstrap + icons from jsDelivr
        # and uses inline event handlers, so script-src keeps 'unsafe-inline'
        # for now (a nonce-based CSP would require refactoring the SPA).
        "Content-Security-Policy": (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "font-src 'self' https://cdn.jsdelivr.net; "
            "img-src 'self' data: blob:; "
            "connect-src 'self' ws: wss:; "
            "frame-ancestors 'none'; "
            "base-uri 'self'"
        ),
    }
    if is_https:
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return headers


# ── Audit logging ─────────────────────────────────────────────────────────────

class AuditLogger:
    """
    Append-only JSONL audit trail.

    Each event is one JSON object per line:
    ``{"ts": ..., "event": ..., "actor": ..., "detail": {...}}``
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def enable(self) -> None:
        self._enabled = True

    def log(self, event: str, actor: Optional[str] = None, **detail) -> None:
        if not self._enabled:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "actor": actor,
            "detail": detail,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except OSError as exc:  # never let auditing break the request
            logger.warning("Audit log write failed: %s", exc)


_audit_logger: Optional[AuditLogger] = None


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        from config import settings
        _audit_logger = AuditLogger(settings.DATA_DIR / "audit" / "audit.jsonl")
    return _audit_logger
