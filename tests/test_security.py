"""
Tests for the security helpers: camera-source validation, security headers,
and the audit logger.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.security import (
    AuditLogger,
    CameraSourceError,
    get_security_headers,
    validate_camera_source,
)


class TestCameraSourceValidation:
    def test_device_index_accepted(self):
        assert validate_camera_source("0") == "0"
        assert validate_camera_source("2") == "2"

    def test_rtsp_accepted(self):
        src = "rtsp://192.168.1.10:554/stream"
        assert validate_camera_source(src) == src

    def test_http_https_accepted(self):
        for src in ("http://cam.local/live", "https://cam.local/live.m3u8"):
            assert validate_camera_source(src) == src

    def test_rtmp_accepted(self):
        assert validate_camera_source("rtmp://host/live") == "rtmp://host/live"

    def test_file_scheme_rejected(self):
        with pytest.raises(CameraSourceError):
            validate_camera_source("file:///etc/passwd")

    def test_tcp_scheme_rejected(self):
        with pytest.raises(CameraSourceError):
            validate_camera_source("tcp://169.254.169.254/latest/meta-data")

    def test_gopher_data_rejected(self):
        for bad in ("gopher://x", "data://x", "udp://x"):
            with pytest.raises(CameraSourceError):
                validate_camera_source(bad)

    def test_local_video_file_accepted(self):
        assert validate_camera_source("/data/clips/entrance.mp4") == "/data/clips/entrance.mp4"

    def test_local_non_media_file_rejected(self):
        with pytest.raises(CameraSourceError):
            validate_camera_source("/etc/passwd")

    def test_empty_rejected(self):
        with pytest.raises(CameraSourceError):
            validate_camera_source("")
        with pytest.raises(CameraSourceError):
            validate_camera_source("   ")

    def test_stream_without_host_rejected(self):
        with pytest.raises(CameraSourceError):
            validate_camera_source("rtsp://")

    def test_windows_drive_video_accepted(self):
        assert validate_camera_source(r"C:\clips\cam.mp4") == r"C:\clips\cam.mp4"


class TestSecurityHeaders:
    def test_always_present(self):
        h = get_security_headers(is_https=False)
        assert h["X-Content-Type-Options"] == "nosniff"
        assert h["X-Frame-Options"] == "DENY"
        assert "Content-Security-Policy" in h
        assert h["Referrer-Policy"] == "no-referrer"

    def test_hsts_only_on_https(self):
        assert "Strict-Transport-Security" not in get_security_headers(False)
        assert "Strict-Transport-Security" in get_security_headers(True)

    def test_csp_allows_existing_cdn(self):
        csp = get_security_headers(False)["Content-Security-Policy"]
        assert "cdn.jsdelivr.net" in csp
        assert "frame-ancestors 'none'" in csp


class TestAuditLogger:
    def test_writes_jsonl(self, tmp_path: Path):
        path = tmp_path / "audit" / "audit.jsonl"
        logger = AuditLogger(path)
        logger.log("login_success", actor="admin", ip="127.0.0.1")
        logger.log("person_created", person_id="p1")

        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        assert first["event"] == "login_success"
        assert first["actor"] == "admin"
        assert first["detail"]["ip"] == "127.0.0.1"
        assert "ts" in first
        second = json.loads(lines[1])
        assert second["event"] == "person_created"
        assert second["detail"]["person_id"] == "p1"

    def test_disabled_logger_writes_nothing(self, tmp_path: Path):
        path = tmp_path / "audit.jsonl"
        logger = AuditLogger(path)
        logger.disable()
        logger.log("login_failed", actor="x")
        assert not path.exists()

    def test_creates_parent_dirs(self, tmp_path: Path):
        path = tmp_path / "nested" / "deep" / "audit.jsonl"
        AuditLogger(path).log("event")
        assert path.exists()
