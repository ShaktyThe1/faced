"""
API integration tests using FastAPI TestClient.

These tests use an in-memory SQLite database (no side effects).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """Create a test client with an in-memory database."""
    import asyncio
    import threading
    from unittest.mock import AsyncMock, patch
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from app.models.database import Base

    # Create a dedicated in-memory engine for tests
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    TestSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )

    def _setup():
        """Run DB setup in its own thread + event loop."""
        loop = asyncio.new_event_loop()
        try:
            async def _init():
                async with test_engine.begin() as conn:
                    await conn.run_sync(Base.metadata.create_all)
            loop.run_until_complete(_init())
        finally:
            loop.close()

    t = threading.Thread(target=_setup, daemon=True)
    t.start()
    t.join(timeout=10)
    assert t.is_alive() is False, "DB setup timed out"

    async def override_get_db():
        async with TestSessionLocal() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    from app.main import app
    from app.models.database import get_db

    app.dependency_overrides[get_db] = override_get_db

    # Suppress the real init_db() in startup to avoid file-DB side effects
    with patch("app.main.init_db", new_callable=AsyncMock):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c

    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def token(client):
    """Obtain a valid admin JWT token."""
    res = client.post("/api/auth/login", json={"username": "admin", "password": "changeme"})
    assert res.status_code == 200
    return res.json()["access_token"]


@pytest.fixture(scope="module")
def auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


class TestHealthCheck:
    def test_health(self, client):
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"


class TestAuth:
    def test_login_success(self, client):
        res = client.post("/api/auth/login", json={"username": "admin", "password": "changeme"})
        assert res.status_code == 200
        assert "access_token" in res.json()

    def test_login_wrong_password(self, client):
        res = client.post("/api/auth/login", json={"username": "admin", "password": "wrong"})
        assert res.status_code == 401

    def test_protected_route_without_token(self, client):
        res = client.get("/api/persons")
        assert res.status_code == 401


class TestPersons:
    def test_create_and_list(self, client, auth_headers):
        # Create
        res = client.post(
            "/api/persons",
            json={"name": "Alice Test", "employee_id": None, "department": "Engineering"},
            headers=auth_headers,
        )
        assert res.status_code == 201
        person = res.json()
        assert person["name"] == "Alice Test"
        assert person["department"] == "Engineering"

        # List
        res = client.get("/api/persons", headers=auth_headers)
        assert res.status_code == 200
        names = [p["name"] for p in res.json()]
        assert "Alice Test" in names

    def test_get_person(self, client, auth_headers):
        # Create a person first
        res = client.post(
            "/api/persons",
            json={"name": "Bob Test"},
            headers=auth_headers,
        )
        pid = res.json()["id"]

        res = client.get(f"/api/persons/{pid}", headers=auth_headers)
        assert res.status_code == 200
        assert res.json()["name"] == "Bob Test"

    def test_update_person(self, client, auth_headers):
        res = client.post("/api/persons", json={"name": "Carol"}, headers=auth_headers)
        pid = res.json()["id"]

        res = client.patch(
            f"/api/persons/{pid}",
            json={"department": "Marketing"},
            headers=auth_headers,
        )
        assert res.status_code == 200
        assert res.json()["department"] == "Marketing"

    def test_delete_person(self, client, auth_headers):
        res = client.post("/api/persons", json={"name": "Temp"}, headers=auth_headers)
        pid = res.json()["id"]

        res = client.delete(f"/api/persons/{pid}", headers=auth_headers)
        assert res.status_code == 204

        res = client.get(f"/api/persons/{pid}", headers=auth_headers)
        assert res.status_code == 404

    def test_get_nonexistent_person(self, client, auth_headers):
        res = client.get("/api/persons/nonexistent-id", headers=auth_headers)
        assert res.status_code == 404


class TestCameras:
    def test_create_and_list(self, client, auth_headers):
        res = client.post(
            "/api/cameras",
            json={"name": "Entrance Cam", "source": "0", "zone": "entrance"},
            headers=auth_headers,
        )
        assert res.status_code == 201
        cam = res.json()
        assert cam["name"] == "Entrance Cam"
        assert cam["zone"] == "entrance"

        res = client.get("/api/cameras", headers=auth_headers)
        assert res.status_code == 200
        assert any(c["name"] == "Entrance Cam" for c in res.json())

    def test_update_camera(self, client, auth_headers):
        res = client.post(
            "/api/cameras", json={"name": "Test Cam", "source": "rtsp://x"}, headers=auth_headers
        )
        cid = res.json()["id"]

        res = client.patch(
            f"/api/cameras/{cid}",
            json={"fps": 30},
            headers=auth_headers,
        )
        assert res.status_code == 200
        assert res.json()["fps"] == 30

    def test_delete_camera(self, client, auth_headers):
        res = client.post(
            "/api/cameras", json={"name": "Del Cam", "source": "0"}, headers=auth_headers
        )
        cid = res.json()["id"]
        res = client.delete(f"/api/cameras/{cid}", headers=auth_headers)
        assert res.status_code == 204


class TestAttendance:
    def test_attendance_today_empty(self, client, auth_headers):
        res = client.get("/api/attendance/today", headers=auth_headers)
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_attendance_filter(self, client, auth_headers):
        res = client.get(
            "/api/attendance?start=2024-01-01T00:00:00&end=2024-01-31T23:59:59",
            headers=auth_headers,
        )
        assert res.status_code == 200


class TestAlerts:
    def test_list_alerts(self, client, auth_headers):
        res = client.get("/api/alerts", headers=auth_headers)
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_list_unacked_alerts(self, client, auth_headers):
        res = client.get("/api/alerts?unacknowledged_only=true", headers=auth_headers)
        assert res.status_code == 200

    def test_acknowledge_all(self, client, auth_headers):
        res = client.post("/api/alerts/acknowledge-all", headers=auth_headers)
        assert res.status_code == 200
        assert "acknowledged" in res.json()

    def test_delete_nonexistent_alert(self, client, auth_headers):
        res = client.delete("/api/alerts/nonexistent-id", headers=auth_headers)
        assert res.status_code == 404


class TestReports:
    def test_csv_export(self, client, auth_headers):
        res = client.get(
            "/api/reports/csv?start=2024-01-01&end=2024-12-31",
            headers=auth_headers,
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/csv")
        body = res.content.decode("utf-8-sig")
        assert "Person" in body
        assert "Timestamp" in body

    def test_csv_export_requires_dates(self, client, auth_headers):
        res = client.get("/api/reports/csv", headers=auth_headers)
        assert res.status_code == 422

    def test_excel_export(self, client, auth_headers):
        res = client.get(
            "/api/reports/excel?start=2024-01-01&end=2024-12-31",
            headers=auth_headers,
        )
        assert res.status_code == 200


class TestHealthExtended:
    def test_health_contains_metrics(self, client):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert "cameras" in data
        assert "inference_mode" in data

    def test_health_has_known_faces_and_uptime(self, client):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert "known_faces" in data
        assert "uptime_seconds" in data


class TestPersonValidation:
    def test_invalid_email_rejected(self, client, auth_headers):
        res = client.post(
            "/api/persons",
            json={"name": "Bad Email", "email": "not-an-email"},
            headers=auth_headers,
        )
        assert res.status_code == 422

    def test_valid_email_accepted(self, client, auth_headers):
        res = client.post(
            "/api/persons",
            json={"name": "Good Email", "email": "person@example.com"},
            headers=auth_headers,
        )
        assert res.status_code == 201
        assert res.json()["email"] == "person@example.com"


class TestPhotoUploadValidation:
    def test_invalid_extension_rejected(self, client, auth_headers):
        pid = client.post(
            "/api/persons", json={"name": "Pic Target"}, headers=auth_headers
        ).json()["id"]
        res = client.post(
            f"/api/persons/{pid}/photo",
            files={"file": ("evil.exe", b"MZ\x90\x00", "application/octet-stream")},
            headers=auth_headers,
        )
        assert res.status_code == 400

    def test_photo_without_face_rejected(self, client, auth_headers):
        pid = client.post(
            "/api/persons", json={"name": "No Face"}, headers=auth_headers
        ).json()["id"]
        res = client.post(
            f"/api/persons/{pid}/photo",
            files={"file": ("photo.jpg", b"\xff\xd8\xff" + b"\x00" * 256, "image/jpeg")},
            headers=auth_headers,
        )
        # face_recognition is mocked to detect no faces → 422
        assert res.status_code == 422
