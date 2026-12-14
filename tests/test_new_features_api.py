"""
Tests for geo-zone, mobile, and edge sync API endpoints.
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

    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    TestSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )

    def _setup():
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

    with patch("app.main.init_db", new_callable=AsyncMock):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c

    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def auth_headers(client):
    res = client.post("/api/auth/login", json={"username": "admin", "password": "changeme"})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


# ── Geo-Zone API Tests ───────────────────────────────────────────────────────

class TestGeoZones:
    def test_create_geo_zone(self, client, auth_headers):
        res = client.post(
            "/api/geo-zones",
            json={
                "name": "Office HQ",
                "latitude": 40.7128,
                "longitude": -74.0060,
                "radius_meters": 200.0,
                "description": "Main office building",
            },
            headers=auth_headers,
        )
        assert res.status_code == 201
        data = res.json()
        assert data["name"] == "Office HQ"
        assert data["latitude"] == 40.7128
        assert data["longitude"] == -74.0060
        assert data["radius_meters"] == 200.0
        assert data["is_active"] is True

    def test_list_geo_zones(self, client, auth_headers):
        res = client.get("/api/geo-zones", headers=auth_headers)
        assert res.status_code == 200
        zones = res.json()
        assert isinstance(zones, list)
        assert len(zones) >= 1

    def test_get_geo_zone(self, client, auth_headers):
        # Create first
        res = client.post(
            "/api/geo-zones",
            json={"name": "Test Zone", "latitude": 10.0, "longitude": 20.0},
            headers=auth_headers,
        )
        zone_id = res.json()["id"]

        res = client.get(f"/api/geo-zones/{zone_id}", headers=auth_headers)
        assert res.status_code == 200
        assert res.json()["name"] == "Test Zone"

    def test_update_geo_zone(self, client, auth_headers):
        res = client.post(
            "/api/geo-zones",
            json={"name": "Update Zone", "latitude": 30.0, "longitude": 40.0},
            headers=auth_headers,
        )
        zone_id = res.json()["id"]

        res = client.patch(
            f"/api/geo-zones/{zone_id}",
            json={"radius_meters": 500.0},
            headers=auth_headers,
        )
        assert res.status_code == 200
        assert res.json()["radius_meters"] == 500.0

    def test_delete_geo_zone(self, client, auth_headers):
        res = client.post(
            "/api/geo-zones",
            json={"name": "Delete Zone", "latitude": 50.0, "longitude": 60.0},
            headers=auth_headers,
        )
        zone_id = res.json()["id"]

        res = client.delete(f"/api/geo-zones/{zone_id}", headers=auth_headers)
        assert res.status_code == 204

        res = client.get(f"/api/geo-zones/{zone_id}", headers=auth_headers)
        assert res.status_code == 404

    def test_check_location_inside(self, client, auth_headers):
        # Create a zone
        res = client.post(
            "/api/geo-zones",
            json={"name": "Check Zone", "latitude": 0.0, "longitude": 0.0, "radius_meters": 1000.0},
            headers=auth_headers,
        )
        zone_id = res.json()["id"]

        # Check a point inside
        res = client.post(
            "/api/geo-zones/check",
            json={"latitude": 0.001, "longitude": 0.001, "geo_zone_id": zone_id},
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["is_inside"] is True

    def test_check_location_outside(self, client, auth_headers):
        res = client.post(
            "/api/geo-zones",
            json={"name": "Small Zone", "latitude": 0.0, "longitude": 0.0, "radius_meters": 10.0},
            headers=auth_headers,
        )
        zone_id = res.json()["id"]

        # Check a point far outside
        res = client.post(
            "/api/geo-zones/check",
            json={"latitude": 1.0, "longitude": 1.0, "geo_zone_id": zone_id},
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["is_inside"] is False
        assert data["distance_meters"] > 10

    def test_get_nonexistent_geo_zone(self, client, auth_headers):
        res = client.get("/api/geo-zones/nonexistent-id", headers=auth_headers)
        assert res.status_code == 404


# ── Mobile API Tests ─────────────────────────────────────────────────────────

class TestMobileAPI:
    def test_dashboard(self, client, auth_headers):
        res = client.get("/api/mobile/dashboard", headers=auth_headers)
        assert res.status_code == 200
        data = res.json()
        assert "total_persons" in data
        assert "checked_in_today" in data
        assert "checked_out_today" in data
        assert "active_cameras" in data
        assert "active_geo_zones" in data
        assert "recent_alerts" in data

    def test_checkin_nonexistent_person(self, client, auth_headers):
        res = client.post(
            "/api/mobile/checkin",
            json={
                "person_id": "nonexistent",
                "latitude": 40.7128,
                "longitude": -74.0060,
            },
            headers=auth_headers,
        )
        assert res.status_code == 404

    def test_checkin_and_checkout(self, client, auth_headers):
        # Create a person
        res = client.post(
            "/api/persons",
            json={"name": "Mobile User"},
            headers=auth_headers,
        )
        person_id = res.json()["id"]

        # Create a geo-zone near the check-in location
        client.post(
            "/api/geo-zones",
            json={
                "name": "Checkin Zone",
                "latitude": 40.7128,
                "longitude": -74.0060,
                "radius_meters": 1000.0,
            },
            headers=auth_headers,
        )

        # Check in
        res = client.post(
            "/api/mobile/checkin",
            json={
                "person_id": person_id,
                "latitude": 40.7128,
                "longitude": -74.0060,
            },
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["event"] == "IN"
        assert data["geo_verified"] is True

        # Check out (wait for cooldown not needed since it's a different event type)
        res = client.post(
            "/api/mobile/checkout",
            json={
                "person_id": person_id,
                "latitude": 40.7128,
                "longitude": -74.0060,
            },
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["event"] == "OUT"

    def test_checkin_outside_geofence_creates_alert(self, client, auth_headers):
        """A rejected mobile check-in must raise a GEO_FENCE_VIOLATION alert."""
        # Zone far from the check-in coordinates (Sydney, far from all other
        # zones created by other tests in this module)
        client.post(
            "/api/geo-zones",
            json={
                "name": "Sydney Office",
                "latitude": -33.86,
                "longitude": 151.20,
                "radius_meters": 100.0,
            },
            headers=auth_headers,
        )
        res = client.post(
            "/api/persons", json={"name": "Remote User"}, headers=auth_headers
        )
        person_id = res.json()["id"]

        # Check in from Paris – far outside every zone created by any test
        # (the NYC "Checkin Zone" has a 1000 m radius; Paris is ~5800 km away)
        res = client.post(
            "/api/mobile/checkin",
            json={"person_id": person_id, "latitude": 48.8566, "longitude": 2.3522},
            headers=auth_headers,
        )
        assert res.status_code == 200
        assert res.json()["success"] is False
        assert res.json()["geo_verified"] is False

        alerts = client.get(
            "/api/alerts?limit=500", headers=auth_headers
        ).json()
        assert any(
            a["alert_type"] == "GEO_FENCE_VIOLATION" and a["person_id"] == person_id
            for a in alerts
        )

    def test_attendance_history(self, client, auth_headers):
        # Create person
        res = client.post(
            "/api/persons",
            json={"name": "History User"},
            headers=auth_headers,
        )
        person_id = res.json()["id"]

        res = client.get(
            f"/api/mobile/attendance/history?person_id={person_id}",
            headers=auth_headers,
        )
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_attendance_summary(self, client, auth_headers):
        res = client.get("/api/mobile/attendance/summary", headers=auth_headers)
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_attendance_summary_with_date(self, client, auth_headers):
        res = client.get(
            "/api/mobile/attendance/summary?date=2024-06-15",
            headers=auth_headers,
        )
        assert res.status_code == 200


# ── Edge Sync API Tests ──────────────────────────────────────────────────────

class TestEdgeSyncAPI:
    def test_register_device(self, client, auth_headers):
        res = client.post(
            "/api/edge/register",
            json={
                "device_id": "mac-mini-m4-001",
                "device_name": "Mac Mini M4 Office",
                "device_type": "mac-mini",
                "capabilities": ["onnx", "face_detection", "face_recognition"],
            },
            headers=auth_headers,
        )
        assert res.status_code == 201
        data = res.json()
        assert data["device_id"] == "mac-mini-m4-001"
        assert data["device_name"] == "Mac Mini M4 Office"
        assert data["is_active"] is True

    def test_list_devices(self, client, auth_headers):
        res = client.get("/api/edge/devices", headers=auth_headers)
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_sync_attendance(self, client, auth_headers):
        # Register device first
        client.post(
            "/api/edge/register",
            json={
                "device_id": "test-device-001",
                "device_name": "Test Device",
            },
            headers=auth_headers,
        )

        # Create a person for the sync
        res = client.post(
            "/api/persons",
            json={"name": "Edge User"},
            headers=auth_headers,
        )
        person_id = res.json()["id"]

        # Sync attendance
        res = client.post(
            "/api/edge/sync",
            json={
                "device_id": "test-device-001",
                "attendance_records": [
                    {
                        "person_id": person_id,
                        "event": "IN",
                        "confidence": 0.95,
                        "notes": "Edge sync test",
                    }
                ],
            },
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["synced_records"] == 1
        assert "server_timestamp" in data

    def test_sync_is_idempotent(self, client, auth_headers):
        """Re-syncing the same record (edge retry) must not duplicate rows."""
        client.post(
            "/api/edge/register",
            json={"device_id": "idem-device", "device_name": "Idem Device"},
            headers=auth_headers,
        )
        res = client.post(
            "/api/persons", json={"name": "Idem User"}, headers=auth_headers
        )
        person_id = res.json()["id"]

        record = {
            "person_id": person_id,
            "event": "IN",
            "timestamp": "2024-05-01T09:00:00",
            "confidence": 0.9,
        }
        first = client.post(
            "/api/edge/sync",
            json={"device_id": "idem-device", "attendance_records": [record]},
            headers=auth_headers,
        )
        assert first.status_code == 200
        assert first.json()["synced_records"] == 1

        second = client.post(
            "/api/edge/sync",
            json={"device_id": "idem-device", "attendance_records": [record]},
            headers=auth_headers,
        )
        assert second.status_code == 200
        body = second.json()
        assert body["synced_records"] == 0
        assert body["skipped_duplicates"] == 1

    def test_sync_unregistered_device(self, client, auth_headers):
        res = client.post(
            "/api/edge/sync",
            json={"device_id": "unregistered-device", "attendance_records": []},
            headers=auth_headers,
        )
        assert res.status_code == 404

    def test_runtime_info(self, client, auth_headers):
        res = client.get("/api/edge/runtime-info", headers=auth_headers)
        assert res.status_code == 200
        data = res.json()
        assert "inference_mode" in data
        assert "edge_sync_enabled" in data

    def test_download_encodings_not_found(self, client, auth_headers):
        res = client.get("/api/edge/encodings", headers=auth_headers)
        # No encodings file in test environment
        assert res.status_code == 404
