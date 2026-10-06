"""
Tests for person tagging: tag store, API endpoints, and tagged highlighting.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.core.person_tags import PersonTagStore


class TestPersonTagStore:
    def setup_method(self):
        self.store = PersonTagStore()

    def test_tag_and_is_tagged(self):
        self.store.tag("p1", "Alice", camera_id="cam1")
        assert self.store.is_tagged("p1", "cam1")
        # Camera-scoped tag does not leak to other cameras
        assert not self.store.is_tagged("p1", "cam2")
        assert not self.store.is_tagged("p2", "cam1")

    def test_global_tag_applies_to_all_cameras(self):
        self.store.tag("p1", "Alice", camera_id=None)
        assert self.store.is_tagged("p1", "cam1")
        assert self.store.is_tagged("p1", "playback")
        assert self.store.is_tagged("p1", None)

    def test_is_tagged_none_person(self):
        assert not self.store.is_tagged(None, "cam1")

    def test_untag(self):
        self.store.tag("p1", "Alice", camera_id="cam1")
        assert self.store.untag("p1", "cam1") is True
        assert not self.store.is_tagged("p1", "cam1")
        # Removing again returns False
        assert self.store.untag("p1", "cam1") is False

    def test_untag_person_everywhere(self):
        self.store.tag("p1", "Alice", camera_id=None)
        self.store.tag("p1", "Alice", camera_id="cam1")
        self.store.tag("p2", "Bob", camera_id="cam1")
        removed = self.store.untag_person_everywhere("p1")
        assert removed == 2
        assert not self.store.is_tagged("p1", "cam1")
        assert self.store.is_tagged("p2", "cam1")

    def test_list_tags_for_camera_includes_global(self):
        self.store.tag("p1", "Alice", camera_id=None)
        self.store.tag("p2", "Bob", camera_id="cam1")
        self.store.tag("p3", "Carol", camera_id="cam2")

        cam1_tags = {t.person_id for t in self.store.list_tags("cam1")}
        assert cam1_tags == {"p1", "p2"}
        all_tags = {t.person_id for t in self.store.list_tags()}
        assert all_tags == {"p1", "p2", "p3"}

    def test_retag_refreshes_not_duplicates(self):
        self.store.tag("p1", "Alice", camera_id="cam1")
        self.store.tag("p1", "Alice", camera_id="cam1")
        assert len(self.store.list_tags()) == 1


class TestTaggedDrawing:
    """draw_recognition_results honours the is_tagged predicate."""

    def _make_result(self):
        from app.core.face_recognition_pipeline import RecognitionResult
        return RecognitionResult(
            face_location=(10, 100, 110, 10),
            name="Alice",
            person_id="p1",
            confidence=0.9,
        )

    def test_tagged_face_draws_badge(self):
        import cv2
        from app.core.face_recognition_pipeline import draw_recognition_results

        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        res = self._make_result()
        cv2.putText.reset_mock()
        out = draw_recognition_results(frame, [res], is_tagged=lambda pid: pid == "p1")
        assert out is frame
        # Tagged faces draw the extra "* TAGGED" badge → ≥2 putText calls
        texts = [c.args[1] for c in cv2.putText.call_args_list]
        assert any("TAGGED" in str(t) for t in texts)

    def test_untagged_face_no_badge(self):
        import cv2
        from app.core.face_recognition_pipeline import draw_recognition_results

        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        res = self._make_result()
        cv2.putText.reset_mock()
        draw_recognition_results(frame, [res], is_tagged=lambda pid: False)
        texts = [c.args[1] for c in cv2.putText.call_args_list]
        assert not any("TAGGED" in str(t) for t in texts)

    def test_no_predicate_backward_compatible(self):
        from app.core.face_recognition_pipeline import draw_recognition_results

        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        # Should not raise without the is_tagged argument
        draw_recognition_results(frame, [self._make_result()])


@pytest.fixture(scope="module")
def client():
    """FastAPI test client with in-memory DB (same pattern as test_api)."""
    import asyncio
    import threading
    from unittest.mock import AsyncMock, patch
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from fastapi.testclient import TestClient
    from app.models.database import Base

    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    TestSessionLocal = async_sessionmaker(
        bind=test_engine, class_=AsyncSession, expire_on_commit=False,
        autoflush=False, autocommit=False,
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
    assert t.is_alive() is False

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
    token = res.json()["access_token"]
    return {"Authorization": "Bearer " + res.json()["access_token"]}


class TestTagsAPI:
    def _create_person(self, client, headers, name="Tag Target"):
        res = client.post("/api/persons", json={"name": name}, headers=headers)
        assert res.status_code == 201
        return res.json()["id"]

    def test_tag_person_globally(self, client, auth_headers):
        from app.core.person_tags import person_tag_store
        person_tag_store.clear()

        pid = self._create_person(client, auth_headers)
        res = client.post("/api/tags", json={"person_id": pid}, headers=auth_headers)
        assert res.status_code == 201
        body = res.json()
        assert body["person_id"] == pid
        assert body["camera_id"] is None

        # Tag is visible in the list and applies to any camera
        res = client.get("/api/tags", headers=auth_headers)
        assert any(t["person_id"] == pid for t in res.json())
        assert person_tag_store.is_tagged(pid, "any-camera")

    def test_tag_person_for_camera_and_untag(self, client, auth_headers):
        from app.core.person_tags import person_tag_store
        person_tag_store.clear()

        pid = self._create_person(client, auth_headers, "Scoped Tag")
        cam = client.post(
            "/api/cameras", json={"name": "Tag Cam", "source": "0"}, headers=auth_headers
        ).json()

        res = client.post(
            "/api/tags",
            json={"person_id": pid, "camera_id": cam["id"]},
            headers=auth_headers,
        )
        assert res.status_code == 201

        res = client.get(f"/api/tags?camera_id={cam['id']}", headers=auth_headers)
        assert any(t["person_id"] == pid for t in res.json())

        res = client.delete(
            f"/api/tags?person_id={pid}&camera_id={cam['id']}", headers=auth_headers
        )
        assert res.status_code == 204
        assert not person_tag_store.is_tagged(pid, cam["id"])

    def test_tag_unknown_person_404(self, client, auth_headers):
        res = client.post(
            "/api/tags", json={"person_id": "no-such-person"}, headers=auth_headers
        )
        assert res.status_code == 404

    def test_untag_missing_404(self, client, auth_headers):
        res = client.delete(
            "/api/tags?person_id=not-tagged", headers=auth_headers
        )
        assert res.status_code == 404

    def test_tags_require_auth(self, client):
        assert client.get("/api/tags").status_code == 401
        assert client.post("/api/tags", json={"person_id": "x"}).status_code == 401
