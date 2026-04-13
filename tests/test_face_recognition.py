"""
Tests for the face recognition pipeline.

These tests use synthetic numpy arrays (no real camera required).
face_recognition is mocked so tests run without dlib/CUDA.
"""
from __future__ import annotations

import pickle
import tempfile
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ── Helpers ──────────────────────────────────────────────────────────────────


def _random_encoding() -> np.ndarray:
    """Return a normalised 128-d float64 vector (mimics dlib face embedding)."""
    v = np.random.default_rng(0).random(128).astype(np.float64)
    return v / np.linalg.norm(v)


def _blank_frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestFaceRecognitionPipeline:
    """Unit tests for FaceRecognitionPipeline."""

    def setup_method(self):
        """Patch face_recognition and create a pipeline with a temp encodings dir."""
        self.tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmp.name)

        # Patch settings paths before import
        with patch("config.settings.ENCODINGS_DIR", tmp_path), \
             patch("config.settings.ENCODINGS_FILE", "encodings.pkl"):
            from app.core.face_recognition_pipeline import FaceRecognitionPipeline
            self.pipeline = FaceRecognitionPipeline()
            self.pipeline._encodings_path = tmp_path / "encodings.pkl"

    def teardown_method(self):
        self.tmp.cleanup()

    def test_process_frame_no_faces(self):
        """process_frame returns empty list when no faces detected."""
        with patch("face_recognition.face_locations", return_value=[]), \
             patch("face_recognition.face_encodings", return_value=[]):
            results = self.pipeline.process_frame(_blank_frame())
        assert results == []

    def test_process_frame_unknown_face(self):
        """A face with no match in store is labelled Unknown."""
        location = (50, 150, 150, 50)
        enc = _random_encoding()

        with patch("face_recognition.face_locations", return_value=[location]), \
             patch("face_recognition.face_encodings", return_value=[enc]), \
             patch("face_recognition.face_distance", return_value=np.array([0.8])):
            results = self.pipeline.process_frame(_blank_frame())

        assert len(results) == 1
        assert results[0].name == "Unknown"
        assert results[0].person_id is None

    def test_process_frame_known_face(self):
        """A face matching a stored encoding is correctly identified."""
        location = (50, 150, 150, 50)
        enc = _random_encoding()

        # Inject encoding directly
        self.pipeline._store.encodings = [enc]
        self.pipeline._store.names = ["Alice"]
        self.pipeline._store.person_ids = ["person-1"]

        with patch("face_recognition.face_locations", return_value=[location]), \
             patch("face_recognition.face_encodings", return_value=[enc]), \
             patch("face_recognition.face_distance", return_value=np.array([0.1])):
            results = self.pipeline.process_frame(_blank_frame())

        assert len(results) == 1
        assert results[0].name == "Alice"
        assert results[0].person_id == "person-1"
        assert results[0].confidence > 0.8

    def test_register_face_no_face_detected(self):
        """register_face returns False when no face is in the image."""
        with patch("face_recognition.face_locations", return_value=[]):
            ok = self.pipeline.register_face(_blank_frame(), "Bob", "person-2")
        assert ok is False

    def test_register_face_success(self):
        """register_face stores the encoding and saves to disk."""
        enc = _random_encoding()
        with patch("face_recognition.face_locations", return_value=[(10, 50, 50, 10)]), \
             patch("face_recognition.face_encodings", return_value=[enc]):
            ok = self.pipeline.register_face(_blank_frame(), "Carol", "person-3")

        assert ok is True
        assert len(self.pipeline._store.encodings) == 1
        assert self.pipeline._store.names[0] == "Carol"
        assert self.pipeline._store.person_ids[0] == "person-3"
        assert self.pipeline._encodings_path.exists()

    def test_remove_person(self):
        """remove_person deletes all encodings for the given person_id."""
        enc = _random_encoding()
        self.pipeline._store.encodings = [enc, enc]
        self.pipeline._store.names = ["Dave", "Dave"]
        self.pipeline._store.person_ids = ["p-4", "p-4"]

        count = self.pipeline.remove_person("p-4")
        assert count == 2
        assert len(self.pipeline._store.encodings) == 0

    def test_encodings_persistence(self):
        """Encodings written to disk can be reloaded."""
        enc = _random_encoding()
        data = {
            "encodings": [enc],
            "names": ["Eve"],
            "person_ids": ["p-5"],
        }
        with open(self.pipeline._encodings_path, "wb") as fh:
            pickle.dump(data, fh)

        self.pipeline.reload()
        assert self.pipeline.known_count() == 1
        assert self.pipeline._store.names[0] == "Eve"

    def test_confidence_within_bounds(self):
        """Confidence score is always in [0, 1]."""
        enc = _random_encoding()
        self.pipeline._store.encodings = [enc]
        self.pipeline._store.names = ["Frank"]
        self.pipeline._store.person_ids = ["p-6"]

        location = (10, 60, 60, 10)
        with patch("face_recognition.face_locations", return_value=[location]), \
             patch("face_recognition.face_encodings", return_value=[enc]), \
             patch("face_recognition.face_distance", return_value=np.array([0.45])):
            results = self.pipeline.process_frame(_blank_frame())

        assert 0.0 <= results[0].confidence <= 1.0

    def test_result_has_liveness_fields(self):
        """RecognitionResult carries is_live and liveness_score fields."""
        location = (50, 150, 150, 50)
        enc = _random_encoding()

        with patch("face_recognition.face_locations", return_value=[location]), \
             patch("face_recognition.face_encodings", return_value=[enc]), \
             patch("face_recognition.face_distance", return_value=np.array([0.8])):
            results = self.pipeline.process_frame(_blank_frame())

        assert len(results) == 1
        assert hasattr(results[0], "is_live")
        assert hasattr(results[0], "liveness_score")
        assert isinstance(results[0].is_live, bool)
        assert 0.0 <= results[0].liveness_score <= 1.0

    def test_liveness_disabled_always_live(self):
        """When LIVENESS_ENABLED=False every face reports is_live=True."""
        from unittest.mock import patch as _patch
        location = (50, 150, 150, 50)
        enc = _random_encoding()

        with _patch("config.settings.LIVENESS_ENABLED", False), \
             patch("face_recognition.face_locations", return_value=[location]), \
             patch("face_recognition.face_encodings", return_value=[enc]), \
             patch("face_recognition.face_distance", return_value=np.array([0.8])):
            results = self.pipeline.process_frame(_blank_frame())

        assert results[0].is_live is True
        assert results[0].liveness_score == 1.0

