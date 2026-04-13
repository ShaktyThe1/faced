"""
Shared test configuration and module-level mocks.

cv2 and face_recognition are large native packages (dlib, OpenCV) that are
not installed in the lightweight CI environment.  We register minimal
MagicMock stand-ins in ``sys.modules`` *before* any test module is imported,
so that the modules under test can be loaded and the individual tests can
override specific behaviours with ``unittest.mock.patch``.

The mocks use ``setdefault`` so they are skipped when the real packages are
already installed (e.g. a developer running tests locally with the full stack).
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import numpy as np
import pytest


# ── cv2 mock ──────────────────────────────────────────────────────────────────

def _build_cv2_mock() -> MagicMock:
    mock = MagicMock(name="cv2")
    # Colour-space conversion constants
    mock.COLOR_BGR2RGB = 4
    mock.COLOR_BGR2GRAY = 6
    mock.CV_64F = 6
    mock.FILLED = -1
    mock.FONT_HERSHEY_SIMPLEX = 0
    mock.IMWRITE_JPEG_QUALITY = 1

    # Functions used by the pipeline – return sensible defaults
    mock.cvtColor.side_effect = lambda img, _code: np.asarray(img).copy()
    # Return a random-noise Laplacian so the default liveness score is above
    # the threshold and process_frame tests pass without extra mocking.
    _rng = np.random.default_rng(0)
    mock.Laplacian.side_effect = lambda img, _dtype: (
        _rng.standard_normal(np.asarray(img).shape[:2]) * 20.0 + 50.0
    )
    mock.imencode.return_value = (True, np.zeros(100, dtype=np.uint8))
    mock.imread.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
    mock.resize.side_effect = lambda img, size: np.zeros((*size[::-1], img.shape[2]) if img.ndim == 3 else size[::-1], dtype=img.dtype)
    mock.rectangle.return_value = None
    mock.putText.return_value = None
    return mock


# ── face_recognition mock ─────────────────────────────────────────────────────

def _build_face_recognition_mock() -> MagicMock:
    mock = MagicMock(name="face_recognition")
    mock.face_locations.return_value = []
    mock.face_encodings.return_value = []
    mock.face_distance.return_value = np.array([], dtype=np.float64)
    return mock


# ── Register mocks before any test module imports ────────────────────────────
# Use setdefault so that locally-installed packages take precedence.
sys.modules.setdefault("cv2", _build_cv2_mock())
sys.modules.setdefault("face_recognition", _build_face_recognition_mock())
