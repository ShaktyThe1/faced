"""
Tests for geo-fencing service and API.
"""
from __future__ import annotations

import math

import pytest

from app.services.geo_fence_service import haversine_distance, is_within_zone


class TestHaversineDistance:
    """Test the haversine distance calculation."""

    def test_same_point_returns_zero(self):
        dist = haversine_distance(40.7128, -74.0060, 40.7128, -74.0060)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_known_distance_new_york_to_los_angeles(self):
        # NYC: 40.7128, -74.0060  LA: 34.0522, -118.2437
        dist = haversine_distance(40.7128, -74.0060, 34.0522, -118.2437)
        # ~3944 km
        assert 3_900_000 < dist < 4_000_000

    def test_short_distance(self):
        # Two points ~111m apart (about 0.001 degrees latitude)
        lat1, lon1 = 0.0, 0.0
        lat2, lon2 = 0.001, 0.0
        dist = haversine_distance(lat1, lon1, lat2, lon2)
        assert 100 < dist < 120  # ~111m

    def test_equator_one_degree_longitude(self):
        # At equator, 1 degree longitude ≈ 111.32 km
        dist = haversine_distance(0.0, 0.0, 0.0, 1.0)
        assert 110_000 < dist < 112_000

    def test_symmetric(self):
        d1 = haversine_distance(40.0, -74.0, 34.0, -118.0)
        d2 = haversine_distance(34.0, -118.0, 40.0, -74.0)
        assert d1 == pytest.approx(d2, abs=1e-6)


class TestIsWithinZone:
    """Test the zone boundary check."""

    def test_inside_zone(self):
        # Point 50m from zone centre, radius 100m
        assert is_within_zone(0.0, 0.0, 0.0004, 0.0, 100.0) is True

    def test_outside_zone(self):
        # Point ~11km from zone centre, radius 100m
        assert is_within_zone(0.0, 0.0, 0.1, 0.0, 100.0) is False

    def test_exactly_on_boundary(self):
        # Use the exact distance as the radius
        dist = haversine_distance(0.0, 0.0, 0.001, 0.0)
        assert is_within_zone(0.0, 0.0, 0.001, 0.0, dist) is True

    def test_large_radius(self):
        # 50km radius should include a nearby point
        assert is_within_zone(40.71, -74.01, 40.72, -74.00, 50000.0) is True

    def test_zero_distance(self):
        assert is_within_zone(10.0, 20.0, 10.0, 20.0, 1.0) is True
