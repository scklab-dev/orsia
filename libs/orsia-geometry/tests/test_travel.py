"""Check travel times and chord lengths against WGS84 equatorial geometry."""

from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.ellipsoid import WGS84_SEMIMAJOR_AXIS_M
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_geometry.geolocation.travel import ground_travel_clock, projected_separation_m

INTERVAL = TimeInterval(datetime(2026, 1, 1, tzinfo=UTC), -0.5, 0.5)
INWARD = np.array([-1, 0, 0], dtype=np.float64)


def equatorial_track(acceleration=200.0, height_m=500_000.0):
    def poses(times_s):
        # A ray parallel to -X hits the equator at arc coordinate a*t²/2.
        radius = WGS84_SEMIMAJOR_AXIS_M
        origins = np.zeros((times_s.size, 3), dtype=np.float64)
        origins[:, 0] = radius + height_m
        origins[:, 1] = radius * np.sin(0.5 * acceleration * times_s**2 / radius)
        return origins, np.broadcast_to(np.eye(3, dtype=np.float64), (times_s.size, 3, 3))

    return OpticalPoseModel(INTERVAL, poses)


def test_arrivals_count_both_legs_of_a_reversal():
    direction = INWARD.copy()
    arrival = ground_travel_clock(equatorial_track(), direction, INTERVAL)
    direction *= -1  # Refinement must still use the original direction.
    assert arrival(0) == -0.5
    assert arrival(25) == 0
    assert arrival(50) == 0.5
    assert arrival(51) == np.inf
    assert arrival(21) == pytest.approx(-0.2, abs=1e-10)
    assert arrival(29) == pytest.approx(0.2, abs=1e-10)
    for distance in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="distance"):
            arrival(distance)


def test_clock_requires_resolvable_motion_and_valid_contacts():
    with pytest.raises(ValueError, match="motion"):
        ground_travel_clock(equatorial_track(0), INWARD, INTERVAL)
    with pytest.raises(ValueError, match="intersect"):
        ground_travel_clock(equatorial_track(), -INWARD, INTERVAL)
    with pytest.raises(ValueError, match="above"):
        ground_travel_clock(equatorial_track(0, height_m=0), INWARD, INTERVAL)
    with pytest.raises(ValueError, match="shape"):
        ground_travel_clock(equatorial_track(), INWARD[None, :], INTERVAL)


def test_simultaneous_separation_is_a_chord_even_for_a_stationary_track():
    track = equatorial_track(0)
    origin, _ = track.at(0)
    angle = 0.1
    contact = WGS84_SEMIMAJOR_AXIS_M * np.array([np.cos(angle), np.sin(angle), 0], dtype=np.float64)
    right = (contact - origin) / np.linalg.norm(contact - origin)
    left = right.copy()
    left[1] *= -1
    assert projected_separation_m(track, left, right, 0) == pytest.approx(2 * contact[1], abs=1e-8)
    assert projected_separation_m(track, left, left, INTERVAL.stop_s) == 0
    with pytest.raises(ValueError, match="covering"):
        projected_separation_m(track, left, right, 1)
    with pytest.raises(ValueError, match="intersect"):
        projected_separation_m(track, left, -right, 0)
