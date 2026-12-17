"""Check platform pointing against analytical ground tracks and mounted optical axes."""

from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.geodetic import to_geocentric
from orsia_geometry.frames import CartesianStates, Frame, transform_states
from orsia_geometry.geolocation.jitter import GaussianJitter, JitterHistory
from orsia_geometry.geolocation.pointing import AlongTrackScan, Nadir, StareAt
from orsia_geometry.geolocation.pose import OpticalMount, Platform
from orsia_geometry.geolocation.rays import rays_to_ground

EPOCH = datetime(2025, 6, 1, tzinfo=UTC)
INTERVAL = TimeInterval(EPOCH, 0, 10)
IDENTITY = OpticalMount(np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
A = 6378137.0


def _equatorial(t):
    # Vary angular speed so that scaling elapsed time and scaling longitude differ.
    dt = t - 5
    lon = 0.001 * dt + 0.00001 * dt**2
    c, s, zero = np.cos(lon), np.sin(lon), np.zeros_like(t)
    position = (A + 500000) * np.column_stack((c, s, zero))
    velocity = (A + 500000) * (0.001 + 0.00002 * dt[:, None]) * np.column_stack((-s, c, zero))
    return CartesianStates(EPOCH, "ITRF", t, position, velocity)


@pytest.mark.parametrize("frame", ["ITRF", "GCRS", "TEME"])
def test_half_rate_scan_keeps_exposure_origin_and_rescales_ground_track(frame: Frame, monkeypatch):
    monkeypatch.setenv("SATKIT_OFFLINE", "1")

    def orbit(t):
        return transform_states(_equatorial(t), to_frame=frame, validity=INTERVAL)

    pose = Platform(
        trajectory=orbit,
        frame=frame,
        validity=INTERVAL,
        pointing=AlongTrackScan(speed_ratio=0.5, reference_time_s=5.0),
    ).optical_pose(IDENTITY)
    times = np.array([10, 5, 0, 10], dtype=np.float64)
    origins, rotations = pose.evaluate(times)
    np.testing.assert_allclose(origins, _equatorial(times).positions_m, atol=1e-8, rtol=0)
    np.testing.assert_allclose(rotations[:, 2, 1], -1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(pose.at(5)[1], rotations[1], atol=1e-14, rtol=0)
    assert rotations[0, 1, 2] < 0 < rotations[2, 1, 2]
    ground = rays_to_ground(
        np.broadcast_to(np.array([0, 0, 1], dtype=np.float64), origins.shape),
        times,
        pose_model=pose,
        surface="ellipsoid",
    )
    np.testing.assert_allclose(
        ground.ground_llh[:, 1], [0.0025625, 0, -0.0024375, 0.0025625], atol=1e-14, rtol=0
    )


def test_nadir_is_geodetic_and_mount_acts_on_both_origin_and_axes():
    lat = np.float64(0.7)
    lon = np.float64(0.2)
    height = np.float64(700000)
    position = to_geocentric(lat, lon, height)

    def point(dt, h):
        return to_geocentric(lat + dt * 0.0008, lon + dt * 0.0006, h)

    # Independent centred chords for the same angular rates at two heights.
    velocity = (point(0.1, height) - point(-0.1, height)) / 0.2
    along = point(0.1, np.float64(0)) - point(-0.1, np.float64(0))
    x = along / np.linalg.norm(along)
    z = (point(0, np.float64(0)) - position) / height
    y = np.cross(z, x)
    mount = OpticalMount(
        np.array([3, 0, 1], dtype=np.float64),
        np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
    )
    pose = Platform(
        validity=INTERVAL,
        trajectory=lambda t: CartesianStates(
            EPOCH, "ITRF", t, position[None, :], velocity[None, :]
        ),
        frame="ITRF",
        pointing=Nadir(),
    ).optical_pose(mount)
    origin, rotation = pose.at(0)
    np.testing.assert_allclose(origin, position + 3 * x + z, atol=1e-8, rtol=0)
    np.testing.assert_allclose(rotation, np.column_stack((y, z, x)), atol=1e-8, rtol=0)


def test_scan_limits_and_fixed_site_snapshot():
    site = np.array([A, 0, 0], dtype=np.float64)
    stare = StareAt(site)
    site[:] = 0
    times = np.array([0, 5, 8], dtype=np.float64)

    def axes(law):
        pose = Platform(_equatorial, validity=INTERVAL, frame="ITRF", pointing=law).optical_pose(
            IDENTITY
        )
        return pose.evaluate(times)[1]

    np.testing.assert_allclose(axes(AlongTrackScan(1, 5)), axes(Nadir()), atol=1e-14, rtol=0)
    np.testing.assert_allclose(axes(AlongTrackScan(0, 5)), axes(stare), atol=1e-14, rtol=0)
    direction = np.array([A, 0, 0], dtype=np.float64) - _equatorial(times).positions_m
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    np.testing.assert_allclose(axes(stare)[:, :, 2], direction, atol=1e-14, rtol=0)


def test_orientation_choice_and_scan_support_checked_at_construction():
    with pytest.raises(ValueError, match="exactly one"):
        Platform(_equatorial, validity=INTERVAL, frame="ITRF")
    with pytest.raises(ValueError, match="exactly one"):
        Platform(
            _equatorial,
            validity=INTERVAL,
            frame="ITRF",
            attitude=lambda t: np.broadcast_to(IDENTITY.optical_to_platform, (len(t), 3, 3)),
            pointing=Nadir(),
        )
    with pytest.raises(ValueError, match="reference_time_s"):
        Platform(
            _equatorial,
            validity=INTERVAL,
            frame="ITRF",
            pointing=AlongTrackScan(0.5, 11),
        )
    with pytest.raises(ValueError, match="speed_ratio"):
        AlongTrackScan(-0.1, 5)
    with pytest.raises(ValueError, match="reference_time_s"):
        AlongTrackScan(0.5, np.nan)
    with pytest.raises(ValueError, match="site_itrf_m"):
        StareAt(np.array([A, 0, np.inf], dtype=np.float64))


def test_vertical_motion_does_not_define_platform_roll():
    def vertical(t):
        # At the pole, cos(pi/2) leaves roundoff in the tangent plane.
        position = np.array([[0, 0, 7000000]], dtype=np.float64)
        velocity = np.array([[0, 0, 100]], dtype=np.float64)
        return CartesianStates(EPOCH, "ITRF", t, position, velocity)

    pose = Platform(vertical, validity=INTERVAL, frame="ITRF", pointing=Nadir()).optical_pose(
        IDENTITY
    )
    with pytest.raises(ValueError, match="nadir velocity"):
        pose.at(5)


def test_auxiliary_scan_states_must_also_match_the_query():
    scan = Platform(
        validity=INTERVAL,
        trajectory=lambda t: _equatorial(np.floor(t)),
        frame="ITRF",
        pointing=AlongTrackScan(0.5, 5),
    ).optical_pose(IDENTITY)
    with pytest.raises(ValueError, match="query times"):
        scan.at(4)


def test_jitter_sampling_is_independent_of_query_order_and_quadrature():
    model = GaussianJitter((0.001, 0.002, 0.003), max_step_s=3)
    rng = np.random.default_rng(42)
    history = model.sample(INTERVAL, rng)
    np.testing.assert_array_equal(history.times_s, [0, 2.5, 5, 7.5, 10])
    pose = Platform(
        _equatorial, validity=INTERVAL, frame="ITRF", pointing=Nadir(), jitter=history
    ).optical_pose(IDENTITY)
    times = np.array([10, 4, 0, 4], dtype=np.float64)
    _, rotations = pose.evaluate(times)
    np.testing.assert_array_equal(rotations[1], rotations[3])
    np.testing.assert_allclose(pose.at(4)[1], rotations[1], rtol=0, atol=1e-14)
    replay = np.random.default_rng(42)
    np.testing.assert_array_equal(history.rotvec_rad, model.sample(INTERVAL, replay).rotvec_rad)
    assert rng.normal() == replay.normal()


def test_body_jitter_moves_pupils_and_axes_together_before_mounting():
    times = np.array([0, 10], dtype=np.float64)
    errors = np.array([[0, 0, 0], [0, 0, 0.02]], dtype=np.float64)
    jitter = JitterHistory(EPOCH, times, errors)
    errors[:] = 0
    times[:] = 0
    platform = Platform(
        _equatorial, validity=INTERVAL, frame="ITRF", pointing=Nadir(), jitter=jitter
    )
    mount = OpticalMount(
        np.array([2, 0, 0], dtype=np.float64), np.roll(IDENTITY.optical_to_platform, 1, axis=0)
    )
    origin, rotation = platform.optical_pose(mount).at(5)
    c, s = np.cos(0.01), np.sin(0.01)
    np.testing.assert_allclose(origin, [A + 500000, 2 * c, -2 * s], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rotation, [[0, -1, 0], [-s, 0, c], [-c, 0, -s]], rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="cover"):
        Platform(
            _equatorial,
            validity=TimeInterval(EPOCH, 0, 11),
            frame="ITRF",
            pointing=Nadir(),
            jitter=jitter,
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        JitterHistory(EPOCH, times, errors)
