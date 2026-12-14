"""Independent location and projection references for a calibrated optical pose."""

from dataclasses import replace
from datetime import UTC, datetime
from math import cos, hypot, pi, sin, sqrt
from typing import Any, Literal, cast

import numpy as np
import pytest

from orsia_foundations.detector_mapping import DetectorCoordinates, OpticalDirections
from orsia_foundations.pose import OpticalFrame, PoseTrack
from orsia_foundations.radiometry import pupil_ray
from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.geodetic import from_geocentric, to_geocentric
from orsia_geometry.earth.terrain import (
    ElevationGrid,
    TerrainContactStatus,
    TerrainSurface,
    _height_ranges,
    terrain_contacts,
)
from orsia_geometry.frames import CartesianStates
from orsia_geometry.geolocation.detector import (
    DetectorLocations,
    detector_to_ground,
    ground_to_detector,
)
from orsia_geometry.geolocation.pose import OpticalMount, OpticalPoseModel
from orsia_geometry.geolocation.rays import GroundLocations, rays_to_ground
from orsia_geometry.geolocation.status import GeolocationStatus

A = 6378137.0
E2 = 1 - (1 - 1 / 298.257223563) ** 2
ELLIPSOID: Literal["ellipsoid"] = "ellipsoid"
EPOCH = datetime(2025, 6, 1, tzinfo=UTC)
OPTICAL_TO_ITRF = np.array([[0.0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
EARTH = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
PLATFORM = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


class Detector:
    """Pinhole fixture with explicit focal length, time-dependent offset and support."""

    def pixels_to_directions(self, pixels_rc, times_s) -> OpticalDirections:
        assert pixels_rc.dtype == times_s.dtype == np.float64
        row, col = pixels_rc.T
        support = ((pixels_rc >= -0.5) & (pixels_rc < 100)).all(axis=1)
        rays = np.stack(((col - 30 - times_s) / 50, (row - 20) / 50, np.ones_like(row)), axis=1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return OpticalDirections(directions_i=rays, valid=support)

    def directions_to_pixels(self, directions_i, times_s) -> DetectorCoordinates:
        assert directions_i.dtype == times_s.dtype == np.float64
        x, y, z = directions_i.T
        z_safe = np.where(z > 0, z, 1)
        pixels = np.stack((20 + 50 * y / z_safe, 30 + times_s + 50 * x / z_safe), axis=1)
        support = (z > 0) & ((pixels >= -0.5) & (pixels < 100)).all(axis=1)
        return DetectorCoordinates(pixels_rc=pixels, valid=support)


class WideDetector:
    """Short focal length to include the shallow equatorial rays in the ridge tests."""

    def pixels_to_directions(self, pixels_rc, times_s) -> OpticalDirections:
        row, col = pixels_rc.T
        rays = np.stack(((col - 30) / 5, (row - 20) / 5, np.ones_like(col)), axis=1)
        return OpticalDirections(
            directions_i=rays / np.linalg.norm(rays, axis=1, keepdims=True),
            valid=np.ones(times_s.size, dtype=np.bool_),
        )

    def directions_to_pixels(self, directions_i, times_s) -> DetectorCoordinates:
        x, y, z = directions_i.T
        return DetectorCoordinates(
            pixels_rc=np.stack((20 + 5 * y / z, 30 + 5 * x / z), axis=1),
            valid=np.ones(times_s.size, dtype=np.bool_),
        )


def _ecef(lat, lon, h):
    n = A / sqrt(1 - E2 * sin(lat) ** 2)
    return np.array(
        [
            (n + h) * cos(lat) * cos(lon),
            (n + h) * cos(lat) * sin(lon),
            ((1 - E2) * n + h) * sin(lat),
        ],
        dtype=np.float64,
    )


def _geometry(monkeypatch, origin, dates=None):
    def rotation(times, *, validity, from_frame, to_frame, **_):
        assert validity == TimeInterval(EPOCH, 0, 4)
        assert (from_frame, to_frame) == ("GCRS", "ITRF")
        assert times.dtype == np.float64 and times.ndim == 1
        if dates is not None:
            dates.append(times.copy())
        return np.broadcast_to(EARTH, (len(times), 3, 3))

    monkeypatch.setattr("orsia_geometry.geolocation.pose.frame_rotations", rotation)
    offset = (13.0, 71.0, -41.0)
    # EARTH @ PLATFORM @ offset = (-41, 13, 71).
    reference = EARTH.T @ (origin - np.array([-41.0, 13.0, 71.0], dtype=np.float64))
    return OpticalPoseModel.from_platform(
        TimeInterval(EPOCH, 0, 4),
        lambda t: CartesianStates(
            EPOCH,
            "GCRS",
            t,
            np.broadcast_to(reference, (len(t), 3)),
            np.zeros((len(t), 3), dtype=np.float64),
        ),
        lambda t: np.broadcast_to(PLATFORM, (len(t), 3, 3)),
        OpticalMount(np.array(offset, dtype=np.float64), PLATFORM.T @ EARTH.T @ OPTICAL_TO_ITRF),
        frame="GCRS",
        optical_frame=OpticalFrame(("x", "y", "z")),
    )


def _grid(latitudes, longitudes, heights, ceiling):
    return ElevationGrid(
        np.array(latitudes, dtype=np.float64),
        np.array(longitudes, dtype=np.float64),
        np.array(heights, dtype=np.float32),
        height_ceiling_m=ceiling,
    )


def test_absolute_ground_and_fractional_detector_references(monkeypatch):
    latitude, longitude, elevation, time = 0.123, -0.067, 275.0, 2.25
    grid = _grid([0.11, 0.13], [-0.08, -0.06], [[elevation] * 2] * 2, 500.0)
    # Independent Cartesian location and ray offsets, evaluated before either mapping.
    target = _ecef(latitude, longitude, elevation)
    origin = target + np.array([400000.0, -28255.0, 16137.0], dtype=np.float64)
    expected_pixel = (20 + 50 * 16137 / 400000, 30 + time + 50 * 28255 / 400000)
    options = dict(
        pose_model=_geometry(monkeypatch, origin), detector=Detector(), surface=TerrainSurface(grid)
    )
    location = detector_to_ground(np.array(expected_pixel, dtype=np.float64), time, **options)
    status = location.status
    ground = location.ground_llh
    assert isinstance(location, GroundLocations)
    assert status.shape == () and status.dtype == np.int8 and status.item() == GeolocationStatus.OK
    assert ground.shape == (3,) and ground.dtype == np.float64
    assert np.linalg.norm(_ecef(*ground) - target) < 0.005
    projection = ground_to_detector(latitude, longitude, time, **options)
    status = projection.status
    pixel = projection.pixels_rc
    assert isinstance(projection, DetectorLocations)
    assert status.shape == () and status.dtype == np.int8 and status.item() == GeolocationStatus.OK
    assert pixel.shape == (2,) and pixel.dtype == np.float64
    np.testing.assert_allclose(pixel, expected_pixel, atol=1e-10, rtol=0)


def test_pose_track_agrees_with_direct_and_composed_batches(monkeypatch):
    origin = np.array([A + 1000, 0, 0], dtype=np.float64)
    composed = _geometry(monkeypatch, origin)

    def pose_at(times_s):
        return np.broadcast_to(origin, (len(times_s), 3)), np.broadcast_to(
            OPTICAL_TO_ITRF, (len(times_s), 3, 3)
        )

    direct = OpticalPoseModel(composed.validity, pose_at, optical_frame=composed.optical_frame)
    direction_i = np.array([0, 0, 1], dtype=np.float64)
    times = np.array([4.0, 1.25, 0.0, 1.25], dtype=np.float64)
    for model in (direct, composed):
        track: PoseTrack = model
        origins, rotations = model.evaluate(times)
        for i, t in enumerate(times):
            p, r = track.at(float(t))
            np.testing.assert_array_equal(p, origins[i])
            np.testing.assert_array_equal(r, rotations[i])
            ray = pupil_ray(
                track, direction_i, float(t), optical_frame=track.optical_frame, epoch=EPOCH
            )
            assert ray.earth_frame == "ITRF"
            np.testing.assert_array_equal(ray.origin_m, origin)
            np.testing.assert_array_equal(ray.unit_direction, [-1.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="validity interval"):
            track.at(4.01)


def test_projection_flattens_noncontiguous_pixels_and_checks_mask(monkeypatch):
    origin = np.array([A + 1000, 0, 0], dtype=np.float64)
    pose = _geometry(monkeypatch, origin)
    pixels = np.array(
        [[[20, 30], [20, 31], [20, 32]], [[19, 30], [19, 31], [19, 32]]], dtype=np.float32
    ).transpose(1, 0, 2)
    times = np.arange(3, dtype=np.float32)[:, None]
    calls = []

    class Capture(Detector):
        def pixels_to_directions(self, pixels_rc, times_s):
            calls.append((pixels_rc.copy(), times_s.copy()))
            return super().pixels_to_directions(pixels_rc, times_s)

    located = detector_to_ground(
        pixels, times, pose_model=pose, detector=Capture(), surface=ELLIPSOID
    )
    assert located.ground_llh.shape == (3, 2, 3)
    assert len(calls) == 1
    projected_pixels, projected_times = calls[0]
    assert projected_pixels.dtype == projected_times.dtype == np.float64
    np.testing.assert_array_equal(projected_pixels, pixels.reshape(6, 2))
    np.testing.assert_array_equal(projected_times, [0, 0, 1, 1, 2, 2])

    class ShortMask(Detector):
        def pixels_to_directions(self, pixels_rc, times_s):
            result = super().pixels_to_directions(pixels_rc, times_s)
            return replace(result, valid=result.valid[:-1])

    with pytest.raises(ValueError, match="mask"):
        detector_to_ground(pixels, times, pose_model=pose, detector=ShortMask(), surface=ELLIPSOID)


def test_first_contact_on_narrow_equatorial_ridge(monkeypatch):
    slope_start, peak, slope_end = -0.000160, -0.000159, -0.000158
    target_lon = 0.00015
    grid = _grid(
        [-0.001, 0.001], [-0.002, slope_start, peak, slope_end, 0.001], [[0, 0, 450, 0, 0]] * 2, 550
    )
    origin = np.array([A + 1000, -8000.0, 0.0], dtype=np.float64)
    target = np.array([A * cos(target_lon), A * sin(target_lon), 0.0], dtype=np.float64)
    delta = target - origin

    options = dict(
        pose_model=_geometry(monkeypatch, origin),
        detector=WideDetector(),
        surface=TerrainSurface(grid),
    )
    # Equatorial height is hypot(x,y)-A. Solve the rising-face intercept using
    # the meridian-plane equation for x/y at a specified longitude.
    lo, hi = slope_start, peak
    for _ in range(40):
        lon = (lo + hi) / 2
        fraction = (origin[0] * sin(lon) - origin[1] * cos(lon)) / (
            delta[1] * cos(lon) - delta[0] * sin(lon)
        )
        point = origin + fraction * delta
        if hypot(point[0], point[1]) - A > 450 * (lon - slope_start) / (peak - slope_start):
            lo = lon
        else:
            hi = lon
    expected = origin + fraction * delta
    pixel = (20.0, 30 + 5 * delta[1] / -delta[0])
    location = detector_to_ground(np.array(pixel, dtype=np.float64), 0, **options)
    status = location.status
    hit = location.ground_llh
    assert status == GeolocationStatus.OK
    assert slope_start < hit[1] < peak
    assert np.linalg.norm(_ecef(*hit) - expected) < 0.005
    projection = ground_to_detector(0, target_lon, 0, **options)
    status = projection.status
    projected = projection.pixels_rc
    assert status == GeolocationStatus.OCCLUDED and np.isnan(projected).all()


def test_unknown_terrain_across_line_of_sight_is_not_clear(monkeypatch):
    origin = np.array([A + 1000, -800.0, 0.0], dtype=np.float64)
    grid = _grid([-0.001, 0.001], [-0.001, -0.00011, -0.00004, 0.001], [[0, np.nan, 0, 0]] * 2, 500)
    options = dict(
        pose_model=_geometry(monkeypatch, origin), detector=Detector(), surface=TerrainSurface(grid)
    )
    assert grid.heights_at(0, 0) == 0
    # This detector leaves finite values in invalid rows in both directions. The mask
    # still determines out_of_field and Geometry leaves those output coordinates as NaN.
    projection = ground_to_detector(0, np.array([0, 0.005, 0.0009], dtype=np.float64), 1, **options)
    status = projection.status
    projected = projection.pixels_rc
    np.testing.assert_array_equal(
        status,
        [
            GeolocationStatus.INDETERMINATE,
            GeolocationStatus.INDETERMINATE,
            GeolocationStatus.OUT_OF_FIELD,
        ],
    )
    assert np.isnan(projected).all()
    location = detector_to_ground(np.array([[20.0, 71], [200, 0]], dtype=np.float64), 1, **options)
    status = location.status
    ground = location.ground_llh
    np.testing.assert_array_equal(
        status, [GeolocationStatus.INDETERMINATE, GeolocationStatus.OUT_OF_FIELD]
    )
    assert np.isnan(ground).all()


def test_rays_away_from_ellipsoid_and_dem_miss(monkeypatch):
    origin = np.array([A + 800, 0.0, 0.0], dtype=np.float64)
    pose = _geometry(monkeypatch, origin)

    class Away(Detector):
        def pixels_to_directions(self, pixels_rc, times_s):
            result = super().pixels_to_directions(pixels_rc, times_s)
            return replace(result, directions_i=-result.directions_i)

    grid = _grid([-0.001, 0.001], [-0.001, 0.001], [[0, 0]] * 2, 50)
    for surface in (ELLIPSOID, TerrainSurface(grid)):
        location = detector_to_ground(
            np.array([20.0, 30], dtype=np.float64),
            0,
            pose_model=pose,
            detector=Away(),
            surface=surface,
        )
        status = location.status
        ground = location.ground_llh
        assert status == GeolocationStatus.MISS and np.isnan(ground).all()


@pytest.mark.parametrize("terrain", [False, True])
def test_batched_optical_rays_match_supported_detector_rays(monkeypatch, terrain):
    dates = []
    origin = np.array([A + 1000, 0.0, 0.0], dtype=np.float64)
    pose = _geometry(monkeypatch, origin, dates)
    grid = _grid([-0.001, 0.001], [-0.001, 0.001], [[100, 100]] * 2, 200)
    surface = TerrainSurface(grid) if terrain else ELLIPSOID
    pixels = np.array([[20, 33], [21, 33], [20, 31], [20, 31.5]], dtype=np.float64)
    times = np.array([[3.0], [1.0]], dtype=np.float64)
    detector = Detector()
    directions = detector.pixels_to_directions(pixels, np.repeat(times[:, 0], 2)).directions_i
    location = rays_to_ground(directions.reshape(2, 2, 3), times, pose_model=pose, surface=surface)
    status = location.status
    ground = location.ground_llh
    assert isinstance(location, GroundLocations)
    np.testing.assert_array_equal(
        status, np.full((2, 2), GeolocationStatus.OK, dtype=np.int8), strict=True
    )
    assert ground.shape == (2, 2, 3) and ground.dtype == np.float64
    assert len(dates) == 1
    np.testing.assert_array_equal(dates[0], [1, 3])
    location = detector_to_ground(
        pixels.reshape(2, 2, 2), times, pose_model=pose, detector=detector, surface=surface
    )
    detector_status = location.status
    detector_ground = location.ground_llh
    np.testing.assert_array_equal(detector_status, status)
    np.testing.assert_allclose(detector_ground, ground, atol=0, rtol=0)


def test_optical_rays_miss_or_stay_indeterminate_without_terrain_fallback(monkeypatch):
    pose = _geometry(monkeypatch, np.array([A + 1000, 0.0, 0.0], dtype=np.float64))
    grid = _grid([-0.001, 0.001], [-0.001, 0.001], [[100, np.nan], [100, 100]], 200)
    directions = np.array([[0, 0, 1], [0, 0, -1]], dtype=np.float64)
    location = rays_to_ground(directions, 1, pose_model=pose, surface=TerrainSurface(grid))
    status = location.status
    ground = location.ground_llh
    np.testing.assert_array_equal(status, [GeolocationStatus.INDETERMINATE, GeolocationStatus.MISS])
    assert np.isnan(ground).all()
    location = rays_to_ground(directions[0], 1, pose_model=pose, surface=ELLIPSOID)
    status = location.status
    ground = location.ground_llh
    assert status.shape == () and status == GeolocationStatus.OK
    np.testing.assert_allclose(ground, [0, 0, 0], atol=1e-14, rtol=0)


def test_optical_ray_input_contract(monkeypatch):
    pose = _geometry(monkeypatch, np.array([A + 1000, 0.0, 0.0], dtype=np.float64))
    ray = np.array([0, 0, 1], dtype=np.float64)
    for direction, times, match in (
        (ray[:2], 0, "shape"),
        (ray.astype(np.float32), 0, "float64"),
        (ray * 2, 0, "unit"),
        (ray * np.nan, 0, "unit"),
        (ray, 5, "validity interval"),
        (ray, np.zeros(2, dtype=np.float64), "broadcast"),
    ):
        with pytest.raises(ValueError, match=match):
            rays_to_ground(cast(Any, direction), times, pose_model=pose, surface=ELLIPSOID)
    location = rays_to_ground(
        np.empty((0, 3), dtype=np.float64), 1, pose_model=pose, surface=ELLIPSOID
    )
    status = location.status
    ground = location.ground_llh
    assert status.shape == (0,) and status.dtype == np.int8
    assert ground.shape == (0, 3)


def test_antimeridian_grid_interpolation_and_snapshot():
    heights = np.array([[0, 400], [100, 200]], dtype=np.float32)
    grid = _grid([-0.01, 0.03], [pi - 0.02, pi + 0.02], heights, 500)
    heights[:] = np.nan
    # 1/4 of the latitude span and 3/4 of the longitude span.
    height = grid.heights_at(0, -pi + 0.01)
    assert height.shape == () and height.dtype == np.float64
    assert height.item() == pytest.approx(268.75)
    assert grid.heights_m.dtype == np.float64 and not grid.heights_m.flags.writeable
    assert np.isnan(grid.heights_at(-0.1, pi))
    with pytest.raises(ValueError, match="coordinates"):
        grid.heights_at(0, np.nan)


@pytest.mark.parametrize(
    "lat,lon,height,ceiling,message",
    [
        ([0.1, 0], [0, 0.1], [[0, 0]] * 2, 500, "increasing"),
        ([0, pi / 2], [0, 0.1], [[0, 0]] * 2, 500, "poles"),
        ([0, 0.1], [0, 2 * pi], [[0, 0]] * 2, 500, "longitudes"),
        ([0, 0.1], [0, 0.1], [[0, 0]], 500, "shape"),
        ([0, 0.1], [0, 0.1], [[np.nan, np.inf]] * 2, 500, "known heights"),
        ([0, 0.1], [0, 0.1], [[0, 1000]] * 2, 500, "ceiling"),
    ],
)
def test_invalid_terrain(lat, lon, height, ceiling, message):
    with pytest.raises(ValueError, match=message):
        _grid(lat, lon, height, ceiling)


def test_invalid_pose_time_and_detector_output(monkeypatch):
    geometry = _geometry(monkeypatch, np.array([A + 850, 0.0, 0.0], dtype=np.float64))
    detector = Detector()
    pixel = np.array([20.0, 30], dtype=np.float64)
    with pytest.raises(ValueError, match="validity interval"):
        detector_to_ground(pixel, 10, pose_model=geometry, detector=detector, surface=ELLIPSOID)
    with pytest.raises(ValueError, match="offset"):
        OpticalMount(np.array([0, 0, np.inf], dtype=np.float64), OPTICAL_TO_ITRF)
    with pytest.raises(ValueError, match="pixels must be finite"):
        detector_to_ground(
            np.array([20, np.nan], dtype=np.float64),
            0,
            pose_model=geometry,
            detector=detector,
            surface=ELLIPSOID,
        )
    with pytest.raises(ValueError, match="surface"):
        detector_to_ground(
            pixel, 0, pose_model=geometry, detector=detector, surface=cast(Any, "unknown")
        )
    broken = replace(
        geometry,
        pose_at=cast(Any, lambda t: (np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64))),
    )
    with pytest.raises(ValueError, match="origins"):
        detector_to_ground(pixel, 0, pose_model=broken, detector=detector, surface=ELLIPSOID)
    broken = replace(
        geometry, pose_at=lambda t: (geometry.pose_at(t)[0], np.zeros((1, 3, 3), dtype=np.float64))
    )
    with pytest.raises(ValueError, match="proper rotation"):
        detector_to_ground(pixel, 0, pose_model=broken, detector=detector, surface=ELLIPSOID)
    broken = replace(
        geometry,
        pose_at=cast(Any, lambda t: (geometry.pose_at(t)[0], np.zeros((3, 3), dtype=np.float64))),
    )
    with pytest.raises(ValueError, match="shape"):
        detector_to_ground(pixel, 0, pose_model=broken, detector=detector, surface=ELLIPSOID)

    class NonUnit(Detector):
        def pixels_to_directions(self, pixels_rc, times_s):
            result = super().pixels_to_directions(pixels_rc, times_s)
            return replace(result, directions_i=2 * result.directions_i)

    with pytest.raises(ValueError, match="optical unit"):
        detector_to_ground(pixel, 0, pose_model=geometry, detector=NonUnit(), surface=ELLIPSOID)


def test_geodetic_conversions_on_broadcast_arrays_against_independent_reference():
    lat = np.array([[-0.63], [0.0], [0.71]], dtype=np.float32)
    lon = np.array([-3.1, 0.41], dtype=np.float64)
    height = np.array([-40.0, 725000.0], dtype=np.float64)
    expected = np.array(
        [[_ecef(a, b, c) for b, c in zip(lon, height, strict=True)] for a in lat[:, 0]]
    )
    xyz = to_geocentric(lat, lon, height)
    assert xyz.shape == (3, 2, 3) and xyz.dtype == np.float64
    np.testing.assert_allclose(xyz, expected, atol=3e-9, rtol=0)
    coordinates = from_geocentric(expected[:, ::-1])
    lat_ref, lon_ref, h_ref = np.broadcast_arrays(lat, lon[::-1], height[::-1])
    np.testing.assert_allclose(
        coordinates[..., :2], np.stack((lat_ref, lon_ref), axis=-1), atol=5e-16, rtol=0
    )
    np.testing.assert_allclose(coordinates[..., 2], h_ref, atol=3e-9, rtol=0)
    assert from_geocentric(np.empty((0, 3), dtype=np.float64)).shape == (0, 3)
    with pytest.raises(ValueError, match="shape"):
        from_geocentric(np.zeros((3, 2), dtype=np.float64))


@pytest.mark.parametrize("terrain", [False, True])
def test_forward_shape_dates_and_statuses(monkeypatch, terrain):
    dates = []
    origin = np.array([A + 1000, 0.0, 0.0], dtype=np.float64)
    pose = _geometry(monkeypatch, origin, dates)
    grid = _grid([-0.001, 0.001], [-0.001, 0.001], [[100, 100]] * 2, 300)
    height = 100 if terrain else 0
    options = dict(
        pose_model=pose, detector=Detector(), surface=TerrainSurface(grid) if terrain else ELLIPSOID
    )
    time = np.array([[3], [1]], dtype=np.float32)
    samples = np.array([[[20, 33], [200, 30]], [[20, 31], [20.5, 32.5]]], dtype=np.float32)
    location = detector_to_ground(samples, time, **options)
    status = location.status
    ground = location.ground_llh
    np.testing.assert_array_equal(
        status,
        [
            [GeolocationStatus.OK, GeolocationStatus.OUT_OF_FIELD],
            [GeolocationStatus.OK, GeolocationStatus.OK],
        ],
    )
    assert ground.shape == (2, 2, 3) and ground.dtype == np.float64
    assert np.isnan(ground[0, 1]).all()
    np.testing.assert_allclose(ground[:, 0], [[0, 0, height]] * 2, atol=0.005, rtol=0)
    assert len(dates) == 1
    np.testing.assert_array_equal(dates[0], [1, 3])
    # The last sample has a 1.5 column offset and a 0.5 row offset at focal length 50.
    x, y, z = _ecef(*ground[1, 1]) - origin
    np.testing.assert_allclose(
        [y, z], -x * np.array([0.03, -0.01], dtype=np.float64), atol=1e-8, rtol=0
    )


def test_inverse_visibility_and_missing_terrain(monkeypatch):
    pose = _geometry(monkeypatch, np.array([A + 1000, -8000.0, 0.0], dtype=np.float64))
    grid = _grid(
        [-0.001, 0.001],
        [-0.002, -0.000160, -0.000159, -0.000158, 0.001],
        [[0, 0, 450, 0, 0]] * 2,
        550,
    )

    options = dict(pose_model=pose, detector=WideDetector(), surface=TerrainSurface(grid))
    projection = ground_to_detector(
        np.float64(0), np.array([-0.0006, 0.00015, 0.002], dtype=np.float64), 0, **options
    )
    status = projection.status
    pixels = projection.pixels_rc
    np.testing.assert_array_equal(
        status, [GeolocationStatus.OK, GeolocationStatus.OCCLUDED, GeolocationStatus.INDETERMINATE]
    )
    assert pixels.dtype == np.float64 and np.isnan(pixels[1:]).all()
    target = _ecef(0, -0.0006, 0)
    np.testing.assert_allclose(
        pixels[0], [20, 30 + 5 * (target[1] + 8000) / (A + 1000 - target[0])], atol=1e-11, rtol=0
    )


def test_inverse_ellipsoid_broadcast_and_statuses(monkeypatch):
    pose = _geometry(monkeypatch, np.array([A + 1000, 0.0, 0.0], dtype=np.float64))
    options = dict(pose_model=pose, detector=Detector(), surface=ELLIPSOID)
    projection = ground_to_detector(
        np.float64(0),
        np.array([0, pi, 0.1], dtype=np.float64),
        np.array([[1.0], [0.0]], dtype=np.float64),
        **options,
    )
    status = projection.status
    pixels = projection.pixels_rc
    np.testing.assert_array_equal(
        status,
        [[GeolocationStatus.OK, GeolocationStatus.OCCLUDED, GeolocationStatus.OUT_OF_FIELD]] * 2,
    )
    np.testing.assert_allclose(pixels[:, 0], [[20, 31], [20, 30]], atol=1e-12, rtol=0)
    assert np.isnan(pixels[:, 1:]).all()
    projection = ground_to_detector(np.empty((0, 2), dtype=np.float64), np.float64(0), 1, **options)
    status = projection.status
    pixels = projection.pixels_rc
    assert status.shape == (0, 2) and pixels.shape == (0, 2, 2)


def test_forward_restores_repeated_and_unsorted_moving_poses(monkeypatch):
    origin = np.array([A + 1000, 0.0, 0.0], dtype=np.float64)
    dates = []
    pose = _geometry(monkeypatch, origin, dates)
    trajectory = pose.pose_at

    def moving(times):
        position, rotation = trajectory(times)
        return position + times[:, None] * [0, 30, 0], rotation

    pose = replace(pose, pose_at=moving)
    times = np.array([3.0, 1.0, 3.0, 0.0], dtype=np.float64)
    samples = np.stack((np.full_like(times, 20), 30 + times), axis=1)
    location = detector_to_ground(
        samples, times, pose_model=pose, detector=Detector(), surface="ellipsoid"
    )
    status = location.status
    ground = location.ground_llh
    np.testing.assert_array_equal(status, [GeolocationStatus.OK] * times.size)
    np.testing.assert_allclose(ground[:, 1], np.arcsin(30 * times / A), atol=2e-18, rtol=0)
    assert len(dates) == 1
    np.testing.assert_array_equal(dates[0], [0, 1, 3])


def test_elevation_chooses_right_cell_at_wrapped_grid_line():
    grid = _grid(
        [-0.01, 0.01],
        [pi - 0.02, pi, pi + 0.02],
        [[np.nan, 100, 300], [np.nan, 200, 400]],
        500,
    )
    height = grid.heights_at(
        np.array([0.0], dtype=np.float64), np.array([pi - 0.01, pi, -pi + 0.01], dtype=np.float64)
    )
    assert height.dtype == np.float64
    np.testing.assert_allclose(height, [np.nan, 150, 250], atol=1e-9, rtol=0)


def test_same_cell_bounds_use_footprint_corners():
    axis = [0.0, 0.125]
    grid = _grid(axis, axis, [[0, 400], [300, 100]], 500)
    # At y in [1/4, 7/8] and x in [1/8, 3/4], the extrema of
    # h = 300*y + 400*x - 600*x*y are at the southwest and southeast corners.
    latitudes = np.float64(0.03125), np.float64(0.109375)
    longitudes = np.float64(0.015625), np.float64(0.09375)
    low, high = _height_ranges(
        TerrainSurface(grid), np.array([latitudes]), np.array([longitudes]), np.array([True])
    )
    assert (low[0], high[0]) == (106.25, 262.5)


@pytest.mark.parametrize(
    "longitudes, missing_column, expected",
    [
        ((0.0, 0.125), 2, None),  # The upper endpoint belongs to the nodata cell.
        ((0.125, 0.25), 0, (100, 200)),  # The internal and final endpoints are both covered.
        ((0.25, 0.25), 0, (200, 200)),
        ((0.125, np.nextafter(0.25, np.inf)), 0, None),
        ((np.nextafter(0.0, -np.inf), 0.0625), 2, None),
        ((0.1875, 0.25), 2, None),  # Nodata even within a single cell.
    ],
)
def test_terrain_bounds_respect_grid_edge_and_nodata(longitudes, missing_column, expected):
    heights = np.array([[0.0, 100, 200]] * 2, dtype=np.float64)
    heights[:, missing_column] = np.nan
    grid = _grid([-0.125, 0.125], [0.0, 0.125, 0.25], heights, 500)
    low, high = _height_ranges(
        TerrainSurface(grid),
        np.zeros((1, 2), dtype=np.float64),
        np.array([longitudes], dtype=np.float64),
        np.array([True]),
    )
    if expected is None:
        assert np.isnan(low[0]) and np.isnan(high[0])
    else:
        assert (low[0], high[0]) == expected


def test_first_contact_in_cell_across_the_antimeridian():
    grid = _grid(
        [-0.0078125, 0.0234375], [pi - 0.015625, pi + 0.015625], [[0, 400], [300, 100]], 500
    )
    longitude = -pi + 0.0078125
    direction = np.array([-cos(longitude), -sin(longitude), 0.0], dtype=np.float64)
    status, brackets = terrain_contacts(
        TerrainSurface(grid), _ecef(0.0, longitude, 1000.0)[None, :], direction[None, :]
    )
    # The equatorial radial ray stays at y=1/4, x=3/4, where terrain is 262.5 m.
    assert status[0] == TerrainContactStatus.OK
    contact = brackets[0]
    assert contact[0] <= 737.5 <= contact[1]
    assert contact[1] - contact[0] <= 0.01


@pytest.mark.parametrize(
    "interpolation, expected", [("bilinear", 275.0), ("quadratic", 203.125), ("cubic", 195.3125)]
)
def test_forward_and_inverse_use_selected_terrain(monkeypatch, interpolation, expected):
    longitude = 0.0125
    direction = np.array([-cos(longitude), -sin(longitude), 0.0], dtype=np.float64)
    origin_height = 4000.0
    origin = _ecef(0.0, longitude, origin_height)
    grid = _grid(
        [-0.03, -0.01, 0.01, 0.03], [0.0, 0.01, 0.02, 0.03], [[0, 100, 800, 2700]] * 4, 2800
    )
    # For t = longitude / 0.01, heights in units of 100 m are 7*t - 6 on [1, 2],
    # 2.5*t**2 - 1.5*t to the left of the quadratic knot at 1.5, and t**3.
    surface = TerrainSurface(grid, interpolation=interpolation)
    result, brackets = terrain_contacts(surface, origin[None, :], direction[None, :])
    assert result[0] == TerrainContactStatus.OK
    contact = brackets[0]
    assert contact[0] <= origin_height - expected <= contact[1]
    assert contact[1] - contact[0] <= 0.01
    options = dict(
        pose_model=_geometry(monkeypatch, origin), detector=WideDetector(), surface=surface
    )
    pixel = [20.0, 30.0 - 5 * sin(longitude) / cos(longitude)]
    location = detector_to_ground(np.array(pixel, dtype=np.float64), 0, **options)
    status = location.status
    ground = location.ground_llh
    assert status == GeolocationStatus.OK
    assert ground[2] == pytest.approx(expected, abs=0.005)
    projection = ground_to_detector(0.0, longitude, 0, **options)
    status = projection.status
    projected = projection.pixels_rc
    assert status == GeolocationStatus.OK
    np.testing.assert_allclose(projected, pixel, atol=1e-10, rtol=0)


@pytest.mark.parametrize("interpolation", ["quadratic", "cubic"])
def test_spline_contact_and_occlusion_include_overshoot(monkeypatch, interpolation):
    grid = _grid(
        [-0.03, -0.01, 0.01, 0.03], [-0.0015, -0.0005, 0.0005, 0.0015], [[0, 100, 100, 0]] * 4, 100
    )
    surface = TerrainSurface(grid, interpolation=interpolation)
    origins = _ecef(0.0, 0.0, 200.0)[None, :]
    directions = np.array([[-1, 0, 0]], dtype=np.float64)
    status, brackets = terrain_contacts(surface, origins, directions)
    # The parabola reaches 112.5 m, above both the samples and the original ceiling.
    assert status[0] == TerrainContactStatus.OK and brackets[0, 0] <= 87.5 <= brackets[0, 1]
    assert brackets[0, 1] - brackets[0, 0] <= 0.01

    pose = _geometry(monkeypatch, _ecef(0.0, -0.0014, 151.0))
    options = dict(pose_model=pose, detector=WideDetector())
    projection = ground_to_detector(0.0, 0.0005, 0, surface=TerrainSurface(grid), **options)
    status = projection.status
    assert status == GeolocationStatus.OK
    projection = ground_to_detector(0.0, 0.0005, 0, surface=surface, **options)
    status = projection.status
    pixels = projection.pixels_rc
    assert status == GeolocationStatus.OCCLUDED and np.isnan(pixels).all()


def test_terrain_defaults_to_bilinear_and_rejects_unknown_interpolation():
    grid = _grid([0, 0.01], [0, 0.01], [[0, 0], [0, np.nan]], 100)
    surface = TerrainSurface(grid)
    assert surface.interpolation == "bilinear"
    assert surface.grid is grid and surface.height_ceiling_m == grid.height_ceiling_m
    with pytest.raises(ValueError, match="interpolation must be"):
        TerrainSurface(grid, interpolation=cast(Any, "nearest"))


@pytest.mark.parametrize("interpolation, minimum", [("quadratic", "three"), ("cubic", "four")])
def test_spline_rejects_incomplete_or_unbounded_grid(interpolation, minimum):
    axis = [0.0, 0.01, 0.02, 0.03]
    with pytest.raises(ValueError, match=f"at least {minimum} nodes"):
        TerrainSurface(
            _grid(axis[:2], axis[:2], [[0, 0], [0, 0]], 100), interpolation=interpolation
        )
    with pytest.raises(ValueError, match="without nodata"):
        TerrainSurface(_grid(axis, axis, [[0, 0, np.nan, 0]] * 4, 100), interpolation=interpolation)
    with pytest.raises(ValueError, match="coefficients"):
        TerrainSurface(
            _grid(axis, axis, [[0, 90_000, 90_000, 0]] * 4, 90_000), interpolation=interpolation
        )


@pytest.mark.parametrize("interpolation", ["quadratic", "cubic"])
def test_spline_bounds_across_nonuniform_knot_rectangles(interpolation):
    def reference(y, x):
        u, v = 100 * y, 100 * x
        return 100 + 2 * u**2 + u * v - 5 * v**2

    lat = np.array([-0.05, -0.04, -0.01, 0.002, 0.03, 0.04], dtype=np.float64)
    lon = np.array([-0.06, -0.053, -0.031, 0.0, 0.019, 0.025, 0.034], dtype=np.float64)
    surface = TerrainSurface(
        ElevationGrid(lat, lon, reference(lat[:, None], lon), height_ceiling_m=200),
        interpolation=interpolation,
    )
    y = np.array([[-0.03, 0.02], [0.01999, 0.02]], dtype=np.float64)
    x = np.array([[-0.04, 0.03], [0.02999, 0.03]], dtype=np.float64)
    low, high = _height_ranges(surface, y, x, np.array([True, True]))
    for i in range(len(y)):
        yy = np.linspace(y[i, 0], y[i, 1], 83, dtype=np.float64)
        xx = np.linspace(x[i, 0], x[i, 1], 79, dtype=np.float64)
        heights = reference(yy[:, None], xx)
        assert low[i] <= heights.min() <= heights.max() <= high[i]
    assert high[1] - low[1] < 0.2


def test_contact_batch_keeps_interleaved_ray_paths_and_order():
    grid = _grid([-0.01, 0.01], [-0.01, 0.0, 0.01], [[np.nan, 200, 200]] * 2, 500)
    lon = np.array([0.002, 0.003, -0.002, 0.004, 0.005, 0.006], dtype=np.float64)
    height = [1000, 1000, 1000, 300, 5000, 1000]
    origins = np.stack([_ecef(0.0, a, h) for a, h in zip(lon, height, strict=True)])
    directions = np.column_stack((-np.cos(lon), -np.sin(lon), np.zeros_like(lon)))
    directions[[1, 5]] *= -1
    status, brackets = terrain_contacts(TerrainSurface(grid), origins, directions)
    np.testing.assert_array_equal(
        status,
        [
            TerrainContactStatus.OK,
            TerrainContactStatus.MISS,
            TerrainContactStatus.INDETERMINATE,
            TerrainContactStatus.INDETERMINATE,
            TerrainContactStatus.OK,
            TerrainContactStatus.MISS,
        ],
    )
    assert np.isnan(brackets[[1, 2, 3, 5]]).all()
    for i, expected in ((0, 800), (4, 4800)):
        assert brackets[i, 0] <= expected <= brackets[i, 1]
        assert brackets[i, 1] - brackets[i, 0] <= 0.01


def test_exact_node_lookup_does_not_extend_geolocation_support(monkeypatch):
    axis = [-0.02, 0.0, 0.02, 0.04]
    heights = np.zeros((4, 4), dtype=np.float64)
    complete_grid = _grid(axis, axis, heights, 500)
    heights[2, 2] = np.nan
    grid = _grid(axis, axis, heights, 500)
    assert grid.heights_at(0.0, 0.0).item() == 0.0
    # With a supported target height the detector would report out_of_field, but the
    # bilinear geolocation surface cannot establish the height in the unsupported cell.
    options = dict(
        pose_model=_geometry(monkeypatch, _ecef(0.0, -0.01, 1000.0)), detector=Detector()
    )
    projection = ground_to_detector(0.0, 0.0, 0, surface=TerrainSurface(complete_grid), **options)
    status = projection.status
    assert status == GeolocationStatus.OUT_OF_FIELD
    projection = ground_to_detector(0.0, 0.0, 0, surface=TerrainSurface(grid), **options)
    status = projection.status
    projected = projection.pixels_rc
    assert status == GeolocationStatus.INDETERMINATE and np.isnan(projected).all()


def test_unsupported_and_malformed_detector_mapping(monkeypatch):
    pose = _geometry(monkeypatch, np.array([A + 1000, 0.0, 0.0], dtype=np.float64))
    options = dict(pose_model=pose, surface=ELLIPSOID)
    location = detector_to_ground(
        np.array([[200.0, 0]], dtype=np.float64), 0, detector=Detector(), **options
    )
    status = location.status
    ground = location.ground_llh
    assert status[0] == GeolocationStatus.OUT_OF_FIELD and np.isnan(ground).all()
    location = detector_to_ground(
        np.empty((0, 2), dtype=np.float64), 0, detector=Detector(), **options
    )
    status = location.status
    ground = location.ground_llh
    assert status.shape == (0,) and status.dtype == np.int8
    assert ground.shape == (0, 3)

    class InvalidDetector(Detector):
        def pixels_to_directions(self, pixels_rc, times_s):
            return OpticalDirections(
                directions_i=np.array([[0.0, 0, 1]], dtype=np.float64),
                valid=cast(Any, np.array([1])),
            )

    with pytest.raises(ValueError, match="Boolean mask"):
        detector_to_ground(
            np.array([20.0, 30.0], dtype=np.float64), 0, detector=InvalidDetector(), **options
        )
