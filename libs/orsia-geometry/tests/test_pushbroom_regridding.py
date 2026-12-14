"""Independent references for inverse pushbroom geolocation."""

from dataclasses import replace
from datetime import UTC, datetime
from math import cos, sin, sqrt

import numpy as np
import pytest

from orsia_foundations.detector_mapping import DetectorCoordinates, OpticalDirections
from orsia_foundations.pose import OpticalFrame
from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.terrain import ElevationGrid, TerrainSurface
from orsia_geometry.geolocation.detector import ground_to_detector
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_geometry.geolocation.pushbroom import (
    ScanPlaneCrossings,
    solve_scan_plane_crossing,
    solve_scan_plane_crossing_at_column,
)
from orsia_geometry.geolocation.status import GeolocationStatus
from orsia_geometry.remap.grids.affine import RasterGrid

EPOCH = datetime(2025, 6, 1, tzinfo=UTC)
_OPTICAL = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
_A = 6378137.0
_E2 = 1 - (1 - 1 / 298.257223563) ** 2
_H = 1000.0
_V = 200.0


class _Pinhole:
    def pixels_to_directions(self, pixels_rc, times_s) -> OpticalDirections:
        row, col = pixels_rc.T
        direction = np.stack(((col - 2) / 20, row / 20, np.ones_like(row)), axis=1)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return OpticalDirections(direction, np.ones_like(times_s, dtype=np.bool_))

    def directions_to_pixels(self, directions_i, times_s) -> DetectorCoordinates:
        x, y, z = directions_i.T
        depth = np.where(z != 0, z, 1)
        coordinates = np.stack((20 * y / depth, 2 + 20 * x / depth), axis=1)
        return DetectorCoordinates(coordinates, (z > 0) & (np.abs(coordinates[:, 1] - 2) < 10))


@pytest.fixture
def pose() -> OpticalPoseModel:
    def pose_at(times):
        pos = np.column_stack((np.full_like(times, _A + _H), np.zeros_like(times), _V * times))
        return pos, _orientation(times)

    return OpticalPoseModel(
        TimeInterval(EPOCH, 0, 3), pose_at, optical_frame=OpticalFrame(("x", "y", "z"))
    )


def _orientation(times):
    return np.broadcast_to(_OPTICAL, (times.size, 3, 3))


@pytest.fixture
def scan(pose):
    return dict(
        pose_model=pose,
        detector=_Pinhole(),
        surface="ellipsoid",
        scan_interval=TimeInterval(EPOCH, 0, 3),
        detector_row=0,
        scan_plane_normal_i=(0.0, 1.0, 0.0),
    )


def _reference(lat, lon, height=0.0):
    # The scan plane intersects the ground target when the spacecraft and target share Z.
    prime = _A / sqrt(1 - _E2 * sin(lat) ** 2)
    z = ((1 - _E2) * prime + height) * sin(lat)
    xy = (prime + height) * cos(lat)
    t = z / _V
    col = 2 + 20 * xy * sin(lon) / (_A + _H - xy * cos(lon))
    return t, (0.0, col)


def test_inverse_returns_physical_time_and_detector_coordinates(scan):
    # Independently solve the latitude that puts the target at Z = 3 * V.
    z = 3 * _V
    lat = z / (_A * (1 - _E2))
    for _ in range(3):
        lat = np.arcsin(z * np.sqrt(1 - _E2 * np.sin(lat) ** 2) / (_A * (1 - _E2)))
    angles = np.array([0, 1e-5, 6e-5, lat, -1e-5, 1e-4], dtype=np.float64)
    lon = 3e-6
    crossings = solve_scan_plane_crossing(angles[:, None], lon, **scan)
    assert isinstance(crossings, ScanPlaneCrossings)
    status, times, coords = crossings.status, crossings.times_s, crossings.pixels_rc
    np.testing.assert_array_equal(
        status[:, 0], [GeolocationStatus.OK] * 4 + [GeolocationStatus.OUT_OF_FIELD] * 2
    )
    assert status.shape == times.shape == (6, 1) and coords.shape == (6, 1, 2)
    assert status.dtype == np.int8
    assert times.dtype == coords.dtype == np.float64
    time_ref, coords_ref = zip(*[_reference(a, lon) for a in angles[:4]], strict=True)
    np.testing.assert_allclose(times[:4, 0], time_ref, atol=1e-10, rtol=0)
    np.testing.assert_allclose(coords[:4, 0], coords_ref, atol=3e-10, rtol=0)
    np.testing.assert_array_equal(times[[0, 3], 0], [0, 3])
    assert np.isnan(times[4:]).all() and np.isnan(coords[4:]).all()
    projected = ground_to_detector(
        angles[:4],
        lon,
        times[:4, 0],
        **{key: scan[key] for key in ("pose_model", "detector", "surface")},
    )
    np.testing.assert_array_equal(projected.status, status[:4, 0])
    np.testing.assert_array_equal(projected.pixels_rc, coords[:4, 0])
    reversed_scan = scan | {"scan_plane_normal_i": (0.0, -1.0, 0.0)}
    reversed_crossings = solve_scan_plane_crossing(angles, lon, **reversed_scan)
    np.testing.assert_array_equal(reversed_crossings.times_s, times[:, 0])
    np.testing.assert_array_equal(reversed_crossings.pixels_rc, coords[:, 0])


def test_inverse_uses_ellipsoidal_terrain_height_and_preserves_nodata(scan):
    axis = np.array([-0.001, 0.001], dtype=np.float64)
    surface = TerrainSurface(
        ElevationGrid(axis, axis, np.full((2, 2), 100.0, dtype=np.float64), height_ceiling_m=100)
    )
    terrain = scan | {"surface": surface}
    crossing = solve_scan_plane_crossing(1e-5, 3e-6, **terrain)
    assert crossing.status.item() == GeolocationStatus.OK
    time_ref, coords_ref = _reference(1e-5, 3e-6, 100)
    assert crossing.times_s == pytest.approx(time_ref, abs=1e-10, rel=0)
    np.testing.assert_allclose(crossing.pixels_rc, coords_ref, atol=3e-10, rtol=0)
    _assert_no_passage(
        GeolocationStatus.INDETERMINATE, solve_scan_plane_crossing(1e-5, 0.002, **terrain)
    )
    _assert_no_passage(GeolocationStatus.OCCLUDED, solve_scan_plane_crossing(0, np.pi, **scan))


def test_fixed_column_crossing_returns_free_detector_row(pose):
    def trajectory(times):
        pos = np.column_stack((np.full_like(times, _A + _H), _V * times, np.zeros_like(times)))
        return pos, _orientation(times)

    # Column 3 of the configured projection consists of the rays with x/z = 0.05.
    slope = 0.05
    norm = sqrt(1 + slope**2)
    options = dict(
        pose_model=replace(pose, pose_at=trajectory),
        detector=_Pinhole(),
        scan_interval=pose.validity,
        scan_plane_normal_i=(1 / norm, 0.0, -slope / norm),
    )
    lat = np.array([-2e-5, 2e-5], dtype=np.float64)
    lon = np.array([5e-5, 0], dtype=np.float64)
    crossing = solve_scan_plane_crossing_at_column(
        lat[:, None], lon, detector_column=3, surface="ellipsoid", **options
    )

    # In ITRF, the plane meets the target when (Y - V*t) = slope * depth.
    prime = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    rho = prime * np.cos(lat)
    depth = _A + _H - rho * cos(lon[0])
    expected_times = (rho * sin(lon[0]) - slope * depth) / _V
    expected_rows = -20 * (1 - _E2) * prime * np.sin(lat) / depth
    np.testing.assert_array_equal(
        crossing.status, [[GeolocationStatus.OK, GeolocationStatus.OUT_OF_FIELD]] * 2
    )
    np.testing.assert_allclose(crossing.times_s[:, 0], expected_times, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        crossing.pixels_rc[:, 0], np.column_stack((expected_rows, [3, 3])), atol=3e-10, rtol=0
    )
    assert np.isnan(crossing.times_s[:, 1]).all() and np.isnan(crossing.pixels_rc[:, 1]).all()

    _assert_no_passage(
        GeolocationStatus.INDETERMINATE,
        solve_scan_plane_crossing_at_column(
            lat[0], lon[0], detector_column=2, surface="ellipsoid", **options
        ),
    )
    with pytest.raises(ValueError, match="detector column must be nonnegative"):
        solve_scan_plane_crossing_at_column(
            lat[0], lon[0], detector_column=-1, surface="ellipsoid", **options
        )


def _assert_no_passage(expected: GeolocationStatus, crossing: ScanPlaneCrossings):
    assert crossing.status.shape == () and crossing.status.item() == expected
    assert np.isnan(crossing.times_s) and np.isnan(crossing.pixels_rc).all()


def test_ambiguous_endpoints_wrong_row_and_detector_outside_field(scan):
    for changes in (dict(scan_plane_normal_i=(1.0, 0.0, 0.0)), dict(detector_row=1)):
        _assert_no_passage(
            GeolocationStatus.INDETERMINATE, solve_scan_plane_crossing(0, 0, **(scan | changes))
        )
    _assert_no_passage(GeolocationStatus.OUT_OF_FIELD, solve_scan_plane_crossing(0, 0.0003, **scan))


def test_undefined_residual_at_midpoint(scan, pose):
    def trajectory(times):
        pos = np.column_stack((np.full_like(times, _A), np.zeros_like(times), _V * (times - 1.5)))
        return pos, _orientation(times)

    options = scan | {"pose_model": replace(pose, pose_at=trajectory)}
    _assert_no_passage(GeolocationStatus.INDETERMINATE, solve_scan_plane_crossing(0, 0, **options))


def test_strict_bracket_with_no_representable_interior_time(scan, pose):
    start = np.float64(2**40)
    stop = np.nextafter(start, np.inf)

    def trajectory(times):
        z = _V * ((times - start) - (stop - start) / 2)
        pos = np.column_stack((np.full_like(times, _A + _H), np.zeros_like(times), z))
        return pos, _orientation(times)

    options = scan | dict(
        pose_model=replace(pose, validity=TimeInterval(EPOCH, start, stop), pose_at=trajectory),
        scan_interval=TimeInterval(EPOCH, start, stop),
    )
    _assert_no_passage(GeolocationStatus.INDETERMINATE, solve_scan_plane_crossing(0, 0, **options))


def test_raster_validation():
    for crs, affine, shape in (
        ("EPSG:4979", (1, 0, 0, 0, 1, 0), (1, 1)),
        ("unrecognized", (1, 0, 0, 0, 1, 0), (1, 1)),
        ("EPSG:4326", (1, 2, 0, 2, 4, 0), (1, 1)),
        ("EPSG:4326", (1, 0, 0, 0, 1, 0), (0, 1)),
    ):
        with pytest.raises(ValueError):
            RasterGrid(crs, affine, shape)


@pytest.mark.parametrize(
    "changes, match",
    [
        (dict(scan_interval=TimeInterval(EPOCH, 1, 1)), "increasing"),
        (dict(scan_interval=TimeInterval(EPOCH, 0, 4)), "validity interval"),
        (dict(scan_plane_normal_i=(0.0, 3.0, 0.0)), "unit vector"),
        (dict(detector_row=-1), "nonnegative"),
    ],
)
def test_scan_inputs(scan, changes, match):
    with pytest.raises(ValueError, match=match):
        solve_scan_plane_crossing(0, 0, **(scan | changes))
