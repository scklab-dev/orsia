"""Reference intersections and input validation for the WGS84 ellipsoid."""

import numpy as np
import pytest

from orsia_geometry.earth.ellipsoid import (
    WGS84_SEMIAXES_M,
    WGS84_SEMIMAJOR_AXIS_M,
    intersect_ellipsoid,
)

X = np.array([1.0, 0.0, 0.0], dtype=np.float64)
Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def test_wgs84_equatorial_polar_intersections():
    axes = np.array(WGS84_SEMIAXES_M, dtype=np.float64)
    origins = np.diag(axes + 700000.0)
    directions = -np.eye(3, dtype=np.float64)
    before = origins.copy(), directions.copy()
    hit, points = intersect_ellipsoid(origins, directions)
    assert hit.all()
    np.testing.assert_allclose(points, np.diag(axes), atol=2e-9, rtol=0)
    np.testing.assert_allclose(np.sum((points / axes) ** 2, axis=-1), 1, atol=1e-15, rtol=0)
    assert hit.flags.owndata and hit.flags.writeable
    assert points.flags.owndata and points.flags.writeable
    points[:] = 0
    np.testing.assert_array_equal(origins, before[0])
    np.testing.assert_array_equal(directions, before[1])


def test_wgs84_off_axis_geodetic_target_and_nearest_root():
    # Independent height-zero geodetic construction, 48 deg N, 35 deg E.
    # Defining values are reference fixtures, independent of the imported tuple.
    a, inverse_flattening = 6378137.0, 298.257223563
    e2 = (2 - 1 / inverse_flattening) / inverse_flattening
    latitude, longitude = np.deg2rad(np.array([48.0, 35.0], dtype=np.float64))
    normal_radius = a / np.sqrt(1 - e2 * np.sin(latitude) ** 2)
    target = normal_radius * np.array(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            (1 - e2) * np.sin(latitude),
        ]
    )
    origin = target + np.array([600000.0, -100000.0, 500000.0], dtype=np.float64)
    direction = target - origin
    direction /= np.linalg.norm(direction)
    hit, point = intersect_ellipsoid(origin, direction)
    assert hit
    np.testing.assert_allclose(point, target, atol=3e-9, rtol=0)


def test_wgs84_surface_inside_backward_and_horizon_cases():
    a = WGS84_SEMIMAJOR_AXIS_M
    origins = np.array(
        [
            [a + 1e-3, 0, 0],
            [a + 700000, 0, 0],
            [0, 0, 0],
            [a, 0, 0],
            [a, 0, 0],
            [a, -a, 0],
            [a - 1e-3, -700000, 0],
            [a + 1e-3, -700000, 0],
        ],
        dtype=np.float64,
    )
    directions = np.array([-X, X, X, X, -X, Y, Y, Y])
    hit, points = intersect_ellipsoid(origins, directions)
    np.testing.assert_array_equal(hit, [True, False, True, True, True, True, True, False])
    np.testing.assert_allclose(points[[0, 2, 3, 4, 5]], np.tile(a * X, (5, 1)), atol=2e-9, rtol=0)
    assert np.isnan(points[~hit]).all()
    # A 1 mm inward shift resolves a near-tangent hit; no discriminant snapping.
    assert points[6, 1] < 0
    np.testing.assert_allclose(
        np.sum((points[hit] / WGS84_SEMIAXES_M) ** 2, axis=-1), 1, atol=2e-15, rtol=0
    )


def test_wgs84_empty_batches():
    origins = np.empty((2, 0, 3), dtype=np.float64)
    hit, points = intersect_ellipsoid(origins, origins)
    assert hit.shape == (2, 0) and points.shape == (2, 0, 3)


@pytest.mark.parametrize(
    "origin,direction",
    [
        (np.zeros(2, dtype=np.float64), X),
        (X, X[None]),
        (X, 2 * X),
        (np.full(3, np.nan, dtype=np.float64), X),
        (X, np.full(3, np.inf, dtype=np.float64)),
        (np.array(0.0, dtype=np.float64), X),
    ],
)
def test_invalid_rays(origin, direction):
    with pytest.raises(ValueError, match="rays"):
        intersect_ellipsoid(origin, direction)


def test_allowed_norm_roundoff_keeps_horizon_discriminant_correct():
    origin = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    direction = np.array([-np.sqrt(0.75 - 1e-11), np.sqrt(0.25 + 1e-11), 0.0], dtype=np.float64) * (
        1 + 5e-11
    )
    # WGS84 equatorial rays share the circular horizon of this independent sphere.
    ellipsoid_hit, ellipsoid_point = intersect_ellipsoid(WGS84_SEMIMAJOR_AXIS_M * origin, direction)
    assert not ellipsoid_hit and np.isnan(ellipsoid_point).all()
