"""Verify distinct solar and viewing integrations in a local flat scene."""

from math import cos, radians, sin

import numpy as np
import pytest

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.radiometry import PupilRay, RadianceStatus
from orsia_geometry.geolocation.paths import (
    LocalSceneFrame,
    LocalTerrain,
    SolarPathGeometry,
    TerrainPathStatus,
    flat_reflection_paths,
    terrain_reflection_paths,
)
from orsia_radiative import solar
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.irradiance import SolarIrradianceSpectrum
from orsia_scene.direct import DirectSolarSurface, slant_optical_depths, solar_direct_radiance


def f64(values):
    return np.array(values, dtype=np.float64)


HEIGHTS = f64([0, 40, 100])
REFERENCE = 1.5e11
SOLAR = f64([sin(radians(30)), 0, cos(radians(30))])
VIEW = f64([-sin(radians(20)), 0, cos(radians(20))])
ORIGIN = f64([6_400_000, 700_000, 900_000])
ROTATION = f64([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
FRAME = LocalSceneFrame(ORIGIN, ROTATION)
GRID = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, f64([490, 500, 530]))
BETA = f64([0.002, 0.006, 0.001])


def ray(z, *, frame=FRAME, direction=-VIEW):
    pupil = VIEW * (z / VIEW[2])
    return PupilRay(
        frame.origin_itrf_m + frame.local_to_itrf @ pupil, frame.local_to_itrf @ direction, "ITRF"
    )


def paths(pupil, *, frame=FRAME):
    result = flat_reflection_paths(
        pupil, frame, SOLAR, HEIGHTS, horizontal_edges_m=(f64([-25, 10, 20]), f64([-1, 1]))
    )
    assert result is not None
    return result


def constant(points, t_s, grid):
    assert grid is GRID and t_s == 4
    assert not points.flags.writeable
    return np.broadcast_to(BETA, (len(points), len(BETA)))


def build(geometry_at, extinction_at=constant, *, surface_at=None, samples=2, waves=None):
    if waves is None:
        waves = GRID.points
    return solar_direct_radiance(
        geometry_at,
        surface_at or (lambda *_: DirectSolarSurface(np.full(3, 0.3, dtype=np.float64), REFERENCE)),
        extinction_at,
        GRID,
        SolarIrradianceSpectrum(waves, np.full_like(waves, 2)),
        reference_distance_m=REFERENCE,
        samples_per_segment=samples,
    )


def test_direct_uniform_equals_column_without_delta_m_and_changes_for_inside_pupil():
    above = ray(260)
    geometry = paths(above)
    local = LocalSceneFrame(f64([0, 0, 0]), np.eye(3, dtype=np.float64))
    local_paths = paths(ray(260, frame=local), frame=local)
    np.testing.assert_allclose(geometry.sun_vertices_m, local_paths.sun_vertices_m, atol=1e-9)
    np.testing.assert_allclose(geometry.view_vertices_m, local_paths.view_vertices_m, atol=1e-9)
    assert np.any(np.isclose(geometry.sun_vertices_m[:, 0], 20))
    assert np.any(np.isclose(geometry.view_vertices_m[:, 0], -25))
    field = build(lambda r, _: paths(r))
    expected = solar.radiance(
        AtmosphericOptics(GRID, absorption_depth=np.diff(HEIGHTS)[:, None] * BETA),
        angles=solar.SolarAngles(30, 20, 180),
        irradiance=f64([2, 2, 2]),
        surface_reflectance=f64([0.3, 0.3, 0.3]),
        controls=solar.ScatteringDiscretization(max_order=0),
    ).density
    calculated = field.spectrum(above, 4, GRID.points)
    np.testing.assert_allclose(calculated, expected, rtol=2e-12)
    inside = ray(60)
    inside_geometry = paths(inside)
    np.testing.assert_allclose(inside_geometry.view_vertices_m[-1, 2], 60, atol=1e-9)
    inside_depths = slant_optical_depths(inside_geometry, GRID, 4, constant, samples_per_segment=1)
    assert not isinstance(inside_depths, RadianceStatus)
    np.testing.assert_allclose(inside_depths.view, 60 / VIEW[2] * BETA, rtol=2e-12)
    np.testing.assert_allclose(inside_depths.sun, 100 / SOLAR[2] * BETA, rtol=2e-12)
    np.testing.assert_allclose(
        field.spectrum(inside, 4, GRID.points), expected * np.exp(40 / VIEW[2] * BETA), rtol=2e-12
    )


@pytest.mark.parametrize("sun_only", [True, False])
def test_one_path_excess_uses_field_and_preserves_background_on_both_paths(sun_only):
    geometry = paths(ray(260))

    def field(points, t_s, grid):
        # Quadratic height profile: two points per smooth segment give its exact integral.
        inside = points[:, 0] > 1e-7 if sun_only else points[:, 0] < -1e-7
        return constant(points, t_s, grid) + (inside * (points[:, 2] / 100) ** 2)[:, None] * BETA

    depths = slant_optical_depths(geometry, GRID, 4, field, samples_per_segment=2)
    assert not isinstance(depths, RadianceStatus)
    np.testing.assert_allclose(
        depths.sun, (100 + (100 / 3 if sun_only else 0)) / SOLAR[2] * BETA, rtol=2e-12
    )
    np.testing.assert_allclose(
        depths.view, (100 + (0 if sun_only else 100 / 3)) / VIEW[2] * BETA, rtol=2e-12
    )
    low = slant_optical_depths(geometry, GRID, 4, field, samples_per_segment=1)
    assert not isinstance(low, RadianceStatus)
    assert (low.sun if sun_only else low.view)[0] < (depths.sun if sun_only else depths.view)[0]


def test_shadow_and_unknown_support_are_not_interchangeable():
    pupil = ray(200)
    assert flat_reflection_paths(pupil, FRAME, -SOLAR, HEIGHTS) is None
    assert flat_reflection_paths(ray(200, direction=VIEW), FRAME, SOLAR, HEIGHTS) is None
    np.testing.assert_array_equal(
        build(lambda *_: "zero").spectrum(pupil, 0, GRID.points), np.zeros_like(GRID.points)
    )
    for status in (
        RadianceStatus.UNKNOWN_ILLUMINATION,
        RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT,
    ):
        assert build(lambda *_, status=status: status).spectrum(pupil, 0, GRID.points) is status
    assert (
        build(lambda r, _: paths(r), surface_at=lambda *_: RadianceStatus.MISSING_SURFACE).spectrum(
            pupil, 0, GRID.points
        )
        is RadianceStatus.MISSING_SURFACE
    )
    assert (
        build(lambda r, _: paths(r), waves=GRID.points[:2]).spectrum(pupil, 4, GRID.points)
        is RadianceStatus.MISSING_IRRADIANCE
    )

    def unknown_view(points, t_s, grid):
        return (
            RadianceStatus.MISSING_ATMOSPHERE
            if np.any(points[:, 0] < 0)
            else constant(points, t_s, grid)
        )

    for extinction in (unknown_view, lambda *_: RadianceStatus.MISSING_ATMOSPHERE):
        assert (
            build(lambda r, _: paths(r), extinction).spectrum(pupil, 4, GRID.points)
            is RadianceStatus.MISSING_ATMOSPHERE
        )


def test_invalid_path_providers_and_boundaries_fail_explicitly():
    geometry = paths(ray(100))
    with pytest.raises(ValueError, match="positive integer"):
        build(lambda *_: geometry, samples=0)
    with pytest.raises(ValueError, match="two wavelengths"):
        build(lambda *_: geometry, waves=GRID.points[:1])
    with pytest.raises(ValueError, match="above"):
        paths(ray(-10))
    with pytest.raises(ValueError, match="float64 unit"):
        flat_reflection_paths(ray(60), FRAME, SOLAR * 2, HEIGHTS)
    with pytest.raises(ValueError, match="increasing"):
        flat_reflection_paths(ray(60), FRAME, SOLAR, HEIGHTS[::-1])
    with pytest.raises(ValueError, match="proper"):
        LocalSceneFrame(ORIGIN, -ROTATION)
    with pytest.raises(ValueError, match="finite"):
        LocalSceneFrame(f64([np.nan, 0, 0]), ROTATION)
    with pytest.raises(ValueError, match="same impact"):
        SolarPathGeometry(geometry.sun_vertices_m, geometry.view_vertices_m + 1, 0.5)
    with pytest.raises(ValueError, match="nonzero segments"):
        SolarPathGeometry(np.zeros((2, 3), dtype=np.float64), geometry.view_vertices_m, 0.5)
    with pytest.raises(ValueError, match="incidence cosine"):
        SolarPathGeometry(geometry.sun_vertices_m, geometry.view_vertices_m, 0)


def local_nadir(x, y, z, direction=None):
    if direction is None:
        direction = f64([0, 0, -1])
    return PupilRay(ORIGIN + ROTATION @ f64([x, y, z]), ROTATION @ direction, "ITRF")


def from_terrain_outcome(result):
    if isinstance(result, SolarPathGeometry):
        return result
    return {
        TerrainPathStatus.MISS: "zero",
        TerrainPathStatus.SHADOW: "zero",
        TerrainPathStatus.UNKNOWN_SURFACE: RadianceStatus.MISSING_SURFACE,
        TerrainPathStatus.UNKNOWN_ILLUMINATION: RadianceStatus.UNKNOWN_ILLUMINATION,
    }[result]


def test_terrain_paths_use_first_impact_slope_and_inside_pupil():
    x, y = f64([-10, 10, 50]), f64([-10, 10])
    ground = np.broadcast_to(10 + 0.2 * x, (2, 3))
    terrain = LocalTerrain(x, y, ground, 30)
    pupil = local_nadir(0, -2, 25)
    result = terrain_reflection_paths(
        pupil, FRAME, SOLAR, HEIGHTS, terrain, horizontal_edges_m=(f64([5]), f64([]))
    )
    assert isinstance(result, SolarPathGeometry)
    expected_cosine = (SOLAR[2] - 0.2 * SOLAR[0]) / np.sqrt(1 + 0.2**2)
    assert result.incidence_cosine == pytest.approx(expected_cosine)
    np.testing.assert_allclose(result.sun_vertices_m[0], [0, -2, 10])
    np.testing.assert_allclose(result.view_vertices_m[-1], [0, -2, 25])
    assert any(np.isclose(result.sun_vertices_m[:, 0], 5))
    assert result.sun_vertices_m[-1, 2] == pytest.approx(100)
    observed = build(lambda *_: result).spectrum(pupil, 4, GRID.points)
    expected = 0.3 * 2 * expected_cosine / np.pi * np.exp(-BETA * (90 / SOLAR[2] + 15))
    np.testing.assert_allclose(observed, expected, rtol=2e-14)


@pytest.mark.parametrize(
    "ridge_height,expected",
    [(25.0, TerrainPathStatus.SHADOW), (np.nan, TerrainPathStatus.UNKNOWN_ILLUMINATION)],
)
def test_ridge_on_solar_leg_is_not_an_extinction_or_missing_view(ridge_height, expected):
    terrain = LocalTerrain(
        f64([-10, 10, 12, 14, 50]),
        f64([-10, 10]),
        np.tile(f64([0, 0, ridge_height, 0, 0]), (2, 1)),
        30,
    )
    pupil = local_nadir(0, -2, 90)

    def geometry(r, _):
        return terrain_reflection_paths(r, FRAME, SOLAR, HEIGHTS, terrain)

    assert geometry(pupil, 4) is expected

    def uncalled(*_):
        pytest.fail("Known shadow or unknown geometry must bypass surface and extinction")

    spectrum = build(
        lambda r, t: from_terrain_outcome(geometry(r, t)), uncalled, surface_at=uncalled
    ).spectrum(pupil, 4, GRID.points)
    if expected is TerrainPathStatus.SHADOW:
        np.testing.assert_array_equal(spectrum, np.zeros_like(GRID.points))
    else:
        assert spectrum is RadianceStatus.UNKNOWN_ILLUMINATION


def test_terrain_distinguishes_miss_missing_surface_and_back_facing():
    x, y = f64([-10, 10]), f64([-10, 10])
    terrain = LocalTerrain(x, y, f64([[0, 10], [0, 10]]), 20)
    assert (
        terrain_reflection_paths(
            local_nadir(0, -2, 25, -f64([0, 0, -1])), FRAME, SOLAR, HEIGHTS, terrain
        )
        is TerrainPathStatus.MISS
    )
    result = terrain_reflection_paths(local_nadir(20, -2, 25), FRAME, SOLAR, HEIGHTS, terrain)
    assert result is TerrainPathStatus.UNKNOWN_SURFACE
    assert (
        build(lambda *_: from_terrain_outcome(result)).spectrum(ray(25), 4, GRID.points)
        is RadianceStatus.MISSING_SURFACE
    )
    assert (
        terrain_reflection_paths(local_nadir(0, -2, 25), FRAME, -SOLAR, HEIGHTS, terrain)
        is TerrainPathStatus.SHADOW
    )
    assert (
        terrain_reflection_paths(local_nadir(0, -2, 25), FRAME, f64([-1, 0, 0]), HEIGHTS, terrain)
        is TerrainPathStatus.UNKNOWN_ILLUMINATION
    )
    assert (
        terrain_reflection_paths(local_nadir(0, 0, 25), FRAME, SOLAR, HEIGHTS, terrain)
        is TerrainPathStatus.UNKNOWN_SURFACE
    )
    assert (
        terrain_reflection_paths(local_nadir(0, -2, 1), FRAME, SOLAR, HEIGHTS, terrain)
        is TerrainPathStatus.UNKNOWN_SURFACE
    )
    with pytest.raises(ValueError, match="enclose"):
        terrain_reflection_paths(local_nadir(0, -2, 25), FRAME, SOLAR, f64([6, 100]), terrain)
    with pytest.raises(ValueError, match="below the ceiling"):
        LocalTerrain(x, y, np.ones((2, 2), dtype=np.float64), 0)


def test_first_view_impact_is_near_ridge_not_ground_behind_it():
    x, y = f64([-10, 0, 10, 12, 14, 30, 50]), f64([-10, 10])
    terrain = LocalTerrain(x, y, np.tile(f64([0, 0, 0, 25, 0, 0, 0]), (2, 1)), 30)
    direction = f64([-1, 0, -0.5]) / np.hypot(1, 0.5)
    pupil = local_nadir(30, -2, 20, direction)
    geometry = terrain_reflection_paths(pupil, FRAME, f64([0, 0, 1]), HEIGHTS, terrain)
    assert isinstance(geometry, SolarPathGeometry)
    x_hit = 170 / 13  # 20 + 0.5*(x - 30) = 25 - 12.5*(x - 12).
    np.testing.assert_allclose(geometry.view_vertices_m[0], [x_hit, -2, 5 + 0.5 * x_hit])
    np.testing.assert_allclose(geometry.view_vertices_m[-1], [30, -2, 20])
