"""Check the surface contract independently of product readers."""

from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_data.sources.reflectance import SurfaceReflectanceBand
from orsia_foundations.arrays import FloatVector
from orsia_foundations.bands import BandResponse
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.radiometry import RadianceStatus
from orsia_foundations.time import TimeInterval
from orsia_geometry.geolocation.paths import SolarPathGeometry
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_scene.surface import SyntheticSurface, lambertian, linear_at_centroids

_PATH = np.array([[0, 0, 0], [1, 0, 1]], dtype=np.float64)
_GEOMETRY = SolarPathGeometry(_PATH, _PATH, 2**-0.5)


def test_known_spectrum_time_direction_and_snapshots() -> None:
    axis = np.array([400, 800], dtype=np.float32)
    values = np.array([0.1, 0.9], dtype=np.float64)
    validity = TimeInterval(datetime(2025, 1, 1, tzinfo=UTC), -1, 2)

    def directional(spectrum: FloatVector, geometry: SolarPathGeometry) -> FloatVector:
        return spectrum * geometry.incidence_cosine

    surface = SyntheticSurface(axis, values, directional, validity)
    axis[:] = 1
    values[:] = 0
    query = np.array([800, 600, 400], dtype=np.float64)
    result = surface.reflectance(_PATH[0], 2, _GEOMETRY, query)
    assert isinstance(result, np.ndarray) and result.dtype == np.float64
    np.testing.assert_allclose(result, np.array([0.9, 0.5, 0.1], dtype=np.float64) / np.sqrt(2))
    status = surface.reflectance(_PATH[0], 3, _GEOMETRY, query)
    assert status is RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
    query[0] = 800.000001
    assert (
        surface.reflectance(_PATH[0], -1, _GEOMETRY, query)
        is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    )
    with pytest.raises(ValueError, match="impact"):
        surface.reflectance(_PATH[1], 0, _GEOMETRY, query)


def test_invalid_reflectance_is_not_clipped() -> None:
    axis = np.array([400, 500], dtype=np.float64)
    with pytest.raises(ValueError, match="reflectance"):
        SyntheticSurface(axis, axis, lambertian)
    with pytest.raises(ValueError, match="increasing"):
        SyntheticSurface(axis[::-1], axis, lambertian)
    surface = SyntheticSurface(axis, np.ones_like(axis), lambda values, paths: values * 2)
    assert surface.reflectance(_PATH[0], 0, _GEOMETRY, axis) is RadianceStatus.MISSING_SURFACE


def test_response_snapshots_and_masked_band() -> None:
    raster = RasterGrid("EPSG:4326", (1, 0, 0, 0, -1, 1), (1, 2))
    axis = np.array([400, 500], dtype=np.float32)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, axis)
    response = BandResponse(grid, np.ones_like(axis))
    values = np.array([[0.5, np.nan]], dtype=np.float32)
    valid = np.isfinite(values)
    with pytest.raises(ValueError, match="mask"):
        SurfaceReflectanceBand(values, ~valid, raster, response)
    band = SurfaceReflectanceBand(values, valid, raster, response)
    assert band.spectral_response is not None
    with pytest.raises(ValueError, match="centroids"):
        linear_at_centroids((band.spectral_response, response))
    response.coefficients[:] = 0
    grid.points[:] = 0
    np.testing.assert_array_equal(band.spectral_response.coefficients, [0.5, 0.5])
    np.testing.assert_array_equal(band.spectral_response.grid.points, axis)
    assert not band.spectral_response.grid.points.flags.writeable
    assert band.reflectance is values and band.valid is valid
    wavenumbers = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, axis)
    with pytest.raises(ValueError, match="vacuum wavelengths"):
        SurfaceReflectanceBand(values, valid, raster, BandResponse(wavenumbers, np.ones_like(axis)))
