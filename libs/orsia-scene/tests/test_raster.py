"""Check native cell selection and the distinction between absent data and zero."""

from typing import Literal

import numpy as np
import pytest

from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.radiometry import (
    PupilRay,
    RadianceSegment,
    RadianceStatus,
    TabulatedRadianceSpectrum,
)
from orsia_geometry.earth.geodetic import to_geocentric
from orsia_geometry.earth.terrain import ElevationGrid, TerrainSurface
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_scene.raster import raster_cell_at, raster_radiance


def _nadir(lon_deg: float) -> PupilRay:
    lon = np.deg2rad(lon_deg)
    origin = to_geocentric(np.float64(0), lon, np.float64(1000))
    return PupilRay(origin, np.array([-np.cos(lon), -np.sin(lon), 0], dtype=np.float64), "ITRF")


def test_static_radiance_retains_native_tables_and_explicit_missing_cells():
    grid = RasterGrid("EPSG:4326", (1, 0, -1, 0, -2, 1), (1, 3))
    table = TabulatedRadianceSpectrum(
        SpectralCoordinate.WAVELENGTH_NM,
        (RadianceSegment(np.array([500, 600], np.float32), np.array([3, 5], np.float32)),),
    )
    row: list[TabulatedRadianceSpectrum | Literal["zero"] | RadianceStatus] = [
        table,
        "zero",
        RadianceStatus.MISSING_SURFACE,
    ]
    field = raster_radiance(grid, [row], surface="ellipsoid")
    row[0] = "zero"
    assert field.tabulated_spectrum(_nadir(-0.001), 22) is table
    assert field.tabulated_spectrum(_nadir(0), 22) == "zero"
    assert field.tabulated_spectrum(_nadir(1.001), 22) is RadianceStatus.MISSING_SURFACE
    assert (
        field.tabulated_spectrum(_nadir(2.1), 22) is RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
    )
    with pytest.raises(ValueError, match="time must be finite"):
        field.tabulated_spectrum(_nadir(0), np.nan)
    with pytest.raises(ValueError, match="raster grid shape"):
        raster_radiance(grid, [[table]], surface="ellipsoid")


def test_surface_lookup_distinguishes_miss_from_unresolved_terrain():
    angles = np.array([-0.001, 0.001], np.float64)
    surface = TerrainSurface(
        ElevationGrid(
            angles, angles, np.array([[100, np.nan], [100, 100]], np.float64), height_ceiling_m=200
        )
    )
    grid = RasterGrid("EPSG:4326", (2, 0, -1, 0, -2, 1), (1, 1))
    locate = raster_cell_at(grid, surface=surface)
    nadir = _nadir(0)
    assert locate(nadir) is RadianceStatus.MISSING_SURFACE
    outward = PupilRay(nadir.origin_m, -nadir.unit_direction, "ITRF")
    assert locate(outward) is RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
