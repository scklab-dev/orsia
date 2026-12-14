"""Exercise the application boundary between offline reflectance and scene physics."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from orsia_data.products.sentinel2 import open_sentinel2_l2a
from orsia_data.sources.reflectance import (
    BandMetadata,
    SurfaceReflectanceBand,
)
from orsia_foundations.bands import BandResponse
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.radiometry import RadianceStatus
from orsia_geometry.geolocation.paths import LocalSceneFrame, SolarPathGeometry
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_scene.surface import (
    BandInput,
    ReconstructedSurface,
    ReflectanceMap,
    SyntheticSurface,
    lambertian,
    linear_at_centroids,
)

_TIME = datetime(2026, 3, 5, 12, tzinfo=UTC)
# Local east, north, up at the intersection of the equator and UTM zone 31 central meridian.
_LON = np.deg2rad(3.0)
_C, _S = np.cos(_LON), np.sin(_LON)
_FRAME = LocalSceneFrame(
    np.array([_C, _S, 0], dtype=np.float64) * 6378137,
    np.array([[-_S, 0, _C], [_C, 0, _S], [0, 1, 0]], dtype=np.float64),
)


def _response(centre: int) -> BandResponse[np.float64]:
    # The fixture calibration is asymmetric: mean wavelengths are 605 and 705 nm.
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([centre - 10, centre + 10], dtype=np.float64)
    )
    return BandResponse(grid, np.array([1, 3], dtype=np.float64))


def _safe(path: Path) -> None:
    base = path / "GRANULE/tile"
    for band, spacing, codes in [
        ("B04", 10, [[0, 3000, 1000], [1000, 2000, 3000]]),
        ("B05", 20, [[7000, 4000]]),
    ]:
        image = base / f"IMG_DATA/R{spacing}m/MSI_{band}_{spacing}m.jp2"
        image.parent.mkdir(parents=True)
        Image.fromarray(np.array(codes, dtype=np.uint16)).save(image)
    (path / "MTD_MSIL2A.xml").write_text("""
    <Product>
        <PRODUCT_URI>fixture.SAFE</PRODUCT_URI>
        <PRODUCT_TYPE>S2MSI2A</PRODUCT_TYPE>
        <PROCESSING_BASELINE>05.11</PROCESSING_BASELINE>
        <IMAGE_FILE>GRANULE/tile/IMG_DATA/R10m/MSI_B04_10m</IMAGE_FILE>
        <IMAGE_FILE>GRANULE/tile/IMG_DATA/R20m/MSI_B05_20m</IMAGE_FILE>
        <Special_Values><SPECIAL_VALUE_TEXT>NODATA</SPECIAL_VALUE_TEXT>
            <SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>
        <Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT>
            <SPECIAL_VALUE_INDEX>65535</SPECIAL_VALUE_INDEX></Special_Values>
        <BOA_QUANTIFICATION_VALUE unit="none">10000</BOA_QUANTIFICATION_VALUE>
        <BOA_ADD_OFFSET band_id="3">-1000</BOA_ADD_OFFSET>
        <BOA_ADD_OFFSET band_id="4">-1000</BOA_ADD_OFFSET>
        <Spectral_Information bandId="3"><Wavelength><CENTRAL unit="nm">600</CENTRAL>
            </Wavelength></Spectral_Information>
        <Spectral_Information bandId="4"><Wavelength><CENTRAL unit="nm">700</CENTRAL>
            </Wavelength></Spectral_Information>
    </Product>""")
    (base / "MTD_TL.xml").write_text("""
    <Tile>
        <SENSING_TIME>2026-03-05T12:00:00Z</SENSING_TIME>
        <CLOUDY_PIXEL_PERCENTAGE>7</CLOUDY_PIXEL_PERCENTAGE>
        <Mean_Sun_Angle><ZENITH_ANGLE unit="deg">45</ZENITH_ANGLE>
            <AZIMUTH_ANGLE unit="deg">155</AZIMUTH_ANGLE></Mean_Sun_Angle>
        <Mean_Viewing_Incidence_Angle bandId="3"><ZENITH_ANGLE unit="deg">2</ZENITH_ANGLE>
            <AZIMUTH_ANGLE unit="deg">50</AZIMUTH_ANGLE></Mean_Viewing_Incidence_Angle>
        <HORIZONTAL_CS_CODE>EPSG:32631</HORIZONTAL_CS_CODE>
        <Size resolution="10"><NROWS>2</NROWS><NCOLS>3</NCOLS></Size>
        <Size resolution="20"><NROWS>1</NROWS><NCOLS>2</NCOLS></Size>
        <Geoposition resolution="10">
            <ULX>500000</ULX><ULY>20</ULY><XDIM>10</XDIM><YDIM>-10</YDIM>
        </Geoposition>
        <Geoposition resolution="20">
            <ULX>500000</ULX><ULY>20</ULY><XDIM>20</XDIM><YDIM>-20</YDIM>
        </Geoposition>
    </Tile>""")


def _memory() -> tuple[SurfaceReflectanceBand, ...]:
    grid = RasterGrid("EPSG:32631", (10, 0, 500000, 0, -10, 20), (2, 2))
    return tuple(
        SurfaceReflectanceBand(
            np.full(grid.shape, value, dtype=np.float64),
            np.ones(grid.shape, dtype=np.bool_),
            grid,
            BandMetadata(
                str(centre),
                grid,
                None,
                centre,
                "all valid",
                _response(centre),
                uncertainty=0.01,
            ),
        )
        for centre, value in ((600, 0.2), (700, 0.6))
    )


def _reconstruct(inputs: tuple[SurfaceReflectanceBand, ...]) -> ReconstructedSurface:
    bands = []
    for band in inputs:
        response = band.metadata.spectral_response
        assert response is not None
        bands.append(BandInput(band.reflectance, band.valid, band.grid, response))
        band.reflectance[:] = 0
        band.valid[:] = False
    return ReconstructedSurface(tuple(bands), linear_at_centroids, lambertian, _FRAME)


def _query(surface: ReflectanceMap, east: float, wavelength: float = 655) -> None:
    paths = np.array([[east, 15, 0], [east, 15, 10]], dtype=np.float64)
    geometry = SolarPathGeometry(paths, paths, 1.0)
    values = surface.reflectance(
        paths[0], 0, geometry, np.array([wavelength, 630, wavelength], dtype=np.float32)
    )
    if east < 10:
        assert values is RadianceStatus.MISSING_SURFACE
    elif east > 20:
        assert values is RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
    elif wavelength < 605:
        assert values is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    else:
        assert isinstance(values, np.ndarray) and values.dtype == np.float32
        np.testing.assert_allclose(values, [0.4, 0.3, 0.4])


def test_unchanged_model_with_native_or_synthetic_bands(tmp_path: Path) -> None:
    _safe(tmp_path)
    responses = {"B04": _response(600), "B05": _response(700)}
    product = open_sentinel2_l2a(tmp_path, responses=responses)
    for response in responses.values():
        response.grid.points[:] = 0
    # The same 20 m square spans one B05 pixel and four B04 pixels.
    b05 = product.read_band("B05", cols=slice(1))
    b04 = product.read_band("B04", cols=slice(2))
    assert b05.grid.shape == (1, 1) and b04.grid.shape == (2, 2)
    red = b04.metadata
    assert red.view_deg == (2, 50) and red.sun_deg == (45, 155)
    assert red.cloud_percent == 7 and red.acquired_at == _TIME
    assert red.uncertainty is None
    assert red.spectral_response is not None
    assert not red.spectral_response.grid.points.flags.writeable
    np.testing.assert_array_equal(red.spectral_response.grid.points, [590, 610])
    surface = _reconstruct((b05, b04))
    for path in tmp_path.rglob("*.jp2"):
        path.unlink()
    _query(surface, 15)
    _query(surface, 5)
    _query(surface, 25)
    _query(surface, 15, 600)
    _query(_reconstruct(_memory()), 15)
    _query(
        SyntheticSurface(
            np.array([605, 705], dtype=np.float64),
            np.array([0.2, 0.6], dtype=np.float64),
            lambertian,
        ),
        15,
    )


def test_inspect_without_decoding(tmp_path: Path) -> None:
    _safe(tmp_path)
    for image in tmp_path.rglob("*.jp2"):
        image.write_bytes(b"not an image")
    red, edge = open_sentinel2_l2a(tmp_path).bands
    assert red.centre_nm == 600 and edge.centre_nm == 700
    assert red.spectral_response is None and edge.view_deg is None
