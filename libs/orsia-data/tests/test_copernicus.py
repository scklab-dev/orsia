"""Check DEM sample centres, heights, missing data and datum requirements."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.copernicus_dem import open_copernicus_dem, read_copernicus_dem


def _tile(path: Path, *, vertical: int | None = 3855, raster: int = 2, unit: int = 9001) -> Path:
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags.tagtype[33550] = tags.tagtype[33922] = 12
    tags.tagtype[34735] = 3
    tags[33550] = (2 / 3600, 1 / 3600, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, -105.0, 61.0, 0.0)
    keys = [1024, 0, 1, 2, 1025, 0, 1, raster, 2048, 0, 1, 4326, 2054, 0, 1, 9102]
    if vertical is not None:
        keys.extend([4096, 0, 1, vertical, 4099, 0, 1, unit])
    tags[34735] = (1, 1, 0, len(keys) // 4, *keys)
    tags[42113] = "-9999"
    image = Image.fromarray(np.array([[0, -9999, -18.5], [100, np.nan, 3.25]], dtype=np.float32))
    image.save(path, tiffinfo=tags)
    return path


def test_tile_points_and_heights(tmp_path: Path) -> None:
    tile = read_copernicus_dem(_tile(tmp_path / "tile.tif"))
    assert tile.vertical_reference == "EGM2008"
    assert tile.grid.crs == "EPSG:4326" and tile.grid.shape == (2, 3)
    dx, _, left, _, dy, top = tile.grid.affine
    assert (left + 0.5 * dx, top + 0.5 * dy) == pytest.approx((-105, 61), abs=1e-12)
    assert (left + 2.5 * dx, top + 1.5 * dy) == pytest.approx(
        (-105 + 4 / 3600, 61 - 1 / 3600), abs=1e-12
    )
    assert tile.height_m.dtype == np.float32
    np.testing.assert_array_equal(tile.height_m, [[0, np.nan, -18.5], [100, np.nan, 3.25]])
    np.testing.assert_array_equal(tile.valid, [[True, False, True], [True, False, True]])


def test_requires_verified_vertical_reference(tmp_path: Path) -> None:
    path = _tile(tmp_path / "tile.tif", vertical=None)
    with pytest.raises(ValueError, match="missing vertical reference"):
        read_copernicus_dem(path)
    assert read_copernicus_dem(path, vertical_reference="EGM2008").vertical_reference == "EGM2008"
    with pytest.raises(ValueError, match="vertical reference"):
        read_copernicus_dem(_tile(path, vertical=5773), vertical_reference="EGM2008")
    with pytest.raises(ValueError, match="metres"):
        read_copernicus_dem(_tile(path, unit=9002))


def test_rejects_unsupported_or_absent_georeference(tmp_path: Path) -> None:
    path = tmp_path / "tile.tif"
    with pytest.raises(InconsistentProduct, match="PixelIsPoint"):
        read_copernicus_dem(_tile(path, raster=1))
    Image.fromarray(np.zeros((2, 3), dtype=np.float32)).save(path)
    with pytest.raises(ValueError, match="key directory"):
        read_copernicus_dem(path, vertical_reference="EGM2008")


def test_dem_crop_uses_centres_and_preserves_no_data(tmp_path: Path) -> None:
    path = _tile(tmp_path / "tile.tif", vertical=None)
    unknown = open_copernicus_dem(path)
    assert unknown.vertical_reference is None
    bbox = (-104.9995, 60.999, -104.99, 61.0)
    with pytest.raises(MissingCapability, match="vertical reference"):
        unknown.elevations(bbox)
    source = open_copernicus_dem(path, vertical_reference="EGM2008")
    result = source.elevations(bbox)
    assert result.bbox == bbox
    assert result.tile.vertical_reference == "EGM2008"
    assert result.tile.grid.shape == (2, 2)
    assert result.tile.grid.affine[2] == pytest.approx(-105 + 1 / 3600, abs=1e-12)
    np.testing.assert_array_equal(result.tile.height_m, [[np.nan, -18.5], [np.nan, 3.25]])
    np.testing.assert_array_equal(result.tile.valid, [[False, True], [False, True]])
    with pytest.raises(MissingCapability, match="no DEM point"):
        source.elevations((0, 0, 1, 1))
    with pytest.raises(ValueError, match="WGS84"):
        source.elevations((0, 1, 1, 0))
    path.unlink()
    assert result.elevations(bbox) is result
    with pytest.raises(MissingCapability, match="same requested area"):
        result.elevations((0, 0, 1, 1))
