"""Exercise the SAFE metadata and JPEG 2000 code conversion together."""

from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from PIL import Image

from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.products.sentinel2 import open_sentinel2_l2a, read_sentinel2_l2a


@pytest.fixture
def safe(tmp_path: Path) -> Path:
    granule = tmp_path / "GRANULE/L2A_TILE"
    image = granule / "IMG_DATA/R10m/TILE_B04_10m.jp2"
    image.parent.mkdir(parents=True)
    Image.fromarray(np.array([[0, 1000, 2000], [65535, 500, 14000]], dtype=np.uint16)).save(image)
    (tmp_path / "MTD_MSIL2A.xml").write_text("""
    <Product>
        <PRODUCT_TYPE>S2MSI2A</PRODUCT_TYPE>
        <PROCESSING_BASELINE>05.11</PROCESSING_BASELINE>
        <IMAGE_FILE>GRANULE/L2A_TILE/IMG_DATA/R20m/TILE_B04_20m</IMAGE_FILE>
        <IMAGE_FILE>GRANULE/L2A_TILE/IMG_DATA/R10m/TILE_B04_10m</IMAGE_FILE>
        <Special_Values><SPECIAL_VALUE_TEXT>NODATA</SPECIAL_VALUE_TEXT>
            <SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>
        <Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT>
            <SPECIAL_VALUE_INDEX>65535</SPECIAL_VALUE_INDEX></Special_Values>
        <BOA_QUANTIFICATION_VALUE unit="none">10000</BOA_QUANTIFICATION_VALUE>
        <BOA_ADD_OFFSET band_id="4">-2000</BOA_ADD_OFFSET>
        <BOA_ADD_OFFSET band_id="3">-1000</BOA_ADD_OFFSET>
    </Product>""")
    (granule / "MTD_TL.xml").write_text("""
    <Tile_Geocoding>
        <HORIZONTAL_CS_CODE>EPSG:32631</HORIZONTAL_CS_CODE>
        <Size resolution="10"><NROWS>2</NROWS><NCOLS>3</NCOLS></Size>
        <Geoposition resolution="10">
            <ULX>300000</ULX><ULY>4900020</ULY><XDIM>10</XDIM><YDIM>-10</YDIM>
        </Geoposition>
    </Tile_Geocoding>""")
    return tmp_path


def test_native_band(safe: Path) -> None:
    band = read_sentinel2_l2a(safe, "B04")
    assert band.band == "B04" and band.grid.crs == "EPSG:32631"
    assert band.grid.affine == (10, 0, 300000, 0, -10, 4900020)
    assert band.grid.shape == (2, 3)
    assert band.reflectance.dtype == np.float32
    np.testing.assert_array_equal(band.valid, [[False, True, True], [False, True, True]])
    np.testing.assert_allclose(band.reflectance, [[np.nan, 0, 0.1], [np.nan, -0.05, 1.3]])


def test_15_bit_safe_samples(safe: Path) -> None:
    image = next(safe.rglob("*.jp2"))
    # The level shift for 16 bits exceeds that for 15 bits by 16384. Keep the
    # centred coefficients and declare the lower precision in both JP2 and SIZ.
    codes = np.array([[0, 1000, 2000], [3000, 4000, 5000]], dtype=np.uint16)
    Image.fromarray(codes + 16384).save(image)
    data = bytearray(image.read_bytes())
    data[data.index(b"ihdr") + 14] = 14
    data[data.index(b"\xff\x51") + 40] = 14
    image.write_bytes(data)
    band = read_sentinel2_l2a(safe, "B04")
    np.testing.assert_allclose(band.reflectance, [[np.nan, 0, 0.1], [0.2, 0.3, 0.4]])


@pytest.mark.parametrize(
    "before,after",
    [
        ('band_id="3"', 'band_id="2"'),
        ("10000", "0"),
        ("05.11", "03.00"),
        ("R10m", "R20m"),
        ("NODATA", "UNKNOWN"),
        ("<Product>", "<"),
    ],
)
def test_conversion_metadata_required(safe: Path, before: str, after: str) -> None:
    metadata = safe / "MTD_MSIL2A.xml"
    metadata.write_text(metadata.read_text().replace(before, after))
    with pytest.raises(ValueError):
        read_sentinel2_l2a(safe, "B04")


def test_image_and_band_must_match_grid(safe: Path) -> None:
    with pytest.raises(ValueError, match="band"):
        read_sentinel2_l2a(safe, "B10")
    Image.fromarray(np.zeros((2, 2), dtype=np.uint16)).save(next(safe.rglob("*.jp2")))
    with pytest.raises(InconsistentProduct, match="tile grid"):
        read_sentinel2_l2a(safe, "B04")


def test_native_window_without_time_or_centre(safe: Path) -> None:
    product = open_sentinel2_l2a(safe)
    (native,) = product.bands
    assert native.acquired_at is None and native.centre_nm is None
    assert native.tile == "L2A_TILE"
    red = product.read_band("B04", rows=slice(1, None), cols=slice(1, 3))
    assert red.metadata is native and native.grid.shape == (2, 3)
    assert red.grid.shape == (1, 2) and red.grid.crs == native.grid.crs
    assert red.grid.affine == (10, 0, 300010, 0, -10, 4900010)
    np.testing.assert_allclose(red.reflectance, [[-0.05, 1.3]])
    np.testing.assert_array_equal(red.valid, [[True, True]])
    left = product.read_band("B04", cols=slice(1))
    assert not left.valid.any() and np.isnan(left.reflectance).all()
    assert left.grid.shape == (2, 1)


@pytest.mark.parametrize("rows", [slice(-1, 1), slice(1, 1), slice(3), slice(None, None, 2)])
def test_invalid_window_rejected_before_decode(safe: Path, rows: slice) -> None:
    next(safe.rglob("*.jp2")).write_bytes(b"not an image")
    product = open_sentinel2_l2a(safe)
    with pytest.raises(ValueError, match="rows"):
        product.read_band("B04", rows=rows)
    with pytest.raises(ValueError, match="cols"):
        product.read_band("B04", cols=slice(2, 4))


def test_choose_tile_before_decoding(safe: Path) -> None:
    other = copytree(safe / "GRANULE/L2A_TILE", safe / "GRANULE/OTHER")
    next(other.rglob("*.jp2")).write_bytes(b"not an image")
    xml = safe / "MTD_MSIL2A.xml"
    xml.write_text(
        xml.read_text().replace(
            "</Product>",
            "<IMAGE_FILE>GRANULE/OTHER/IMG_DATA/R10m/TILE_B04_10m</IMAGE_FILE></Product>",
        )
    )
    product = open_sentinel2_l2a(safe)
    assert [meta.tile for meta in product.bands] == ["L2A_TILE", "OTHER"]
    with pytest.raises(AmbiguousSelection, match="tile"):
        product.read_band("B04")
    with pytest.raises(MissingCapability, match="UNKNOWN"):
        product.read_band("B04", tile="UNKNOWN")
    red = product.read_band("B04", tile="L2A_TILE", rows=slice(1), cols=slice(1, 3))
    assert red.metadata is not None and red.metadata.tile == "L2A_TILE"
    np.testing.assert_allclose(red.reflectance, [[0, 0.1]])


def test_partial_local_extraction(safe: Path) -> None:
    product = safe / "MTD_MSIL2A.xml"
    product.write_text(product.read_text().replace("TILE_B04_20m", "TILE_B05_20m"))
    inventory = open_sentinel2_l2a(safe)
    assert tuple(path.name for path in inventory.missing_images) == ("TILE_B05_20m.jp2",)
    assert read_sentinel2_l2a(safe, "B04").band == "B04"
    with pytest.raises(MissingCapability, match="B05"):
        read_sentinel2_l2a(safe, "B05")


def test_duplicate_native_selection_and_missing_file(safe: Path) -> None:
    product = safe / "MTD_MSIL2A.xml"
    product.write_text(product.read_text().replace("20m", "10m"))
    with pytest.raises(AmbiguousSelection):
        read_sentinel2_l2a(safe, "B04")
    next(safe.rglob("*.jp2")).unlink()
    with pytest.raises(MissingCapability, match="image"):
        open_sentinel2_l2a(safe)
