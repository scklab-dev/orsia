"""Read native surface reflectance from an extracted Sentinel-2 L2A SAFE product."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from operator import index
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.sources.reflectance import (
    BandMetadata,
    SurfaceReflectanceBand,
    snapshot_response,
)
from orsia_foundations.bands import BandResponse
from orsia_geometry.remap.grids.affine import RasterGrid

# Zero-based metadata band IDs and native pixel spacing in metres. B10 has no BOA band.
_BANDS = {
    "B01": (0, 60),
    "B02": (1, 10),
    "B03": (2, 10),
    "B04": (3, 10),
    "B05": (4, 20),
    "B06": (5, 20),
    "B07": (6, 20),
    "B08": (7, 10),
    "B8A": (8, 20),
    "B09": (9, 60),
    "B11": (11, 20),
    "B12": (12, 20),
}


@dataclass(frozen=True)
class _NativeImage:
    metadata: BandMetadata
    spectral_response: BandResponse[np.float32] | BandResponse[np.float64] | None
    path: Path
    offset: int
    divisor: int


@dataclass(frozen=True)
class Sentinel2L2A:
    """Offline inventory of native bottom-of-atmosphere bands in one SAFE product.

    Attributes:
        bands: Local band metadata in product order, including absent fields as None.
        missing_images: Referenced native images absent from the local extraction.
    """

    _images: tuple[_NativeImage, ...]
    missing_images: tuple[Path, ...]

    @property
    def bands(self) -> tuple[BandMetadata, ...]:
        """Return the metadata for each available native image in product order."""
        return tuple(image.metadata for image in self._images)

    def read_band(
        self,
        band: str,
        *,
        tile: str | None = None,
        rows: slice = slice(None),
        cols: slice = slice(None),
    ) -> SurfaceReflectanceBand:
        """Read one native band or a rectangular window within it.

        Keep the files unchanged after opening the product. The JPEG 2000 decoder
        can load the entire selected image even for a small window.

        Args:
            band: MSI identifier as listed in `bands`.
            tile: Granule directory name from the inventory. Omit for a unique band.
            rows: Zero-based rows from the top, stop excluded. Defaults to all rows.
            cols: Zero-based columns from the left, stop excluded. Defaults to all columns.

        Returns:
            Dimensionless float32 reflectances, validity mask, window grid and
            original metadata, with the spectral response if supplied at opening.
            Missing and saturated cells contain NaN. The reader does not screen
            clouds, clip values or resample pixels.

        Raises:
            MissingCapability: No local native image matches the band and tile.
            AmbiguousSelection: Multiple native images match.
            ValueError: A slice is empty, out of bounds, negative or has a nonunit step.
            InconsistentProduct: Incompatible metadata or image coding.
            OSError: Local access or decoding fails.
        """
        matches = [
            image
            for image in self._images
            if image.metadata.band == band and (tile is None or image.metadata.tile == tile)
        ]
        if not matches:
            raise MissingCapability(f"no local native image for band {band!r}, tile {tile!r}")
        if len(matches) > 1:
            if tile is None and len({image.metadata.tile for image in matches}) > 1:
                raise AmbiguousSelection(
                    f"multiple tiles for {band}; specify tile from product.bands"
                )
            raise AmbiguousSelection(
                f"duplicate native images for {band} in tile {matches[0].metadata.tile}"
            )
        return _decode(matches[0], rows, cols)


def open_sentinel2_l2a(
    path: str | Path,
    *,
    responses: Mapping[str, BandResponse[np.float32] | BandResponse[np.float64]] | None = None,
) -> Sentinel2L2A:
    """Inspect an extracted compact SAFE directory without decoding image pixels.

    Args:
        path: Local product root, processing baseline 05.11.
        responses: Optional physical responses by MSI identifier. The reader snapshots
            each supplied response on its vacuum wavelength grid in nm.

    Returns:
        An offline inventory with a `read_band` method for local native images.

    Raises:
        MissingCapability: Unsupported product, absent native band or required file.
        InconsistentProduct: Incompatible conversion metadata, grid or acquisition data.
        OSError: A local file cannot be accessed.
    """
    root = Path(path).resolve()
    try:
        product = _metadata(root / "MTD_MSIL2A.xml")
        if (
            _text(product, "PRODUCT_TYPE") != "S2MSI2A"
            or _text(product, "PROCESSING_BASELINE") != "05.11"
        ):
            raise MissingCapability("expected Sentinel-2 L2A processing baseline 05.11")
        divisor = int(_text(product, "BOA_QUANTIFICATION_VALUE[@unit='none']"))
        nodata = int(
            _text(product, "Special_Values[SPECIAL_VALUE_TEXT='NODATA']/SPECIAL_VALUE_INDEX")
        )
        saturated = int(
            _text(product, "Special_Values[SPECIAL_VALUE_TEXT='SATURATED']/SPECIAL_VALUE_INDEX")
        )
        if not 0 < divisor <= 65535 or (nodata, saturated) != (0, 65535):
            raise InconsistentProduct("invalid quantification or special codes")
        images = []
        missing = []
        tiles: dict[Path, ET.Element] = {}
        for band, image in _native_paths(product):
            if not (root / image).is_file():
                missing.append(root / image)
                continue
            tile_file = root / image.parents[2] / "MTD_TL.xml"
            if tile_file not in tiles:
                tiles[tile_file] = _metadata(tile_file)
            response = responses.get(band) if responses is not None else None
            images.append(
                _native_image(product, tiles[tile_file], root / image, band, divisor, response)
            )
        if not images:
            raise MissingCapability("no native reflectance image in the local extraction")
        return Sentinel2L2A(tuple(images), tuple(missing))
    except MissingCapability, InconsistentProduct:
        raise
    except FileNotFoundError as exc:
        raise MissingCapability(f"missing SAFE metadata file: {exc.filename}") from exc
    except ValueError as exc:
        raise InconsistentProduct(f"invalid Sentinel-2 metadata: {exc}") from exc


def read_sentinel2_l2a(path: str | Path, band: str) -> SurfaceReflectanceBand:
    """Read one complete native tile, without cloud screening or clipping.

    Args:
        path: Extracted compact SAFE directory, processing baseline 05.11.
        band: MSI identifier B01 through B09, B8A, B11 or B12.

    Returns:
        Float32 dimensionless reflectances with NaN at no-data or saturated cells.

    Raises:
        MissingCapability: No matching image or unsupported product.
        AmbiguousSelection: More than one matching native image.
        InconsistentProduct: Incompatible metadata or image coding.
        OSError: Local access or decoding fails.
    """
    return open_sentinel2_l2a(path).read_band(band)


def _limits(axis: str, selection: slice, size: int) -> tuple[int, int]:
    # slice.indices would silently truncate a window that extends past the tile.
    start = 0 if selection.start is None else index(selection.start)
    stop = size if selection.stop is None else index(selection.stop)
    if selection.step is not None and index(selection.step) != 1:
        raise ValueError(f"{axis} must have step 1")
    if not 0 <= start < stop <= size:
        raise ValueError(f"{axis} must satisfy 0 <= start < stop <= {size}")
    return start, stop


def _decode(image: _NativeImage, rows: slice, cols: slice) -> SurfaceReflectanceBand:
    meta = image.metadata
    native = meta.grid
    r0, r1 = _limits("rows", rows, native.shape[0])
    c0, c1 = _limits("cols", cols, native.shape[1])
    dx, _, x, _, dy, y = native.affine
    grid = RasterGrid(native.crs, (dx, 0, x + c0 * dx, 0, dy, y + r0 * dy), (r1 - r0, c1 - c0))
    codes = _read_codes(image.path, native, (c0, r0, c1, r1))
    valid = (codes != 0) & (codes != 65535)
    reflectance = np.full(grid.shape, np.nan, dtype=np.float32)
    np.add(codes, image.offset, out=reflectance, dtype=np.float32, where=valid)
    reflectance /= image.divisor
    return SurfaceReflectanceBand(reflectance, valid, grid, image.spectral_response, meta)


def _native_image(
    product: ET.Element,
    tile: ET.Element,
    image: Path,
    band: str,
    divisor: int,
    response: BandResponse[np.float32] | BandResponse[np.float64] | None,
) -> _NativeImage:
    band_id, spacing = _BANDS[band]
    offset = int(_text(product, f"BOA_ADD_OFFSET[@band_id='{band_id}']"))
    if not -65535 <= offset <= 65535:
        raise InconsistentProduct("invalid Sentinel-2 band offset")
    when = _optional(tile, "SENSING_TIME")
    cloud = _optional(tile, "CLOUDY_PIXEL_PERCENTAGE")
    key = f"Spectral_Information[@bandId='{band_id}']/Wavelength/CENTRAL"
    centre = _optional(product, key)
    if centre is not None and product.find(f".//{key}[@unit='nm']") is None:
        raise InconsistentProduct("expected central wavelength in nm")
    metadata = BandMetadata(
        band,
        _tile_grid(tile, spacing),
        datetime.fromisoformat(when) if when is not None else None,
        float(centre) if centre is not None else None,
        "NODATA=0 and SATURATED=65535 excluded; no cloud screening",
        _angles(tile, "Mean_Sun_Angle"),
        _angles(tile, f"Mean_Viewing_Incidence_Angle[@bandId='{band_id}']"),
        float(cloud) if cloud is not None else None,
        tile=image.parents[2].name,
    )
    retained = snapshot_response(response) if response is not None else None
    return _NativeImage(metadata, retained, image, offset, divisor)


def _angles(tile: ET.Element, key: str) -> tuple[float, float] | None:
    if tile.find(f".//{key}") is None:
        return None
    return (
        float(_text(tile, f"{key}/ZENITH_ANGLE[@unit='deg']")),
        float(_text(tile, f"{key}/AZIMUTH_ANGLE[@unit='deg']")),
    )


def _optional(root: ET.Element, key: str) -> str | None:
    return None if root.find(f".//{key}") is None else _text(root, key)


def _metadata(path: Path) -> ET.Element:
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise InconsistentProduct(f"invalid Sentinel-2 metadata: {path}") from exc


def _text(root: ET.Element, key: str) -> str:
    nodes = root.findall(f".//{key}")
    if len(nodes) != 1 or not nodes[0].text:
        raise InconsistentProduct(f"expected one Sentinel-2 metadata value for {key}")
    return nodes[0].text.strip()


def _native_paths(product: ET.Element) -> list[tuple[str, Path]]:
    pattern = r"GRANULE/[\w-]+/IMG_DATA/R(10|20|60)m/\w+_(B\w\w)_\1m"
    paths = []
    for node in product.iter("IMAGE_FILE"):
        match = re.fullmatch(pattern, (node.text or "").strip())
        if match and (band := match[2]) in _BANDS and int(match[1]) == _BANDS[band][1]:
            paths.append((band, Path(match[0] + ".jp2")))
    return paths


def _tile_grid(tile: ET.Element, spacing: int) -> RasterGrid:
    crs = _text(tile, "HORIZONTAL_CS_CODE")
    size = f"Size[@resolution='{spacing}']"
    shape = (int(_text(tile, f"{size}/NROWS")), int(_text(tile, f"{size}/NCOLS")))
    x, y, dx, dy = (
        float(_text(tile, f"Geoposition[@resolution='{spacing}']/{name}"))
        for name in ("ULX", "ULY", "XDIM", "YDIM")
    )
    if not re.fullmatch(r"EPSG:32[67](0[1-9]|[1-5]\d|60)", crs) or (dx, dy) != (spacing, -spacing):
        raise InconsistentProduct("expected a north-up native WGS84 UTM grid")
    return RasterGrid(crs, (dx, 0, x, 0, dy, y), shape)


def _read_codes(
    path: Path, grid: RasterGrid, box: tuple[int, int, int, int]
) -> np.ndarray[tuple[int, int], np.dtype[np.uint16]]:
    with path.open("rb") as stream:
        # Compact SAFE JP2: signature, file type and JP2 header, starting with ihdr.
        header = stream.read(59)
        if len(header) != 59 or header[44:48] != b"ihdr" or header[58] not in (14, 15):
            raise InconsistentProduct("expected unsigned 15- or 16-bit compact SAFE JP2")
        with Image.open(stream, formats=("JPEG2000",)) as image:
            if image.mode != "I;16" or image.size != grid.shape[::-1]:
                raise InconsistentProduct("Sentinel-2 image does not match the tile grid")
            window = image if box == (0, 0, *image.size) else image.crop(box)
            codes = np.array(window, dtype=np.uint16)
            # Pillow left-aligns 15-bit unsigned samples in 16 bits. Restore the DN.
            codes >>= 15 - header[58]
            return codes
