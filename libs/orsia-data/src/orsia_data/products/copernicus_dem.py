"""Read Copernicus DEM point elevations without converting their vertical datum."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL.TiffImagePlugin import TiffImageFile

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.sources.terrain import ElevationWindow
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_geometry.terrain import TerrainTile


@dataclass(frozen=True)
class CopernicusDEM:
    """Inspect native grid metadata before loading any elevations.

    Attributes:
        source_path: Local GeoTIFF. Keep the file unchanged until selection completes.
        grid: WGS84 point grid in degrees, north up.
        vertical_reference: Confirmed geoid, or None if absent and unconfirmed.
        nodata: Native missing value, if tagged.
    """

    source_path: Path
    grid: RasterGrid
    vertical_reference: Literal["EGM2008"] | None
    nodata: float | None

    def elevations(self, bbox: tuple[float, float, float, float]) -> ElevationWindow:
        """Read points in the closed WGS84 rectangle, clipping to the available grid.

        Args:
            bbox: West, south, east, north in degrees, without antimeridian wrapping.

        Returns:
            Native samples, including invalid samples marked by the mask and NaN.

        Raises:
            ValueError: Invalid geographic bounds.
            MissingCapability: The vertical reference is unknown or no point falls inside.
            OSError: Local read failed.
        """
        west, south, east, north = bbox
        if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
            raise ValueError("expected ordered WGS84 bounds in degrees")
        if self.vertical_reference is None:
            raise MissingCapability(
                "missing vertical reference: verify the source and supply vertical_reference"
            )
        dx, _, left, _, dy, top = self.grid.affine
        rows, columns = self.grid.shape
        x = left + (np.arange(columns, dtype=np.float64) + 0.5) * dx
        y = top + (np.arange(rows, dtype=np.float64) + 0.5) * dy
        c0, c1 = _span(x, west, east)
        r0, r1 = _span(y, south, north)
        grid = RasterGrid(
            self.grid.crs, (dx, 0, left + c0 * dx, 0, dy, top + r0 * dy), (r1 - r0, c1 - c0)
        )
        return ElevationWindow(_load_tile(self, grid, (c0, r0, c1, r1)), bbox)


def open_copernicus_dem(
    path: str | Path, *, vertical_reference: Literal["EGM2008"] | None = None
) -> CopernicusDEM:
    """Inspect a single-band float32 Copernicus GeoTIFF without loading pixel values.

    Args:
        path: Local full-resolution tile or extract.
        vertical_reference: Caller confirmation if the file lacks a vertical CRS.

    Returns:
        A source reporting any missing vertical reference before reading.

    Raises:
        InconsistentProduct: Unsupported raster, conflicting datum or malformed metadata.
        OSError: Local open failed.
    """
    path = Path(path).resolve()
    try:
        return _inspect_dem(path, vertical_reference)
    except (ValueError, SyntaxError, TypeError) as error:
        raise InconsistentProduct(f"{path}: {error}") from error


def _inspect_dem(path: Path, vertical_reference: Literal["EGM2008"] | None) -> CopernicusDEM:
    with TiffImageFile(path) as image:
        tags = image.tag_v2
        if image.mode != "F" or tags.get(274, 1) != 1 or 42112 in tags:
            raise ValueError("expected a north-up float32 DEM with no additional GDAL metadata")
        keys = _geokeys(tags.get(34735, ()))
        if vertical_reference not in (None, "EGM2008") or keys.get(4096) not in (None, 3855):
            raise ValueError("unsupported vertical reference: expected EGM2008")
        if keys.get(4099, 9001) != 9001:
            raise ValueError("expected DEM heights in metres")
        if 4096 in keys:
            vertical_reference = "EGM2008"
        nodata = float(np.float32(tags[42113])) if 42113 in tags else None
        return CopernicusDEM(path, _grid(image, keys), vertical_reference, nodata)


def read_copernicus_dem(
    path: str | Path, *, vertical_reference: Literal["EGM2008"] | None = None
) -> TerrainTile:
    """Read a local Copernicus GLO-30 or GLO-90 GeoTIFF at full resolution.

    Args:
        path: Single-band float32 PixelIsPoint tile or extract, in metres.
        vertical_reference: Confirm EGM2008 from product documentation if the file
            omits the vertical CRS. Cannot override a conflicting file declaration.

    Returns:
        Native elevations and validity. Convert to ellipsoidal heights before using
        these samples in ellipsoidal ray intersection.

    Raises:
        OSError: The local file cannot be opened or decoded.
        ValueError: Unsupported raster, grid or missing or conflicting vertical reference.
    """
    source = open_copernicus_dem(path, vertical_reference=vertical_reference)
    return _load_tile(source, source.grid, None)


def _span(axis: NDArray[np.float64], lo: float, hi: float) -> tuple[int, int]:
    indices = np.flatnonzero((lo <= axis) & (axis <= hi))
    if not indices.size:
        raise MissingCapability("no DEM point in the requested area")
    return int(indices[0]), int(indices[-1]) + 1


def _load_tile(
    source: CopernicusDEM, grid: RasterGrid, box: tuple[int, int, int, int] | None
) -> TerrainTile:
    if source.vertical_reference is None:
        raise MissingCapability(
            "missing vertical reference: verify the source and supply vertical_reference"
        )
    with TiffImageFile(source.source_path) as image:
        heights = np.array(image if box is None else image.crop(box))
    valid = np.isfinite(heights)
    if source.nodata is not None:
        valid &= heights != source.nodata
    heights[~valid] = np.nan
    return TerrainTile(heights, source.vertical_reference, grid, valid)


def _geokeys(directory: tuple[int, ...]) -> dict[int, int]:
    # GeoKeyDirectoryTag holds a four-short header, then four shorts per key.
    if (
        len(directory) < 4
        or directory[:3] not in ((1, 1, 0), (1, 1, 1))
        or len(directory) != 4 + 4 * directory[3]
    ):
        raise ValueError("missing or malformed GeoTIFF key directory")
    keys: dict[int, int] = {}
    for i in range(4, len(directory), 4):
        key, location, count, value = directory[i : i + 4]
        if key in (1024, 1025, 2048, 2054, 4096, 4099):
            if key in keys or location != 0 or count != 1:
                raise ValueError("expected unique inline GeoTIFF CRS codes")
            keys[key] = value
    return keys


def _grid(image: TiffImageFile, keys: dict[int, int]) -> RasterGrid:
    if (keys.get(1024), keys.get(1025), keys.get(2048), keys.get(2054, 9102)) != (2, 2, 4326, 9102):
        raise ValueError("expected WGS84 geographic PixelIsPoint grid in degrees")
    tags = image.tag_v2
    if 34264 in tags or 33550 not in tags or 33922 not in tags:
        raise ValueError("expected GeoTIFF pixel scale and tie point")
    dx, dy, dz = tags[33550]
    i, j, k, lon, lat, z = tags[33922]
    if not (dx > 0 and dy > 0 and dz == k == z == 0):
        raise ValueError("unsupported GeoTIFF scale or tie point")
    # Tie points locate sample centres, whereas RasterGrid maps pixel corners.
    left = lon - (i + 0.5) * dx
    top = lat + (j + 0.5) * dy
    return RasterGrid("EPSG:4326", (dx, 0, left, 0, -dy, top), (image.height, image.width))
