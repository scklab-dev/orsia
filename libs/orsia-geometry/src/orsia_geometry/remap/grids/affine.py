"""Describe an affine raster grid and convert positions between its CRS and WGS84."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import degrees, floor, isfinite, tau
from operator import index

import numpy as np
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError

__all__ = ["RasterGrid", "raster_cell_indexer"]

# pyproj exposes PROJ's diagnostic text, not its error code. Only identified
# coordinate-local errors may become pixel status; unknown errors stop remapping.
_LOCAL_TRANSFORM_ERRORS = {
    "transform error: Invalid coordinate",
    "transform error: Point outside of projection domain",
    "transform error: Coordinate to transform falls outside grid",
    "transform error: Coordinate to transform falls into a grid cell that evaluates to nodata",
    "transform error: Iterative method fails to converge on coordinate to transform",
}


@dataclass(frozen=True, slots=True)
class RasterGrid:
    """Two-dimensional projected or geographic grid in (row, column) order.

    `crs` is a horizontal CRS definition (e.g. `"EPSG:32631"`). The six affine
    coefficients `(a, b, c, d, e, f)` map pixel *corners* to CRS coordinates:
    `x = a * column + b * row + c`, `y = d * column + e * row + f`.
    Integer indices address the upper-left corner of a pixel in the array;
    add 0.5 to both indices for its centre. CRS coordinates use x/y order
    (longitude/latitude for a geographic CRS) in the CRS's own units.
    `shape` gives positive (row, column) counts. Rotation and shear are allowed.
    """

    crs: str
    affine: tuple[float, float, float, float, float, float]
    shape: tuple[int, int]
    _source_crs: CRS = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        a, b, c, d, e, f = self.affine
        determinant = a * e - b * d
        if not (all(map(isfinite, self.affine)) and isfinite(determinant) and determinant != 0):
            raise ValueError("raster affine must be finite and nonsingular")
        rows, columns = map(index, self.shape)
        if rows < 1 or columns < 1:
            raise ValueError("raster shape must have positive row and column counts")
        try:
            source = CRS.from_user_input(self.crs)
        except ProjError as exc:
            raise ValueError(f"invalid raster CRS {self.crs!r}: {exc}") from exc
        if not (source.is_projected or source.is_geographic) or len(source.axis_info) != 2:
            raise ValueError("raster CRS must be two-dimensional and horizontal")
        object.__setattr__(self, "shape", (rows, columns))
        object.__setattr__(self, "affine", (a, b, c, d, e, f))
        object.__setattr__(self, "_source_crs", source)


def raster_cell_indexer(grid: RasterGrid) -> Callable[[float, float], tuple[int, int] | None]:
    """Prepare repeated containing-cell queries on an affine raster `grid`.

    Returns:
        A function of WGS84 latitude and longitude in radians. It gives `(row, column)`
        or None for a position outside the raster or transform domain. Each cell has
        half-open index bounds `[i, i + 1)` on both axes. No interpolation is applied.
        A geographic grid keeps the transformed longitude if already in bounds.
        Otherwise, it tries equivalent longitudes in the grid's native angular units.
    Raises:
        ValueError: The CRS operation cannot be constructed, or a call fails for a
            reason other than the queried position being outside its domain.
    """
    transformer = _prepare_transform("EPSG:4326", grid._source_crs)
    geographic = grid._source_crs.is_geographic
    rows, columns = grid.shape

    def locate(latitude_rad: float, longitude_rad: float) -> tuple[int, int] | None:
        if not (isfinite(latitude_rad) and isfinite(longitude_rad)):
            return None
        try:
            x, y = _transform_one(
                transformer,
                degrees(longitude_rad),
                degrees(latitude_rad),
                retry_longitude=geographic,
            )
        except ProjError as exc:
            if _is_local_transform_error(exc):
                return None
            raise ValueError(f"cannot transform WGS84 coordinates to {grid.crs!r}: {exc}") from exc
        row, column = _pixel_rc(grid, x, y)
        if 0 <= row < rows and 0 <= column < columns:
            return floor(row), floor(column)
        if not (geographic and isfinite(x) and isfinite(y)):
            return None
        native_x = _native_longitudes(
            grid, np.array([x], dtype=np.float64), np.array([y], dtype=np.float64)
        )
        row, column = _pixel_rc(grid, float(native_x[0]), y)
        if 0 <= row < rows and 0 <= column < columns:
            return floor(row), floor(column)
        return None

    return locate


def _pixel_rc[T: (float, NDArray[np.float64])](grid: RasterGrid, x: T, y: T) -> tuple[T, T]:
    a, b, c, d, e, f = grid.affine
    determinant = a * e - b * d
    x, y = x - c, y - f
    return (a * y - d * x) / determinant, (e * x - b * y) / determinant


def _native_longitudes(
    grid: RasterGrid, x: NDArray[np.float64], y: NDArray[np.float64]
) -> NDArray[np.float64]:
    def inside(longitude: NDArray[np.float64], latitude: NDArray[np.float64]) -> NDArray[np.bool_]:
        r, c = _pixel_rc(grid, longitude, latitude)
        return (0 <= r) & (r < grid.shape[0]) & (0 <= c) & (c < grid.shape[1])

    change = np.isfinite(x) & np.isfinite(y)
    change[change] = ~inside(x[change], y[change])
    if not change.any():
        return x
    axis = next(axis for axis in grid._source_crs.axis_info if axis.direction in ("east", "west"))
    period = tau / axis.unit_conversion_factor
    raw, latitude = x[change], y[change]
    mid = _longitude_slice_midpoint(grid, latitude)
    # One of the equivalent positions on either side of the midpoint must be
    # in the slice if any equivalent position is. On ties prefer the lesser x.
    turn = np.floor((mid - raw) / period)
    left = raw + period * turn
    right = raw + period * (turn + 1)
    left_inside, right_inside = inside(left, latitude), inside(right, latitude)
    use_right = (right_inside & ~left_inside) | (
        (right_inside == left_inside) & (right - mid < mid - left)
    )
    shifted = x.copy()
    shifted[change] = np.where(use_right, right, left)
    return shifted


def _longitude_slice_midpoint(grid: RasterGrid, y: NDArray[np.float64]) -> NDArray[np.float64]:
    a, b, c, d, e, f = grid.affine
    determinant = a * e - b * d
    rows, columns = grid.shape
    dy = y - f
    lower = np.full(y.shape, -np.inf, dtype=np.float64)
    upper = np.full(y.shape, np.inf, dtype=np.float64)
    has_slice = np.ones(y.shape, dtype=np.bool_)
    # Express each affine index bound as a bound on (x - c) at fixed y.
    for intercept, slope, size in ((a * dy, -d, rows), (-b * dy, e, columns)):
        if slope == 0:
            idx = intercept / determinant
            has_slice &= (idx >= 0) & (idx < size)
            continue
        end_a = -intercept / slope
        end_b = (size * determinant - intercept) / slope
        lower = np.maximum(lower, np.minimum(end_a, end_b))
        upper = np.minimum(upper, np.maximum(end_a, end_b))
    centre = (a * columns + b * rows) / 2
    return c + np.where(has_slice & (lower <= upper), lower / 2 + upper / 2, centre)


def prepare_wgs84_transform(grid: RasterGrid) -> Transformer:
    """Prepare the WGS84 transformation for one resampling call.

    Returns:
        The best operation for the grid CRS in x/y order, without ballpark fallback.
    Raises:
        ValueError: PROJ cannot construct the operation to WGS84.
    """
    return _prepare_transform(grid._source_crs, "EPSG:4326")


def raster_centres_xy(grid: RasterGrid, flat: NDArray[np.intp]) -> NDArray[np.float64]:
    """Locate raster centres for flat C-order pixel indices.

    Returns:
        Float64 positions `(N, 2)` in grid CRS x/y order.
    """
    a, b, c, d, e, f = grid.affine
    row, column = np.divmod(flat, grid.shape[1])
    r, s = row + 0.5, column + 0.5
    return np.column_stack((a * s + b * r + c, d * s + e * r + f))


def project_wgs84_centres(
    grid: RasterGrid, lat: NDArray[np.float64], lon: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Project finite one-dimensional WGS84 angles in radians to the grid CRS.

    Returns:
        Float64 positions `(N, 2)` in grid CRS x/y order. Coordinate-local failures
        give a pair of NaNs. Geographic grids use the same longitude branch rule
        as the cell lookup. Positions outside the grid remain available for interpolation.
    Raises:
        ValueError: PROJ cannot construct or apply the best transformation for a
            reason other than a coordinate-local error.
    """
    transformer = _prepare_transform("EPSG:4326", grid._source_crs)
    if grid._source_crs.is_projected:
        # Preserve simple in-range angles, including either representation of 180°.
        lon = lon.copy()
        wrap = np.abs(lon) > np.pi
        lon[wrap] = (lon[wrap] + np.pi) % (2 * np.pi) - np.pi
    geographic = grid._source_crs.is_geographic
    x, y = _transform_xy(
        transformer,
        np.rad2deg(lon),
        np.rad2deg(lat),
        f"WGS84 to {grid.crs!r}",
        retry_longitude=geographic,
    )
    if geographic:
        x = _native_longitudes(grid, x, y)
    xy = np.column_stack((x, y))
    xy[~np.isfinite(xy).all(axis=1)] = np.nan
    return xy


def wgs84_centres(
    grid: RasterGrid, transformer: Transformer, flat: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Convert flat C-order pixel indices with the transformer prepared for `grid`.

    Returns:
        WGS84 latitude and longitude in radians and the Boolean conversion mask.
    Raises:
        ValueError: PROJ reports a failure other than a coordinate-local error.
    """
    x, y = raster_centres_xy(grid, flat).T
    lon, lat = _transform_xy(transformer, x, y, f"{grid.crs!r} to WGS84")
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(lon) & np.isfinite(lat)
    return np.deg2rad(lat), np.deg2rad(lon), valid


def _prepare_transform(source: CRS | str, target: CRS | str) -> Transformer:
    try:
        return Transformer.from_crs(
            source, target, always_xy=True, allow_ballpark=False, only_best=True
        )
    except ProjError as exc:
        raise ValueError(f"cannot construct raster CRS transformation: {exc}") from exc


def _transform_xy(
    transformer: Transformer,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    direction: str,
    *,
    retry_longitude: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        tx, ty = transformer.transform(x.tolist(), y.tolist(), errcheck=False)
    except ProjError as exc:
        raise ValueError(f"cannot transform raster coordinates {direction}: {exc}") from exc
    out_x = np.asarray(tx, dtype=np.float64)
    out_y = np.asarray(ty, dtype=np.float64)
    finite_centres = np.isfinite(x) & np.isfinite(y)
    # A batch error can mask the cause of an earlier coordinate failure.
    # Diagnose unsuccessful finite centres individually, preserving the valid ones.
    failed = finite_centres & ~(np.isfinite(out_x) & np.isfinite(out_y))
    for i in np.flatnonzero(failed):
        try:
            out_x[i], out_y[i] = _transform_one(
                transformer, float(x[i]), float(y[i]), retry_longitude=retry_longitude
            )
        except ProjError as exc:
            if not _is_local_transform_error(exc):
                raise ValueError(f"cannot transform raster coordinates {direction}: {exc}") from exc
    return out_x, out_y


def _transform_one(
    transformer: Transformer, x: float, y: float, *, retry_longitude: bool
) -> tuple[float, float]:
    try:
        return transformer.transform(x, y, errcheck=True)
    except ProjError as error:
        # Some datum operations reject longitudes several turns from Greenwich.
        # Try the original branch first, and normalize WGS84 degrees only on a local failure.
        if retry_longitude and abs(x) > 180 and _is_local_transform_error(error):
            return transformer.transform((x + 180) % 360 - 180, y, errcheck=True)
        raise


def _is_local_transform_error(error: ProjError) -> bool:
    return str(error).partition(": (Internal Proj Error:")[0] in _LOCAL_TRANSFORM_ERRORS
