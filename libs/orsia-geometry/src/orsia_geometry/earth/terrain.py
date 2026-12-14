"""Interpolate a loaded WGS84 elevation grid and bound its first ray contact."""

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from orsia_geometry.earth.ellipsoid import WGS84_SEMIMAJOR_AXIS_M
from orsia_geometry.earth.geodetic import from_geocentric

if TYPE_CHECKING:
    from scipy.interpolate import RectBivariateSpline

__all__ = ["ElevationGrid", "TerrainSurface"]

# Float64 guard margins for ordinary terrestrial/orbital distances, not physical accuracies.
_PI = np.float64(np.pi)
_HEIGHT_PAD_M = np.float64(1e-6)
_ANGLE_PAD_RAD = np.float64(2e-12)
CONTACT_TOLERANCE_M = np.float64(0.01)
_LEAF_WIDTH_M = CONTACT_TOLERANCE_M / 128
_MIN_RADIUS_M = np.float64(6e6)
_MAX_RAY_RADIUS_M = np.float64(1e9)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ElevationGrid:
    """Own terrain samples on rectangular WGS84 angular axes.

    Attributes:
        latitudes_rad: Increasing nonpolar geodetic node latitudes, radians.
        longitudes_rad: Increasing unwrapped node longitudes, radians, spanning less than 2 pi.
        heights_m: Ellipsoidal node elevations in (latitude, longitude) order, metres;
            NaN denotes nodata. Arrays are immutable float64 snapshots.
        height_ceiling_m: Caller-attested upper bound in ellipsoidal metres on all
            terrain that a ray might encounter, including outside the grid and at nodata.
    """

    latitudes_rad: NDArray[np.float64]
    longitudes_rad: NDArray[np.float64]
    heights_m: NDArray[np.float64]
    height_ceiling_m: np.float64

    def __init__(
        self,
        latitudes_rad: NDArray[np.float32] | NDArray[np.float64],
        longitudes_rad: NDArray[np.float32] | NDArray[np.float64],
        heights_m: NDArray[np.float32] | NDArray[np.float64],
        *,
        height_ceiling_m: float | np.float64,
    ) -> None:
        """Snapshot already loaded, datum-aligned terrain samples.

        Args:
            latitudes_rad: At least two increasing latitudes, strictly within (-pi/2, pi/2).
            longitudes_rad: At least two increasing longitudes, first in [-pi, pi).
            heights_m: Node heights in metres, shape (latitude, longitude). Convert any
                source nodata sentinel to NaN and any orthometric heights to ellipsoidal
                heights before construction. At least one node must contain a height.
            height_ceiling_m: Terrain ceiling throughout the sight-path region, including
                nodata or unsupplied terrain. Supply independent justification before use.

        Raises:
            ValueError: Axes, heights or ceiling are invalid. Heights and ceiling must lie
                within +/-100 km, and no known height may exceed the ceiling.
        """
        latitudes = _axis(latitudes_rad)
        longitudes = _axis(longitudes_rad)
        if max(abs(latitudes[0]), abs(latitudes[-1])) >= _PI / 2:
            raise ValueError("grid latitudes must be strictly between the poles")
        if not (-_PI <= longitudes[0] < _PI and longitudes[-1] - longitudes[0] < 2 * _PI):
            raise ValueError("grid longitudes must start in [-pi, pi) and span less than 2 pi")
        heights = _snapshot(heights_m)
        if heights.shape != (latitudes.size, longitudes.size):
            raise ValueError("heights must match (latitude, longitude) shape")
        known = heights[~np.isnan(heights)]
        if not known.size or not np.all(np.abs(known) <= 1e5):
            raise ValueError("grid needs known heights within +/-100 km, or NaN for nodata")
        ceiling = np.float64(height_ceiling_m)
        if not known.max() <= ceiling <= 100_000:
            raise ValueError("terrain ceiling must cover every known height and be <= 100 km")
        object.__setattr__(self, "latitudes_rad", latitudes)
        object.__setattr__(self, "longitudes_rad", longitudes)
        object.__setattr__(self, "heights_m", heights)
        object.__setattr__(self, "height_ceiling_m", ceiling)

    def heights_at(
        self,
        latitudes_rad: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
        longitudes_rad: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
        *,
        method: Literal["linear", "quadratic", "cubic"] = "linear",
    ) -> NDArray[np.float64]:
        """Sample terrain at broadcast WGS84 coordinates without extrapolation.

        Args:
            latitudes_rad: Geodetic latitudes in radians within [-pi/2, pi/2].
            longitudes_rad: Finite longitudes in radians, reduced to the grid chart.
            method: Bilinear interpolation ("linear") or a tensor-product spline of degree two
                ("quadratic") or three ("cubic") on each axis.

        Returns:
            Float64 ellipsoidal heights in metres with the broadcast shape. Exact nodes on the
            chart return their stored values, including NaN for nodata. Outside the grid the
            result is NaN. For other linear queries, select the higher-index cell at an internal
            grid line and the final cell at a final boundary. A nodata corner yields NaN.

        Raises:
            ValueError: Angles are invalid or do not broadcast together, or the method is unknown.
                Quadratic needs three nodes per axis and cubic needs four. Off-node spline
                sampling within the grid requires a complete grid and a finite fit.
        """
        if method not in ("linear", "quadratic", "cubic"):
            raise ValueError("height interpolation method must be 'linear', 'quadratic' or 'cubic'")
        degree = None if method == "linear" else _spline_degree(self, method)
        lat, lon = np.broadcast_arrays(
            np.asarray(latitudes_rad, dtype=np.float64),
            np.asarray(longitudes_rad, dtype=np.float64),
        )
        validate_coordinates(lat, lon)
        lon, inside = _grid_support(self, lat, lon)
        y, x = lat[inside], lon[inside]
        iy = self.latitudes_rad.searchsorted(y)
        ix = self.longitudes_rad.searchsorted(x)
        exact = (y == self.latitudes_rad[iy]) & (x == self.longitudes_rad[ix])
        values = self.heights_m[iy, ix]
        off_node = ~exact
        if off_node.any():
            if degree is None:
                values[off_node] = _bilinear_heights(self, y[off_node], x[off_node])
            else:
                values[off_node] = _fit_spline(self, degree).ev(y[off_node], x[off_node])
        heights = np.full(lat.shape, np.nan, dtype=np.float64)
        heights[inside] = values
        return heights


@dataclass(frozen=True, slots=True, eq=False)
class _SplineFit:
    spline: RectBivariateSpline
    knots: tuple[NDArray[np.float64], NDArray[np.float64]]
    slopes: tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True, slots=True, eq=False, init=False)
class TerrainSurface:
    """Prepare a reusable WGS84 terrain surface for ray contacts and visibility.

    Attributes:
        grid: Shared immutable elevation grid. Ray operations do not extrapolate.
        interpolation: "bilinear", "quadratic", or "cubic".
        height_ceiling_m: Conservative ellipsoidal ceiling in metres. It covers the
            grid's caller-attested ceiling and any overshoot of the interpolant.
    """

    grid: ElevationGrid
    interpolation: Literal["bilinear", "quadratic", "cubic"]
    height_ceiling_m: np.float64
    _spline_fit: _SplineFit | None

    def __init__(
        self,
        grid: ElevationGrid,
        *,
        interpolation: Literal["bilinear", "quadratic", "cubic"] = "bilinear",
    ) -> None:
        """Bind a loaded grid and interpolation method without copying the grid.

        Args:
            grid: Terrain samples in geodetic radians and ellipsoidal metres.
            interpolation: "bilinear" requires four known corners per evaluated cell.
                "quadratic" and "cubic" prepare the same spline as `grid.heights_at` with the
                corresponding method.

        Raises:
            ValueError: Unknown interpolation method. A spline requires at least three nodes
                per axis for quadratic or four for cubic, a grid without nodata, and a fit
                bounded within +/-100 km with finite angular derivatives.
        """
        if interpolation == "bilinear":
            fit, ceiling = None, grid.height_ceiling_m
        elif interpolation in ("quadratic", "cubic"):
            fit, ceiling = _prepare_spline_surface(grid, _spline_degree(grid, interpolation))
        else:
            raise ValueError("terrain interpolation must be 'bilinear', 'quadratic' or 'cubic'")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "interpolation", interpolation)
        object.__setattr__(self, "height_ceiling_m", ceiling)
        object.__setattr__(self, "_spline_fit", fit)


def validate_coordinates(latitude: NDArray[np.float64], longitude: NDArray[np.float64]) -> None:
    """Check geodetic angles in radians.

    Raises:
        ValueError: An angle is nonfinite or latitude is outside [-pi/2, pi/2].
    """
    if not np.all(np.abs(latitude) <= _PI / 2) or not np.isfinite(longitude).all():
        raise ValueError("ground coordinates must be finite with latitude in [-pi/2, pi/2]")


def surface_heights(
    surface: TerrainSurface,
    latitude: NDArray[np.float64],
    longitude: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate the geolocation surface, requiring full support even at nodes.

    Args:
        surface: Prepared WGS84 terrain surface.
        latitude: Validated geodetic latitudes in radians.
        longitude: Validated longitudes in radians, broadcast to the same shape as latitude.

    Returns:
        Ellipsoidal heights in metres with the input shape. Unsupported cells and coordinates
        outside the grid return NaN.
    """
    longitude, inside = _grid_support(surface.grid, latitude, longitude)
    heights = np.full(latitude.shape, np.nan, dtype=np.float64)
    y, x = latitude[inside], longitude[inside]
    fit = surface._spline_fit
    heights[inside] = _bilinear_heights(surface.grid, y, x) if fit is None else fit.spline.ev(y, x)
    return heights


class TerrainContactStatus(IntEnum):
    """Interpret the int8 status of each first-contact search."""

    OK = 0
    MISS = 1
    INDETERMINATE = 2


def terrain_contacts(
    surface: TerrainSurface,
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    *,
    targets: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    """Find first-contact brackets for validated unit ITRF rays in bounded batches.

    An optional target range per ray terminates the search at a known point on the
    DEM.

    Returns:
        An int8 `TerrainContactStatus` per ray and (near, far) brackets in metres.
        Brackets have width at most 1 cm and are NaN for noncontacts.
    """
    status = np.full(len(origins), TerrainContactStatus.INDETERMINATE, dtype=np.int8)
    brackets = np.full((len(origins), 2), np.nan, dtype=np.float64)
    for start in range(0, len(origins), 8192):
        batch = slice(start, start + 8192)
        _contact_batch(
            surface,
            origins[batch],
            directions[batch],
            None if targets is None else targets[batch],
            status[batch],
            brackets[batch],
        )
    return status, brackets


def _contact_batch(
    surface: TerrainSurface,
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64] | None,
    status: NDArray[np.int8],
    brackets: NDArray[np.float64],
) -> None:
    radius = np.linalg.norm(origins, axis=-1)
    eligible = np.flatnonzero((_MIN_RADIUS_M <= radius) & (radius <= _MAX_RAY_RADIUS_M))
    height = from_geocentric(origins[eligible])[:, 2]
    eligible = eligible[height > surface.height_ceiling_m + _HEIGHT_PAD_M]
    left, right = _search_intervals(
        surface,
        origins[eligible],
        directions[eligible],
        None if targets is None else targets[eligible],
    )
    intersects = left <= right
    status[eligible[~intersects]] = TerrainContactStatus.MISS
    active = eligible[intersects]
    if not active.size:
        return
    # Far intervals need only store an end: the preceding near interval's end is
    # their start. The maximum initial width is < 2.1e9 m; 46 halvings suffice.
    far_ends = np.empty((46, len(origins)), dtype=np.float64)
    depth = np.zeros(len(origins), dtype=np.intp)
    start = np.full(len(origins), np.nan, dtype=np.float64)
    end = np.full_like(start, np.nan)
    pending = np.full_like(start, np.nan)
    start[active], end[active] = left[intersects], right[intersects]
    for _ in range(16384):
        active = active[~(start[active] - pending[active] > CONTACT_TOLERANCE_M)]
        if not active.size:
            break
        lo, hi = start[active], end[active]
        low, _ = _clearance_bounds(surface, origins[active], directions[active], lo, hi)
        clear = low > 0
        split = ~clear & (hi - lo > _LEAF_WIDTH_M)
        subdivide = active[split]
        far_ends[depth[subdivide], subdivide] = hi[split]
        depth[subdivide] += 1
        end[subdivide] = (lo[split] + hi[split]) / 2
        leaves = active[~clear & ~split & ~np.isnan(low)]
        unresolved = _contact_leaves(
            surface, origins, directions, targets, leaves, start, end, pending
        )
        hit = leaves[~unresolved]
        accepted = hit[end[hit] - pending[hit] <= CONTACT_TOLERANCE_M]
        status[accepted] = TerrainContactStatus.OK
        brackets[accepted, 0], brackets[accepted, 1] = pending[accepted], end[accepted]
        advance = np.concatenate((active[clear], leaves[unresolved]))
        exhausted = depth[advance] == 0
        finished = advance[exhausted]
        status[finished[np.isnan(pending[finished])]] = TerrainContactStatus.MISS
        advance = advance[~exhausted]
        depth[advance] -= 1
        start[advance], end[advance] = end[advance], far_ends[depth[advance], advance]
        active = np.concatenate((subdivide, advance))


def _contact_leaves(
    surface: TerrainSurface,
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64] | None,
    leaves: NDArray[np.intp],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    pending: NDArray[np.float64],
) -> NDArray[np.bool_]:
    first = leaves[np.isnan(pending[leaves])]
    pending[first] = start[first]
    unresolved = np.ones(leaves.size, dtype=np.bool_)
    if targets is not None:
        unresolved = end[leaves] != targets[leaves]
    probes = leaves[unresolved]
    if probes.size:
        _, upper = _clearance_bounds(
            surface, origins[probes], directions[probes], end[probes], end[probes]
        )
        unresolved[unresolved] = ~(upper < 0)
    return unresolved


def _grid_support(
    grid: ElevationGrid, latitude: NDArray[np.float64], longitude: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    lo, hi = grid.longitudes_rad[0], grid.longitudes_rad[-1]
    middle = (lo + hi) / 2
    # Retain chart coordinates without roundoff from wrapping, including just outside the grid.
    longitude = np.where(
        (middle - _PI <= longitude) & (longitude <= middle + _PI),
        longitude,
        middle + (longitude - middle + _PI) % (2 * _PI) - _PI,
    )
    inside = (
        (grid.latitudes_rad[0] <= latitude)
        & (latitude <= grid.latitudes_rad[-1])
        & (lo <= longitude)
        & (longitude <= hi)
    )
    return longitude, inside


def _bilinear_heights(
    grid: ElevationGrid, latitude: NDArray[np.float64], longitude: NDArray[np.float64]
) -> NDArray[np.float64]:
    iy, fy = _cell_coordinates(grid.latitudes_rad, latitude)
    ix, fx = _cell_coordinates(grid.longitudes_rad, longitude)
    h = grid.heights_m
    south = h[iy, ix] * (1 - fx) + h[iy, ix + 1] * fx
    north = h[iy + 1, ix] * (1 - fx) + h[iy + 1, ix + 1] * fx
    return south * (1 - fy) + north * fy


def _spline_degree(grid: ElevationGrid, method: Literal["quadratic", "cubic"]) -> Literal[2, 3]:
    degree = 2 if method == "quadratic" else 3
    if min(grid.heights_m.shape) <= degree:
        count = "three" if degree == 2 else "four"
        raise ValueError(
            f"{method} height interpolation requires at least {count} nodes on each axis"
        )
    return degree


def _fit_spline(grid: ElevationGrid, degree: Literal[2, 3]) -> RectBivariateSpline:
    if np.isnan(grid.heights_m).any():
        raise ValueError("spline height interpolation between nodes requires a grid without nodata")
    # Keep the spline backend out of the orbit, ellipsoid and bilinear paths.
    from scipy.interpolate import RectBivariateSpline

    spline = RectBivariateSpline(
        grid.latitudes_rad, grid.longitudes_rad, grid.heights_m, kx=degree, ky=degree, s=0
    )
    if not np.isfinite(spline.get_coeffs()).all():
        raise ValueError("spline height interpolation produced nonfinite coefficients")
    return spline


def _prepare_spline_surface(
    grid: ElevationGrid, degree: Literal[2, 3]
) -> tuple[_SplineFit, np.float64]:
    spline = _fit_spline(grid, degree)
    ty, tx = spline.get_knots()
    order = degree + 1
    coefficients = spline.get_coeffs().reshape(len(ty) - order, len(tx) - order)
    # Nonnegative tensor B-spline basis functions sum to one inside the grid.
    if np.max(np.abs(coefficients)) > 100_000:
        raise ValueError("terrain spline coefficients must lie within +/-100 km")
    slopes = _spline_slope_bounds(spline, coefficients.shape, degree)
    ceiling = np.maximum(grid.height_ceiling_m, coefficients.max())
    return _SplineFit(spline, (np.unique(ty), np.unique(tx)), slopes), ceiling


def _spline_slope_bounds(
    spline: RectBivariateSpline, shape: tuple[int, int], degree: Literal[2, 3]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # A derivative is a spline with degree reduced by one in its axis. Its basis
    # gives a convex combination of the active coefficients within each rectangle.
    ny, nx = shape
    dy = spline.partial_derivative(1, 0).get_coeffs().reshape(ny - 1, nx)
    dx = spline.partial_derivative(0, 1).get_coeffs().reshape(ny, nx - 1)
    if not (np.isfinite(dy).all() and np.isfinite(dx).all()):
        raise ValueError("terrain spline angular derivatives must be finite")
    windows = np.lib.stride_tricks.sliding_window_view
    return (
        windows(np.abs(dy), (degree, degree + 1)).max(axis=(-1, -2)),
        windows(np.abs(dx), (degree + 1, degree)).max(axis=(-1, -2)),
    )


def _search_intervals(
    surface: TerrainSurface,
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    targets: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # The ceiling-offset surface lies inside this sphere even for a negative ceiling:
    # its convex parallel body's support in any direction is <= a + ceiling.
    centre = -np.sum(origins * directions, axis=-1)
    impact = np.linalg.norm(origins + centre[:, None] * directions, axis=-1)
    radius = WGS84_SEMIMAJOR_AXIS_M + surface.height_ceiling_m + _HEIGHT_PAD_M
    span = np.sqrt(np.maximum(0, (radius - impact) * (radius + impact)))
    start = np.maximum(0, centre - span)
    end = np.where(impact <= radius, centre + span if targets is None else targets, -np.inf)
    return start, end


def _clearance_bounds(
    surface: TerrainSurface,
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    half = (end - start) / 2
    points = origins + ((start + end) / 2)[:, None] * directions
    safe = np.flatnonzero(np.linalg.norm(points, axis=-1) - half >= _MIN_RADIUS_M)
    lower = np.full(start.size, np.nan, dtype=np.float64)
    upper = np.full_like(lower, np.nan)
    if not safe.size:
        return lower, upper
    lat, lon, height = from_geocentric(points[safe]).T
    # The supporting plane at the midpoint gives a lower bound over the entire interval.
    normal = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    low = height - half[safe] * np.abs(np.sum(normal * directions[safe], axis=-1)) - _HEIGHT_PAD_M
    above = low > surface.height_ceiling_m
    lower[safe[above]] = low[above] - surface.height_ceiling_m
    upper[safe[above]] = np.inf
    needs_terrain = ~above
    ids = safe[needs_terrain]
    if ids.size:
        low_dem, high_dem = _angular_height_ranges(
            surface, points[ids], directions[ids], half[ids], lat[needs_terrain], lon[needs_terrain]
        )
        lower[ids] = low[needs_terrain] - high_dem
        upper[ids] = height[needs_terrain] + half[ids] + _HEIGHT_PAD_M - low_dem
    return lower, upper


def _angular_height_ranges(
    surface: TerrainSurface,
    points: NDArray[np.float64],
    directions: NDArray[np.float64],
    half: NDArray[np.float64],
    lat: NDArray[np.float64],
    lon: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Horizontal radius is Lipschitz with constant <= 1. Away from the pole the
    # longitude derivative has constant numerator and denominator p(s)^2.
    x, y = points[:, 0], points[:, 1]
    p_min = np.hypot(x, y) - half
    away = p_min > 1
    p_min = np.maximum(p_min, 1)
    transverse = np.abs(x * directions[:, 1] - y * directions[:, 0])
    lon_spread = half * np.minimum(1 / p_min, (transverse + _HEIGHT_PAD_M) / p_min**2)
    # For radius >= 6e6, h >= radius-a and M+h > 5e6. Tighten the latitude rate
    # with the midpoint north projection plus the maximum north-vector change.
    north = np.column_stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))
    lat_spread = half / 5_000_000
    lat_spread *= np.minimum(
        1, np.abs(np.sum(north * directions, axis=-1)) + lat_spread + lon_spread + _ANGLE_PAD_RAD
    )
    lon, _ = _grid_support(surface.grid, lat, lon)
    lat_width, lon_width = lat_spread + _ANGLE_PAD_RAD, lon_spread + _ANGLE_PAD_RAD
    latitudes = np.column_stack((lat - lat_width, lat + lat_width))
    longitudes = np.column_stack((lon - lon_width, lon + lon_width))
    return _height_ranges(surface, latitudes, longitudes, away)


def _height_ranges(
    surface: TerrainSurface,
    latitudes: NDArray[np.float64],
    longitudes: NDArray[np.float64],
    away: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    fit = surface._spline_fit
    y, x = (surface.grid.latitudes_rad, surface.grid.longitudes_rad) if fit is None else fit.knots
    inside = (
        away
        & (y[0] <= latitudes[:, 0])
        & (latitudes[:, 1] <= y[-1])
        & (x[0] <= longitudes[:, 0])
        & (longitudes[:, 1] <= x[-1])
    )
    indices = np.flatnonzero(inside)
    lat, lon = latitudes[indices], longitudes[indices]
    iy = _cell_indices(y, lat)
    ix = _cell_indices(x, lon)
    ny, nx = iy[:, 1] - iy[:, 0] + 1, ix[:, 1] - ix[:, 0] + 1
    one = (ny == 1) & (nx == 1)
    low = np.full(len(latitudes), np.nan, dtype=np.float64)
    high = np.full_like(low, np.nan)
    low[indices[one]], high[indices[one]] = _patch_ranges(
        surface, lat[one], lon[one], iy[one, 0], ix[one, 0]
    )
    spans = np.flatnonzero(~one & (ny <= 33) & (nx <= 33))
    # Cap the number of clipped cell patches materialised at once (at most 256 * 33**2).
    for start in range(0, len(spans), 256):
        block = spans[start : start + 256]
        low[indices[block]], high[indices[block]] = _rectangle_ranges(
            surface, lat[block], lon[block], iy[block, 0], ix[block, 0], ny[block], nx[block]
        )
    return low, high


def _rectangle_ranges(
    surface: TerrainSurface,
    lat: NDArray[np.float64],
    lon: NDArray[np.float64],
    iy: NDArray[np.intp],
    ix: NDArray[np.intp],
    ny: NDArray[np.intp],
    nx: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    counts = ny * nx
    offsets = np.cumsum(counts, dtype=np.intp) - counts
    owners = np.repeat(np.arange(len(counts), dtype=np.intp), counts)
    cell = np.arange(int(offsets[-1] + counts[-1]), dtype=np.intp) - offsets[owners]
    row, col = np.divmod(cell, nx[owners])
    low, high = _patch_ranges(surface, lat[owners], lon[owners], iy[owners] + row, ix[owners] + col)
    return np.minimum.reduceat(low, offsets), np.maximum.reduceat(high, offsets)


def _patch_ranges(
    surface: TerrainSurface,
    lat: NDArray[np.float64],
    lon: NDArray[np.float64],
    iy: NDArray[np.intp],
    ix: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    fit = surface._spline_fit
    if fit is not None:
        return _spline_patch_ranges(fit, lat, lon, iy, ix)
    # Clip the rectangle to each selected cell. Even a zero-width far edge may
    # select a different (potentially nodata) cell at an internal knot.
    grid = surface.grid
    y, x = grid.latitudes_rad, grid.longitudes_rad
    fy = np.clip((lat - y[iy][:, None]) / (y[iy + 1] - y[iy])[:, None], 0, 1)
    fx = np.clip((lon - x[ix][:, None]) / (x[ix + 1] - x[ix])[:, None], 0, 1)
    h = grid.heights_m
    south = h[iy, ix][:, None] * (1 - fx) + h[iy, ix + 1][:, None] * fx
    north = h[iy + 1, ix][:, None] * (1 - fx) + h[iy + 1, ix + 1][:, None] * fx
    # Each bilinear patch has its extrema at the rectangle corners.
    corners = south[:, None, :] * (1 - fy[:, :, None]) + north[:, None, :] * fy[:, :, None]
    return corners.min(axis=(1, 2)), corners.max(axis=(1, 2))


def _spline_patch_ranges(
    fit: _SplineFit,
    lat: NDArray[np.float64],
    lon: NDArray[np.float64],
    iy: NDArray[np.intp],
    ix: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not iy.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    y, x = fit.knots
    latitude = np.clip(lat, y[iy, None], y[iy + 1, None])
    longitude = np.clip(lon, x[ix, None], x[ix + 1, None])
    cy, cx = latitude.mean(axis=1), longitude.mean(axis=1)
    height = fit.spline.ev(cy, cx)
    # Bound the change from the midpoint along both axes throughout the patch.
    dy, dx = fit.slopes
    radius = dy[iy, ix] * np.max(np.abs(latitude - cy[:, None]), axis=1) + dx[iy, ix] * np.max(
        np.abs(longitude - cx[:, None]), axis=1
    )
    return height - radius - _HEIGHT_PAD_M, height + radius + _HEIGHT_PAD_M


def _cell_indices(axis: NDArray[np.float64], coordinates: NDArray[np.float64]) -> NDArray[np.intp]:
    return np.minimum(np.searchsorted(axis, coordinates, side="right") - 1, axis.size - 2)


def _cell_coordinates(
    axis: NDArray[np.float64], knots: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    lower = _cell_indices(axis, knots)
    return lower, (knots - axis[lower]) / (axis[lower + 1] - axis[lower])


def _axis(values: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
    axis = _snapshot(values)
    if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError("grid axes must have at least two finite strictly increasing points")
    return axis


def _snapshot(values: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)
