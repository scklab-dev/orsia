"""Define target ground cells in local east/north frames."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from operator import index
from typing import TYPE_CHECKING, Self

import numpy as np

from orsia_geometry.earth.projection import _require_origin

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, eq=False)
class LocalRectilinearGrid:
    """Identify rectangular target cells by increasing east and north edges in a local chart.

    Attributes:
        origin_rad: Nonpolar WGS84 (latitude, longitude), in radians, at the origin.
        east_edges_m: Float64 column boundaries, west to east.
        north_edges_m: Float64 row boundaries, south to north.

    Both edge vectors are finite and strictly increasing with at least two entries.
    The grid snapshots them as read-only float64 arrays.
    """

    origin_rad: tuple[float, float]
    east_edges_m: NDArray[np.float64]
    north_edges_m: NDArray[np.float64]

    def __post_init__(self) -> None:
        _require_origin(self.origin_rad)
        for name in ("east_edges_m", "north_edges_m"):
            object.__setattr__(self, name, _edges_array(getattr(self, name), name))

    @classmethod
    def regular(
        cls,
        origin_rad: tuple[float, float],
        *,
        southwest_m: tuple[float, float],
        step_m: float | tuple[float, float],
        shape: tuple[int, int],
    ) -> Self:
        """Construct a fixed grid.

        Args:
            origin_rad: WGS84 (latitude, longitude) of the origin, in radians.
            southwest_m: Southwest edge intersection as (east, north) metres.
            step_m: Positive cell size in metres, common or (east, north).
            shape: Positive (north rows, east columns) cell counts.
        Returns:
            Grid with edges at `southwest_m + index * step_m` along each axis.
        Raises:
            ValueError: A coordinate, step, count or resulting edge vector is invalid.
            TypeError: A cell count is not an integer.
        """
        rows, columns = (index(count) for count in shape)
        dx, dy = _steps(step_m)
        west, south = southwest_m
        if rows < 1 or columns < 1 or not (isfinite(west) and isfinite(south)):
            raise ValueError(
                "regular grid requires positive cell counts and a finite southwest corner"
            )
        return cls(origin_rad, _edges(west, dx, 0, columns), _edges(south, dy, 0, rows))

    @classmethod
    def covering_bounds(
        cls,
        origin_rad: tuple[float, float],
        *,
        bounds_m: tuple[float, float, float, float],
        step_m: float | tuple[float, float],
        anchor_m: tuple[float, float] = (0.0, 0.0),
    ) -> Self:
        """Cover a rectangle with whole cells of an anchored lattice.

        Args:
            origin_rad: WGS84 (latitude, longitude) of the origin, in radians.
            bounds_m: Finite (west, south, east, north) limits in metres, with positive spans.
            step_m: Positive cell size in metres, common or (east, north).
            anchor_m: Lattice edge intersection as (east, north) metres.
        Returns:
            Grid snapped outwards to lattice edges, inclusive of the specified bounds.
            Regions with the same origin, step and anchor use the same lattice.
        Raises:
            ValueError: Bounds, step, anchor or resulting edges are invalid or unrepresentable.
        """
        west, south, east, north = bounds_m
        dx, dy = _steps(step_m)
        x, y = anchor_m
        return cls(origin_rad, _cover_axis(west, east, x, dx), _cover_axis(south, north, y, dy))

    @property
    def shape(self) -> tuple[int, int]:
        """Return the number of (north rows, east columns)."""
        return self.north_edges_m.size - 1, self.east_edges_m.size - 1


@dataclass(frozen=True, slots=True)
class GridCell:
    """Identify a target cell by its grid and zero-based north row and east column.

    Attributes:
        grid: Target grid, starting at the southwest corner.
        row: Northward cell index.
        column: Eastward cell index.

    An index outside its axis, including a negative index, raises `IndexError`.
    """

    grid: LocalRectilinearGrid
    row: int
    column: int

    def __post_init__(self) -> None:
        rows, columns = self.grid.shape
        if not (0 <= self.row < rows and 0 <= self.column < columns):
            raise IndexError("ground cell index out of range")

    @property
    def bounds_m(self) -> tuple[float, float, float, float]:
        """Return (west, south, east, north) cell edges in the grid frame, in metres."""
        x, y = self.grid.east_edges_m, self.grid.north_edges_m
        r, c = self.row, self.column
        return float(x[c]), float(y[r]), float(x[c + 1]), float(y[r + 1])

    @property
    def center_m(self) -> tuple[float, float]:
        """Return the (east, north) cell centre in the grid frame, in metres."""
        west, south, east, north = self.bounds_m
        return 0.5 * west + 0.5 * east, 0.5 * south + 0.5 * north


def _edges_array(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True)
    if (
        array.ndim != 1
        or array.size < 2
        or not np.isfinite(array).all()
        or np.any(array[:-1] >= array[1:])
    ):
        raise ValueError(
            f"{name} must be a finite, strictly increasing vector with at least 2 entries"
        )
    array.setflags(write=False)
    return array


def _steps(step_m: float | tuple[float, float]) -> tuple[float, float]:
    dx, dy = step_m if isinstance(step_m, tuple) else (step_m, step_m)
    if not (isfinite(dx) and isfinite(dy) and dx > 0 and dy > 0):
        raise ValueError("step_m must be finite and positive on both axes")
    return dx, dy


def _edges(anchor: float, step: float, start: int, stop: int) -> NDArray[np.float64]:
    # Use integer indices before the float conversion so subgrids agree at shared edges.
    return anchor + np.arange(start, stop + 1, dtype=np.int64).astype(np.float64) * step


def _cover_axis(lo: float, hi: float, anchor: float, step: float) -> NDArray[np.float64]:
    if not (isfinite(lo) and isfinite(hi) and lo < hi and isfinite(anchor)):
        raise ValueError("covering grid requires finite increasing bounds and a finite anchor")
    first, last = (lo - anchor) / step, (hi - anchor) / step
    if not (abs(first) < 2**53 and abs(last) < 2**53):
        raise ValueError("covering grid indices are not distinguishable in float64")
    start, stop = floor(first), ceil(last)
    # Compare actual represented edges to correct rounding near lattice boundaries.
    if anchor + float(start) * step > lo:
        start -= 1
    elif anchor + float(start + 1) * step <= lo:
        start += 1
    if anchor + float(stop) * step < hi:
        stop += 1
    elif anchor + float(stop - 1) * step >= hi:
        stop -= 1
    edges = _edges(anchor, step, start, stop)
    if edges.size < 2 or edges[0] > lo or edges[-1] < hi:
        raise ValueError("represented grid edges do not cover the bounds")
    return edges
