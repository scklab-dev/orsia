"""Grid scalar values by footprint overlap with target cells."""

from array import array
from dataclasses import dataclass, field
from math import fsum, isfinite
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
from shapely import box

from orsia_foundations.precision import Float
from orsia_geometry.remap.contributions import IndexedContribution
from orsia_geometry.remap.footprints.overlap import clip_targets, normalised_overlap_weights
from orsia_geometry.remap.raster import Raster
from orsia_geometry.remap.status import RemapStatus

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from numpy.typing import NDArray

    from orsia_geometry.earth.footprints import FootprintSupport
    from orsia_geometry.remap.footprints.overlap import ClippedTile
    from orsia_geometry.remap.grids.rectilinear import LocalRectilinearGrid


type _Weight = Callable[[int, int, int, float], float]

_DEFAULT_TARGET_BATCH_SIZE = 1024


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ValuesWithFootprints[P: Float]:
    """Values of one scalar quantity with aligned validity and footprint slots.

    Attributes:
        quantity: Nonblank quantity label.
        unit: Nonblank unit label; use `1` for dimensionless values.
        values: Borrowed float32 or float64 array of shape `(n_reads,)` for a
            read series or `(n_rows, n_columns)` for one native image band.
        valid: Boolean array with the same shape, copied and marked read-only.
            Valid values must be finite even if their footprint is missing.
        support: Footprint slots with the same shape and indexing as `values`.
            A missing footprint leaves its slot in place.

    Keep the shape and dtype of the borrowed values fixed while using this object,
    and keep the values unchanged during `grid_by_footprint_overlap`.
    """

    quantity: str
    unit: str
    values: NDArray[P]
    valid: NDArray[np.bool_]
    support: FootprintSupport

    def __post_init__(self) -> None:
        if not self.quantity.strip() or not self.unit.strip():
            raise ValueError("quantity and unit must be nonblank; use '1' for dimensionless values")
        valid = self.valid.copy()
        if valid.dtype != np.dtype(np.bool_) or valid.shape != self.support.footprints.shape:
            raise ValueError("valid must be a boolean array aligned with the footprint support")
        valid.setflags(write=False)
        object.__setattr__(self, "valid", valid)
        self._check_values()

    def _check_values(self) -> None:
        values = self.values
        if values.shape != self.valid.shape or values.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise ValueError(
                "values must be a float32 or float64 array aligned with the footprint support"
            )
        if not np.isfinite(values[self.valid]).all():
            raise ValueError("values must be finite where valid is true")

    def _check_frame(self, origin_rad: tuple[float, float]) -> None:
        if self.support.origin_rad != origin_rad:
            raise ValueError("source and target must use the same ground origin")


@dataclass(frozen=True, slots=True, eq=False)
class CellStencils:
    """Linear combinations and their coverage on the target grid.

    Constructed by `grid_by_footprint_overlap(..., with_stencils=True)` from the actual weights.

    Attributes:
        grid: Target ground grid indexed by (north row, east column).
        source_shape: Shape of the source values; use `np.unravel_index` to recover
            native image coordinates from a flat contributor index.
        covered_area_m2: Read-only float64 array of planar union areas of the retained
            overlaps. Zero means no retained contributors.
    """

    grid: LocalRectilinearGrid
    source_shape: tuple[int, ...]
    covered_area_m2: NDArray[np.float64]
    _offsets: NDArray[np.intp] = field(repr=False)
    _indices: NDArray[np.int64] = field(repr=False)
    _coefficients: NDArray[np.float64] = field(repr=False)
    _overlaps: NDArray[np.float64] = field(repr=False)

    def contributors(self, row: int, column: int) -> tuple[IndexedContribution, ...]:
        """Return contributors at the zero-based north row and east column.

        Returns:
            Contributors in increasing C-order source index, with positive coefficients
            and individual overlap areas; empty for a missing cell.
        Raises:
            IndexError: A negative or out-of-range index.
        """
        rows, columns = self.grid.shape
        if not (0 <= row < rows and 0 <= column < columns):
            raise IndexError("regridded field index out of range")
        cell = row * columns + column
        span = slice(self._offsets[cell], self._offsets[cell + 1])
        return tuple(
            IndexedContribution(int(i), float(w), float(a))
            for i, w, a in zip(
                self._indices[span], self._coefficients[span], self._overlaps[span], strict=True
            )
        )


class _CellStencilBuilder:
    def __init__(self, grid: LocalRectilinearGrid) -> None:
        rows, columns = grid.shape
        self.coverage = np.zeros(rows * columns, dtype=np.float64)
        self._offsets = np.zeros(rows * columns + 1, dtype=np.intp)
        self._indices: array[int] = array("q")
        self._coefficients: array[float] = array("d")
        self._overlaps: array[float] = array("d")

    def record(
        self,
        cell: int,
        indices: Iterable[int],
        coefficients: list[float],
        overlaps: Iterable[float],
    ) -> None:
        self._offsets[cell + 1] = len(coefficients)
        self._indices.extend(indices)
        self._coefficients.extend(coefficients)
        self._overlaps.extend(overlaps)

    def finish(self, grid: LocalRectilinearGrid, source_shape: tuple[int, ...]) -> CellStencils:
        self._offsets.cumsum(out=self._offsets)
        coverage = self.coverage.reshape(grid.shape)
        indices = np.asarray(self._indices, dtype=np.int64)
        coefficients = np.asarray(self._coefficients, dtype=np.float64)
        overlaps = np.asarray(self._overlaps, dtype=np.float64)
        for values in (coverage, self._offsets, indices, coefficients, overlaps):
            values.setflags(write=False)
        self.coverage.setflags(write=False)
        return CellStencils(
            grid, source_shape, coverage, self._offsets, indices, coefficients, overlaps
        )


@overload
def grid_by_footprint_overlap[P: Float](
    source: ValuesWithFootprints[P],
    grid: LocalRectilinearGrid,
    *,
    weight: _Weight | None = None,
    with_stencils: Literal[False] = False,
    target_batch_size: int = _DEFAULT_TARGET_BATCH_SIZE,
) -> Raster[LocalRectilinearGrid, P]: ...


@overload
def grid_by_footprint_overlap[P: Float](
    source: ValuesWithFootprints[P],
    grid: LocalRectilinearGrid,
    *,
    weight: _Weight | None = None,
    with_stencils: Literal[True],
    target_batch_size: int = _DEFAULT_TARGET_BATCH_SIZE,
) -> tuple[Raster[LocalRectilinearGrid, P], CellStencils]: ...


@overload
def grid_by_footprint_overlap[P: Float](
    source: ValuesWithFootprints[P],
    grid: LocalRectilinearGrid,
    *,
    weight: _Weight | None = None,
    with_stencils: bool,
    target_batch_size: int = _DEFAULT_TARGET_BATCH_SIZE,
) -> Raster[LocalRectilinearGrid, P] | tuple[Raster[LocalRectilinearGrid, P], CellStencils]: ...


def grid_by_footprint_overlap[P: Float](
    source: ValuesWithFootprints[P],
    grid: LocalRectilinearGrid,
    *,
    weight: _Weight | None = None,
    with_stencils: bool = False,
    target_batch_size: int = _DEFAULT_TARGET_BATCH_SIZE,
) -> Raster[LocalRectilinearGrid, P] | tuple[Raster[LocalRectilinearGrid, P], CellStencils]:
    """Combine valid source values with positive planar overlap in each target cell.

    Source and grid must share the local east/north frame. By default weights
    are intersection areas, normalized by their sum within each cell. An optional
    `weight(row, column, source_index, overlap_m2)` replaces each raw weight, in
    increasing C-order source index per cell. It must return a finite nonnegative
    weight. Zero excludes that source value from the result and stencil.

    With `with_stencils=True`, also return the applied coefficients and the planar
    union area in m² of the retained overlaps. Otherwise skip the union calculations.
    Neither weighting rule implies conservation of a spatial integral.

    Args:
        source: Source values, validity mask and footprint support.
        grid: Target cells in the same frame as the source footprints.
        weight: Optional replacement for the raw overlap-area weights.
        with_stencils: Return the cell coefficients and coverage alongside the raster.
        target_batch_size: Maximum number of target cells per batch (default 1024).
            A positive Python integer; it does not limit the overlaps within one cell.
    Returns:
        The raster, optionally with its cell stencils. Weighting uses double precision;
        the raster stores the result in `source.values.dtype`.
    Raises:
        ValueError: Invalid batch size, invalid values, frame mismatch or invalid raw weight.
        FloatingPointError: An output value or coefficient is not representable.
    """
    if (
        isinstance(target_batch_size, bool)
        or not isinstance(target_batch_size, int)
        or target_batch_size < 1
    ):
        raise ValueError("target_batch_size must be a positive Python integer")
    source._check_frame(grid.origin_rad)
    source._check_values()  # Values are borrowed.
    stencils = _CellStencilBuilder(grid) if with_stencils else None
    result = _grid_overlap(source, grid, weight, stencils, target_batch_size)
    if stencils is None:
        return result
    return result, stencils.finish(grid, source.values.shape)


def _grid_overlap[P: Float](
    source: ValuesWithFootprints[P],
    grid: LocalRectilinearGrid,
    weight: _Weight | None,
    stencils: _CellStencilBuilder | None,
    target_batch_size: int,
) -> Raster[LocalRectilinearGrid, P]:
    rows, columns = grid.shape
    size = rows * columns
    field = np.full(size, np.nan, dtype=source.values.dtype)
    status = np.empty(size, dtype=np.int8)
    valid = source.valid.ravel(order="C")
    for tile in _clip_grid(grid, source.support, valid, target_batch_size):
        span = slice(tile.start, tile.start + tile.size)
        codes = np.full(tile.size, RemapStatus.NO_COVERAGE, dtype=np.int8)
        codes[tile.invalid_cells] = RemapStatus.INVALID_SAMPLE
        codes[tile.cell] = RemapStatus.OK
        retained = np.arange(tile.cell.size, dtype=np.intp)
        overlaps = tile.areas
        if weight is None:
            raw = overlaps
        else:
            raw = _custom_weights(
                weight, tile.start, columns, tile.cell[retained], tile.footprint[retained], overlaps
            )
            keep = raw > 0
            codes[tile.cell[retained]] = RemapStatus.ZERO_WEIGHT
            retained, overlaps, raw = retained[keep], overlaps[keep], raw[keep]
            codes[tile.cell[retained]] = RemapStatus.OK
        status[span] = codes
        if stencils is not None:
            stencils.coverage[span] = tile.covered_area_m2(retained)
        _apply_tile(
            field,
            source,
            tile.start,
            tile.cell[retained],
            tile.footprint[retained],
            overlaps,
            raw,
            stencils,
        )
    field.setflags(write=False)
    status.setflags(write=False)
    return Raster(
        grid, source.quantity, source.unit, field.reshape(grid.shape), status.reshape(grid.shape)
    )


def _clip_grid(
    grid: LocalRectilinearGrid,
    support: FootprintSupport,
    valid: NDArray[np.bool_],
    target_batch_size: int,
) -> Iterator[ClippedTile]:
    rows, columns = grid.shape
    tree = support.spatial_index
    select = None if valid.all() else valid.__getitem__
    for start in range(0, rows * columns, target_batch_size):
        offsets = np.arange(start, min(start + target_batch_size, rows * columns), dtype=np.intp)
        r, c = np.divmod(offsets, columns)
        x, y = grid.east_edges_m, grid.north_edges_m
        yield from clip_targets(start, box(x[c], y[r], x[c + 1], y[r + 1]), tree, select)


def _custom_weights(
    weight: _Weight,
    start: int,
    columns: int,
    cells: NDArray[np.intp],
    indices: NDArray[np.intp],
    overlaps: NDArray[np.float64],
) -> NDArray[np.float64]:
    raw = np.empty(overlaps.size, dtype=np.float64)
    for i, (cell, source, area) in enumerate(zip(cells, indices, overlaps, strict=True)):
        row, column = divmod(start + int(cell), columns)
        value = weight(row, column, int(source), float(area))
        if not isfinite(value) or value < 0:
            raise ValueError("overlap weights must be finite and nonnegative")
        raw[i] = value
    return raw


def _apply_tile[P: Float](
    field: NDArray[P],
    source: ValuesWithFootprints[P],
    start: int,
    cell_indices: NDArray[np.intp],
    source_indices: NDArray[np.intp],
    overlaps: NDArray[np.float64],
    raw: NDArray[np.float64],
    stencils: _CellStencilBuilder | None,
) -> None:
    cells, starts = np.unique(cell_indices, return_index=True)
    values = source.values.flat[source_indices].astype(np.float64, copy=False).tolist()
    weights = raw.tolist()
    indices = source_indices.tolist() if stencils is not None else []
    areas = overlaps.tolist() if stencils is not None else []
    stops = [*starts[1:].tolist(), source_indices.size] if source_indices.size else []
    gridded: list[float] = []
    for cell, lo, hi in zip(cells.tolist(), starts.tolist(), stops, strict=True):
        coefficients = normalised_overlap_weights(weights[lo:hi])
        gridded.append(_finite_sum(v * w for v, w in zip(values[lo:hi], coefficients, strict=True)))
        if stencils is not None:
            stencils.record(start + cell, indices[lo:hi], coefficients, areas[lo:hi])
    with np.errstate(over="raise"):
        field[start + cells] = np.asarray(gridded, dtype=field.dtype)


def _finite_sum(terms: Iterable[float]) -> float:
    try:
        value = fsum(terms)
    except (ValueError, OverflowError) as exc:
        raise FloatingPointError("gridded value is not representable") from exc
    if not isfinite(value):
        raise FloatingPointError("gridded value is not representable")
    return value
