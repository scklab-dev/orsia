"""Configure interpolation geometry and evaluate target rows for a source image."""

from dataclasses import dataclass
from enum import IntEnum
from math import prod
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, runtime_checkable

import numpy as np
from pyproj import CRS
from pyproj.exceptions import ProjError
from scipy.sparse import csr_array
from shapely import STRtree, area, is_missing

from orsia_foundations.precision import Float, require_float_dtype

from .footprints import (
    AreaCoverage,
    CoverageStatus,
    PixelFootprints,
    metric_area_crs,
    project_regions,
)
from .grids import RasterGrid
from .remap.footprints.overlap import clip_targets, normalised_overlap_weights
from .remap.grids.affine import _prepare_transform, _transform_xy
from .remap.image.coordinates import ImageCoordinates
from .remap.image.resampling import _point_terms
from .remap.status import RemapStatus

if TYPE_CHECKING:
    from orsia_foundations.arrays import (
        FloatCube,
        FloatDenseMatrix,
        MaskRC,
        MaskVector,
        UInt8RC,
        UInt8Vector,
    )

    from .grids import CenterGrid


class SamplingStatus(IntEnum):
    """Status of a target position or its interpolated value."""

    OK = 0
    OUTSIDE_DOMAIN = 1
    SOURCE_GAP = 2
    MASKED_SOURCE = 3
    AMBIGUOUS = 4
    PARTIAL = 5
    NO_CONTRIBUTION = 6
    INVALID_TARGET = 7


@dataclass(frozen=True, slots=True, eq=False)
class TargetToSourceMap:
    """Target grid of fractional source `(row, column)` positions and uint8 statuses.

    Both arrays are C-order read-only snapshots. Centres are at integer indices, and
    targets whose status is not `OK` have two NaNs in `positions_rc`.
    """

    positions_rc: FloatCube[np.float64]
    status: UInt8RC
    source_shape: tuple[int, int]

    def __post_init__(self) -> None:
        _require_shape(self.source_shape)
        status, coords = self.status, self.positions_rc
        _require_shape(status.shape)
        if status.dtype != np.uint8 or not np.isin(status, (0, 1, 2, 3, 4, 7)).all():
            raise ValueError("map status must contain admitted uint8 codes")
        if coords.dtype != np.float64 or coords.shape != (*status.shape, 2):
            raise ValueError("map requires float64 positions with one pair per target")
        ok = status == SamplingStatus.OK
        if not (np.isfinite(coords[ok]).all() and np.isnan(coords[~ok]).all()):
            raise ValueError("map positions must be finite on OK targets and NaN elsewhere")
        object.__setattr__(self, "status", _snapshot(status))
        object.__setattr__(self, "positions_rc", _snapshot(coords))

    @property
    def target_shape(self) -> tuple[int, int]:
        """Positive row and column counts of the target grid."""
        return self.status.shape


def positions_between_grids(
    source: CenterGrid, target: CenterGrid, *, working_crs: str
) -> tuple[TargetToSourceMap, MaskRC]:
    """Invert native centre coordinates in a shared horizontal `working_crs`.

    Use a CRS continuous over the area. WGS84 longitude uses a periodic branch.
    Only finite, transformable centres enter the indexed cells, edges and isolated
    samples. With incomplete source geometry a miss cannot establish exterior support.

    Returns:
        The target-to-source map and a read-only source geometry admission mask.
    Raises:
        ValueError: The CRS or a required coordinate transformation is unavailable.
    """
    try:
        crs = CRS.from_user_input(working_crs)
    except ProjError as exc:
        raise ValueError(f"invalid working CRS {working_crs!r}") from exc
    if not (crs.is_projected or crs.is_geographic) or len(crs.axis_info) != 2:
        raise ValueError("working CRS must be two-dimensional and horizontal")
    if crs.equals(CRS.from_epsg(4326), ignore_axis_order=True):
        lat, lon = np.deg2rad(source.lat), np.deg2rad(source.lon)
        admit = np.isfinite(lat) & (np.abs(source.lat) < 90)
        indexed = ImageCoordinates.from_centres(lat, lon, admit)
        codes, rc = indexed.locate(
            np.deg2rad(target.lat.ravel()),
            np.deg2rad(target.lon.ravel()),
            np.isfinite(target.lat.ravel()),
        )
    else:
        codes, rc, admit = _locate_projected(source, target, crs)
    status = np.full(codes.shape, SamplingStatus.INVALID_TARGET, dtype=np.uint8)
    status[codes == RemapStatus.OK] = SamplingStatus.OK
    status[codes == RemapStatus.AMBIGUOUS] = SamplingStatus.AMBIGUOUS
    status[codes == RemapStatus.OUT_OF_FIELD] = (
        SamplingStatus.OUTSIDE_DOMAIN if admit.all() else SamplingStatus.SOURCE_GAP
    )
    shape = target.shape
    return TargetToSourceMap(rc.reshape(*shape, 2), status.reshape(shape), source.shape), _snapshot(
        admit
    )


def _locate_projected(source: CenterGrid, target: CenterGrid, crs: CRS):
    transform = _prepare_transform("EPSG:4326", crs)

    def project(centres: CenterGrid) -> tuple[FloatDenseMatrix[np.float64], MaskVector]:
        x, y = _transform_xy(
            transform, centres.lon.ravel(), centres.lat.ravel(), "WGS84 to working CRS"
        )
        valid = np.isfinite(x) & np.isfinite(y)
        return np.column_stack((x, y)), valid

    xy_src, valid_src = project(source)
    xy_tgt, valid_tgt = project(target)
    # Use one chart with an error scale tied to the magnitude of the transformed
    # coordinates, before subtracting the origin shared by source and target.
    available = xy_src[valid_src]
    origin = available[0] if available.size else np.zeros(2, dtype=np.float64)
    scale = np.maximum(1, np.max(np.abs(available), axis=0, initial=0))
    indexed = ImageCoordinates.from_planar_centres(
        (xy_src / scale - origin / scale).reshape(*source.shape, 2),
        valid_src.reshape(source.shape),
    )
    codes, rc = indexed.locate_planar(xy_tgt / scale - origin / scale, valid_tgt)
    return codes, rc, valid_src.reshape(source.shape)


class InterpolationMethod(Protocol):
    """Reusable interpolation geometry, independent of source values and admission."""

    def prepare[P: Float](
        self,
        values: FloatDenseMatrix[P],
        /,
        *,
        admit: MaskRC,
        source_grid: CenterGrid | RasterGrid | None,
        target_grid: CenterGrid | RasterGrid | None,
    ) -> Interpolator[P]:
        """Bind read-only source values and admission to the supplied image grids.

        Returns:
            A row evaluator in source precision for this call alone.
        """
        ...


class Interpolator[P: Float](Protocol):
    """Prepared operation receiving target row slices, with no geometry requirement."""

    @property
    def source_shape(self) -> tuple[int, int]:
        """Positive row and column counts of the source frame."""
        ...

    @property
    def target_shape(self) -> tuple[int, int]:
        """Positive row and column counts of the target frame."""
        ...

    def evaluate(self, target_rows: slice, /) -> tuple[FloatDenseMatrix[P], UInt8Vector]:
        """Evaluate the contiguous target rows with C-order statuses."""
        ...


@runtime_checkable
class LinearInterpolator[P: Float](Interpolator[P], Protocol):
    """Interpolator with value-independent coefficients at fixed geometry and admission."""

    def coefficients(self, target_rows: slice, /) -> csr_array:
        """Provide float64 CSR rows on all C-order source columns."""
        ...


@runtime_checkable
class CoverageInterpolator[P: Float](Interpolator[P], Protocol):
    """Prepared interpolator that also measures target cell coverage."""

    def coverage(self, target_rows: slice, /) -> AreaCoverage:
        """Return coverage for the same target rows and admission as `evaluate`."""
        ...


def resample[P: Float](interpolator: Interpolator[P]) -> tuple[FloatDenseMatrix[P], UInt8Vector]:
    """Assemble a prepared interpolator in target row order without requesting weights.

    Returns:
        The target matrix in source precision and the C-order vector of uint8 status codes.
    Raises:
        ValueError: A shape, dtype, code or relationship between value and status is invalid.
    """
    _require_shape(interpolator.source_shape)
    rows, cols = _require_shape(interpolator.target_shape)
    step = max(1, 8192 // cols)
    values = None
    status = np.empty(rows * cols, dtype=np.uint8)
    for first in range(0, rows, step):
        stop = min(first + step, rows)
        block, codes = interpolator.evaluate(slice(first, stop))
        _check_block(block, codes, (stop - first, cols))
        if values is None:
            values = np.empty((rows, cols), dtype=block.dtype)
        if block.dtype != values.dtype:
            raise ValueError("interpolated value dtype must match across slices")
        values[first:stop] = block
        status[first * cols : stop * cols] = codes
    assert values is not None
    return values, status


@dataclass(frozen=True, slots=True, eq=False)
class _PointMethod:
    mapping: TargetToSourceMap
    _method: ClassVar[Literal["bilinear", "nearest"]]

    def prepare[P: Float](
        self,
        values: FloatDenseMatrix[P],
        /,
        *,
        admit: MaskRC,
        source_grid: CenterGrid | RasterGrid | None = None,
        target_grid: CenterGrid | RasterGrid | None = None,
    ) -> LinearInterpolator[P]:
        """Snapshot source values and Boolean admission in the map's native order.

        The map already fixes the positions, so neither grid is needed.

        Returns:
            A row evaluator with fixed coefficients for this admission.
        Raises:
            ValueError: Shapes disagree, admission is not Boolean or an admitted value is nonfinite.
        """
        return _PointInterpolator(values, admit=admit, mapping=self.mapping, method=self._method)


class _PointInterpolator[P: Float]:
    def __init__(
        self,
        values: FloatDenseMatrix[P],
        /,
        *,
        admit: MaskRC,
        mapping: TargetToSourceMap,
        method: Literal["bilinear", "nearest"],
    ) -> None:
        require_float_dtype(values.dtype)
        if (
            values.shape != mapping.source_shape
            or admit.shape != values.shape
            or admit.dtype != np.bool_
        ):
            raise ValueError(
                "source values and Boolean admission must match the mapped source shape"
            )
        if not np.isfinite(values[admit]).all():
            raise ValueError("admitted source values must be finite")
        self._values = _snapshot(values)
        self._admit = _snapshot(admit)
        self._map = mapping
        self._method = method

    @property
    def source_shape(self) -> tuple[int, int]:
        """Native row and column counts."""
        return self._map.source_shape

    @property
    def target_shape(self) -> tuple[int, int]:
        """Target row and column counts."""
        return self._map.target_shape

    def evaluate(self, target_rows: slice, /) -> tuple[FloatDenseMatrix[P], UInt8Vector]:
        """Evaluate the contiguous target rows in source precision.

        Returns:
            C-order values and flattened statuses. No masked contributor is replaced.
        """
        matrix, codes = self._operator(target_rows)
        usable = codes == SamplingStatus.OK
        out = np.full(codes.size, np.nan, dtype=self._values.dtype)
        with np.errstate(over="raise", invalid="raise"):
            # CSR visits only stored, nonzero entries, so a masked NaN cannot propagate.
            out[usable] = (matrix[usable, :] @ self._values.ravel()).astype(out.dtype, copy=False)
        return out.reshape(-1, self.target_shape[1]), codes

    def coefficients(self, target_rows: slice, /) -> csr_array:
        """Determine the operator independently of the values.

        Returns:
            Float64 CSR on all flattened source columns, with empty invalid rows.
        """
        return self._operator(target_rows)[0]

    def _operator(self, target_rows: slice) -> tuple[csr_array, UInt8Vector]:
        return point_coefficients(self._map, self._admit, target_rows, method=self._method)


def point_coefficients(
    mapping: TargetToSourceMap,
    admit: MaskRC,
    target_rows: slice,
    *,
    method: Literal["bilinear", "nearest"],
) -> tuple[csr_array, UInt8Vector]:
    """Construct an interpolation operator using only positions and planned admission.

    All source columns run in native C order. A target with a masked contributor
    of nonzero weight has an empty row; the remaining weights are not renormalized.

    Returns:
        Float64 CSR coefficients and C-order uint8 statuses for the target slice.

    Raises:
        ValueError: Invalid Boolean admission, interpolation method or target slice.
    """
    if admit.shape != mapping.source_shape or admit.dtype != np.bool_:
        raise ValueError("Boolean admission must match the mapped source shape")
    if method not in ("bilinear", "nearest"):
        raise ValueError("point coefficients require bilinear or nearest interpolation")
    first, stop = row_bounds(target_rows, mapping.target_shape[0])
    codes = mapping.status[first:stop].ravel().copy()
    coords = mapping.positions_rc[first:stop].reshape(-1, 2)
    in_domain = ((coords >= 0) & (coords <= np.asarray(mapping.source_shape) - 1)).all(axis=1)
    codes[(codes == SamplingStatus.OK) & ~in_domain] = SamplingStatus.OUTSIDE_DOMAIN
    available = np.flatnonzero(codes == SamplingStatus.OK)
    r, c, w = _point_terms(coords[available], mapping.source_shape, method)
    nonzero = w != 0
    accepted = (admit[r, c] | ~nonzero).all(axis=1)
    codes[available[~accepted]] = SamplingStatus.MASKED_SOURCE
    retain = nonzero & accepted[:, None]
    index = (r * mapping.source_shape[1] + c)[retain]
    rows = np.broadcast_to(available[:, None], w.shape)[retain]
    return csr_array(
        (w[retain], (rows, index)), shape=(codes.size, prod(mapping.source_shape))
    ), codes


class Bilinear(_PointMethod):
    """Interpolate bilinearly when all neighbours with nonzero weight are admitted.

    Attributes:
        mapping: Target centres in fractional source row and column coordinates.
    """

    _method = "bilinear"


class Nearest(_PointMethod):
    """Select the nearest native centre, rounding ties towards the higher index.

    Attributes:
        mapping: Target centres in fractional source row and column coordinates.
    """

    _method = "nearest"


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class AreaOverlap:
    """Configure area-weighted means and union coverage for intensive quantities.

    Attributes:
        source: Source footprints in image order or nominal raster cells.
        area_crs: Projected CRS with axes in metres for planar intersections.
        target_cells: Explicit target footprints in image order. These take
            precedence over the nominal cells of the target raster.
    """

    source: PixelFootprints | RasterGrid
    area_crs: str
    target_cells: PixelFootprints | None = None

    def prepare[P: Float](
        self,
        values: FloatDenseMatrix[P],
        /,
        *,
        admit: MaskRC,
        source_grid: CenterGrid | RasterGrid | None = None,
        target_grid: CenterGrid | RasterGrid | None = None,
    ) -> _PreparedAreaOverlap[P]:
        """Snapshot source values and index the footprints admitted by the Boolean mask.

        A source raster must match `source_grid` when both are rasters. Without
        explicit target footprints, `target_grid` must supply raster cells.

        Returns:
            A row evaluator with coefficients and coverage for the same admission.
        Raises:
            ValueError: Cells are missing, rasters disagree, or the area CRS,
                shapes, admission or admitted values are invalid.
        """
        if isinstance(self.source, RasterGrid) and isinstance(source_grid, RasterGrid):
            if self.source != source_grid:
                raise ValueError("source raster must match the band's raster placement")
        if self.target_cells is not None:
            cells = self.target_cells
        elif isinstance(target_grid, RasterGrid):
            cells = target_grid
        else:
            raise ValueError("area resampling requires explicit target cells or a target raster")
        return _PreparedAreaOverlap(
            values, admit=admit, source=self.source, target=cells, area_crs=self.area_crs
        )


class _PreparedAreaOverlap[P: Float]:
    """Average intensive values by pairwise area and measure union coverage separately.

    Supports must use explicit image shapes or nominal raster cells. All areas
    are planar in the caller's projected metre CRS. An admitted unresolved source
    contour can intersect any target in the absence of a bounding support. It
    makes coverage incomplete but does not erase contributions from known pieces.
    Geometry and admission determine coefficients independently of the values.
    """

    def __init__(
        self,
        values: FloatDenseMatrix[P],
        /,
        *,
        admit: MaskRC,
        source: PixelFootprints | RasterGrid,
        target: PixelFootprints | RasterGrid,
        area_crs: str,
    ) -> None:
        self._source, self._target = source, target
        self._source_shape = _area_shape(source)
        self._target_shape = _area_shape(target)
        require_float_dtype(values.dtype)
        if (
            values.shape != self.source_shape
            or admit.shape != self.source_shape
            or admit.dtype != np.bool_
        ):
            raise ValueError("values and Boolean admission must match the source footprint shape")
        if not np.isfinite(values[admit]).all():
            raise ValueError("admitted source values must be finite")
        self._values = _snapshot(values)
        self._crs = metric_area_crs(area_crs)
        source_polys, source_codes = project_regions(
            source, self._crs, 0, values.size, use=admit.ravel()
        )
        self._unknown = bool(np.any(source_codes != CoverageStatus.COMPLETE))
        self._source_indices = np.flatnonzero(~is_missing(source_polys))
        self._tree = STRtree(source_polys[self._source_indices])

    @property
    def source(self) -> PixelFootprints | RasterGrid:
        """Original source footprint or nominal cell support."""
        return self._source

    @property
    def target(self) -> PixelFootprints | RasterGrid:
        """Original target footprint or nominal cell support."""
        return self._target

    @property
    def source_shape(self) -> tuple[int, int]:
        """Source shape in row/column order."""
        return self._source_shape

    @property
    def target_shape(self) -> tuple[int, int]:
        """Target shape in row/column order."""
        return self._target_shape

    def evaluate(self, target_rows: slice, /) -> tuple[FloatDenseMatrix[P], UInt8Vector]:
        """Average the positive-area contributions on the target row slice.

        Returns:
            Values in source precision and a C-order vector of sampling statuses.
        """
        matrix, status, _ = self._reduce(target_rows)
        output = np.full(status.shape, np.nan, dtype=self._values.dtype)
        present = np.diff(matrix.indptr) > 0
        with np.errstate(over="raise", invalid="raise"):
            output[present] = (matrix[present] @ self._values.ravel()).astype(
                output.dtype, copy=False
            )
        return output.reshape(-1, self.target_shape[1]), status

    def coefficients(self, target_rows: slice, /) -> csr_array:
        """Obtain the pairwise area weights.

        Returns:
            Float64 CSR rows on all flattened source columns.
        """
        return self._reduce(target_rows)[0]

    def coverage(self, target_rows: slice, /) -> AreaCoverage:
        """Measure the known union of contributing intersections on these rows.

        Returns:
            Planar target and union areas and coverage statuses in slice order.
        """
        return self._reduce(target_rows)[2]

    def _reduce(self, target_rows: slice) -> tuple[csr_array, UInt8Vector, AreaCoverage]:
        first, stop = row_bounds(target_rows, self.target_shape[0])
        cols = self.target_shape[1]
        polys, codes = project_regions(self.target, self._crs, first * cols, stop * cols)
        shape = (stop - first, cols)
        cell_area = area(polys)
        empty = (codes == CoverageStatus.COMPLETE) & np.isnan(cell_area)
        codes[empty] = CoverageStatus.NONPOSITIVE_AREA
        cell_area[empty | (codes == CoverageStatus.NONPOSITIVE_AREA)] = 0
        cell_area[codes == CoverageStatus.INCOMPLETE] = np.nan
        usable = np.flatnonzero(codes == CoverageStatus.COMPLETE)
        coverage_area = np.full(polys.shape, np.nan, dtype=np.float64)
        coverage_area[codes == CoverageStatus.NONPOSITIVE_AREA] = 0
        status = np.full(polys.shape, SamplingStatus.INVALID_TARGET, dtype=np.uint8)
        status[usable] = SamplingStatus.PARTIAL if self._unknown else SamplingStatus.NO_CONTRIBUTION
        if self._unknown:
            codes[usable] = CoverageStatus.INCOMPLETE
        row_indices, source_indices, weights = [], [], []
        for tile in clip_targets(0, polys[usable], self._tree, None):
            block = usable[tile.start : tile.start + tile.size]
            coverage_area[block] = tile.covered_area_m2(np.arange(len(tile.cell), dtype=np.intp))
            rows = block[tile.cell]
            row_indices.extend(rows.tolist())
            source_indices.extend(self._source_indices[tile.footprint].tolist())
            if not self._unknown:
                status[rows] = SamplingStatus.OK
            cuts = np.flatnonzero(np.diff(tile.cell)) + 1
            for areas in np.split(tile.areas, cuts):
                if areas.size:
                    weights.extend(normalised_overlap_weights(areas.tolist()))
        matrix = csr_array(
            (np.array(weights, dtype=np.float64), (row_indices, source_indices)),
            shape=(polys.size, self._values.size),
        )
        return (
            matrix,
            status,
            AreaCoverage(
                coverage_area.reshape(shape), cell_area.reshape(shape), codes.reshape(shape)
            ),
        )


def _area_shape(grid: PixelFootprints | RasterGrid) -> tuple[int, int]:
    shape = grid.shape if isinstance(grid, RasterGrid) else grid.shape_rc
    if shape is None:
        raise ValueError("area resampling requires placed footprints or nominal raster cells")
    return shape


def row_bounds(target_rows: slice, size: int) -> tuple[int, int]:
    """Validate the common target-row slice at the interpolator boundary.

    Returns:
        Explicit start and exclusive stop.
    Raises:
        ValueError: The slice has non-unit stride, lacks explicit bounds or is out of range.
    """
    first, stop = target_rows.start, target_rows.stop
    if (
        type(first) is not int
        or type(stop) is not int
        or target_rows.step not in (None, 1)
        or not 0 <= first < stop <= size
    ):
        raise ValueError(
            "target rows must be an explicit, nonempty unit-step slice inside the grid"
        )
    return first, stop


def _check_block[P: Float](
    values: FloatDenseMatrix[P], codes: UInt8Vector, shape: tuple[int, int]
) -> None:
    require_float_dtype(values.dtype)
    if values.shape != shape or codes.shape != (prod(shape),) or codes.dtype != np.uint8:
        raise ValueError("interpolated values and uint8 statuses must align to the target slice")
    if np.any(codes > SamplingStatus.INVALID_TARGET):
        raise ValueError("interpolator returned an unsupported status code")
    values = values.ravel()
    known = codes == SamplingStatus.OK
    failed = ~known & (codes != SamplingStatus.PARTIAL)
    if (
        np.isinf(values).any()
        or np.isnan(values[known]).any()
        or not np.isnan(values[failed]).all()
    ):
        raise ValueError("interpolated values must agree with their statuses")


def _require_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("grid shape must contain two positive integers")
    return shape[0], shape[1]


def _snapshot[A: np.ndarray](array: A) -> A:
    out = array.copy(order="C")
    out.setflags(write=False)
    return out
