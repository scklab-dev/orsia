"""Sample a geolocated image at the centres of a map raster."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, overload

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.precision import Float
from orsia_geometry.remap.contributions import IndexedContribution
from orsia_geometry.remap.grids.affine import (
    prepare_wgs84_transform,
    project_wgs84_centres,
    raster_centres_xy,
    wgs84_centres,
)
from orsia_geometry.remap.image.coordinates import ImageCoordinates
from orsia_geometry.remap.raster import Raster
from orsia_geometry.remap.status import RemapStatus

if TYPE_CHECKING:
    from orsia_geometry.remap.grids.affine import RasterGrid
    from orsia_geometry.remap.image.geolocated import GeolocatedImage2D


class ProjectedInterpolator(Protocol):
    """Build a value-only interpolator after projection into the destination CRS."""

    def __call__(
        self,
        source_xy: NDArray[np.float64],
        values: NDArray[Float],
        valid: NDArray[np.bool_],
        /,
    ) -> Callable[[NDArray[np.float64]], NDArray[Float]]:
        """Build an evaluator from arrays in native (row, column) order.

        `source_xy` has shape `(R, C, 2)` with x/y in destination CRS units and NaN
        pairs for unusable positions. `values` and `valid` have shape `(R, C)`;
        use values only where `valid` is true (finite position and valid value).
        All three arrays are read-only. Determine support using this source lattice.

        Returns:
            An evaluator taking batches of finite `(N, 2)` destination x/y positions.
            Return an `(N,)` float32 or float64 array: values in the source unit,
            with NaN for targets outside the evaluator's support. Each target's
            result must be independent of batching. No lineage is inferred.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class ImageStencils:
    """Coefficients used for successful image samples, in native C order.

    Attributes:
        source_shape: Source image (row, column) shape.
        target_shape: Target image (row, column) shape.
        _indices: Owned, read-only flat source indices, one row per target in C order.
        _weights: Owned, read-only float64 coefficients, aligned with `_indices`.
            Zero marks an unused entry.
    """

    source_shape: tuple[int, int]
    target_shape: tuple[int, int]
    _indices: NDArray[np.intp] = field(repr=False)
    _weights: NDArray[np.float64] = field(repr=False)

    def contributors(self, row: int, column: int) -> tuple[IndexedContribution, ...]:
        """Return nonzero terms in C order, or no terms for an unsuccessful target.

        Returns:
            Image interpolation weights with `overlap_m2` always None.
        Raises:
            IndexError: An index outside the raster, including negative indices.
        """
        nrow, ncol = self.target_shape
        if not (0 <= row < nrow and 0 <= column < ncol):
            raise IndexError("raster index out of range")
        k = row * ncol + column
        return tuple(
            IndexedContribution(int(i), float(w))
            for i, w in zip(self._indices[k], self._weights[k], strict=True)
            if w != 0
        )


@dataclass(frozen=True, slots=True, eq=False)
class ImageSamples[P: Float]:
    """Samples of native values at reference centres.

    Attributes:
        values: Read-only float32 or float64 samples, in reference (row, column) order.
            NaN marks a failed sample. Precision and units follow the native values.
        status: Read-only int8 `RemapStatus` codes aligned with `values`.
        stencils: Exact interpolation terms when requested, otherwise None.
    """

    values: NDArray[P]
    status: NDArray[np.int8]
    stencils: ImageStencils | None


@overload
def resample_geolocated_image[P: Float](
    image: GeolocatedImage2D[P],
    grid: RasterGrid,
    *,
    method: Literal["bilinear", "nearest"] | ProjectedInterpolator = "bilinear",
    with_stencils: Literal[False] = False,
    target_batch_size: int = 4096,
) -> Raster[RasterGrid, P]: ...


@overload
def resample_geolocated_image[P: Float](
    image: GeolocatedImage2D[P],
    grid: RasterGrid,
    *,
    method: Literal["bilinear", "nearest"] = "bilinear",
    with_stencils: Literal[True],
    target_batch_size: int = 4096,
) -> tuple[Raster[RasterGrid, P], ImageStencils]: ...


@overload
def resample_geolocated_image[P: Float](
    image: GeolocatedImage2D[P],
    grid: RasterGrid,
    *,
    method: Literal["bilinear", "nearest"] = "bilinear",
    with_stencils: bool,
    target_batch_size: int = 4096,
) -> Raster[RasterGrid, P] | tuple[Raster[RasterGrid, P], ImageStencils]: ...


def resample_geolocated_image[P: Float](
    image: GeolocatedImage2D[P],
    grid: RasterGrid,
    *,
    method: Literal["bilinear", "nearest"] | ProjectedInterpolator = "bilinear",
    with_stencils: bool = False,
    target_batch_size: int = 4096,
) -> Raster[RasterGrid, P] | tuple[Raster[RasterGrid, P], ImageStencils]:
    """Sample an image at target map pixel centres.

    For built-in methods, transform each target centre to WGS84 and invert the source's
    bilinear horizontal
    coordinate table. Valid adjacent centres define cells, edges and individual
    points; the table uses locally unwrapped longitude. The operation uses no
    altitude or vertical reference. Only a unique native coordinate is sampled.
    Coordinates within 1e-8 native pixels of integer centres are snapped to those
    centres. All nonzero neighbours must be radiometrically valid; no extrapolation
    or renormalization. Nearest selects the closest centre in native pixel coordinates;
    ties round toward the larger row or column.

    A caller-supplied method receives source centres projected into the destination
    CRS and evaluates its interpolator on target centres in the same CRS. In a
    geographic grid, source centres use equivalent longitudes on the native grid
    branch when needed, including for centres outside the raster. The interpolator's
    support policy controls gaps, CRS seams, duplicate positions and extrapolation. A NaN
    evaluation gives `RemapStatus.OUT_OF_FIELD`. Nonfinite target positions give
    `RemapStatus.INDETERMINATE` without calling the evaluator for those positions.

    For built-in methods, a target with no matching source position is `RemapStatus.OUT_OF_FIELD`,
    including gaps in geolocation. Multiple native positions give `RemapStatus.AMBIGUOUS`.
    A coordinate-local CRS failure or polar target gives `RemapStatus.INDETERMINATE`.
    An invalid required value gives `RemapStatus.INVALID_SAMPLE`. Exact polar source centres
    have no horizontal support.

    Args:
        image: Native values and WGS84 latitude and longitude at their pixel centres.
            Accepts a `GeolocatedImage2D` or its subclass `GeolocatedImage3D`.
        grid: Target horizontal CRS, affine transform and raster shape.
        method: `"bilinear"` (default), `"nearest"`, or a projected interpolator factory.
        with_stencils: Return the interpolation coefficients alongside the raster.
            Available only for built-in methods.
        target_batch_size: Maximum number of target pixels per batch (default 4096).
            A positive Python integer.
    Returns:
        The sampled raster, optionally with its exact nonzero interpolation terms.
        Interpolation uses float64; the raster stores the result in `image.values.dtype`.
    Raises:
        ValueError: The method, batch size or projected evaluation is invalid, stencils
            were requested for a projected interpolator, adjacent valid native centres span at
            least half a longitude turn, or the target CRS transformation fails for a
            reason other than a coordinate-local error, such as an unavailable PROJ grid.
        FloatingPointError: An interpolated value is not representable.
    """
    if (
        isinstance(target_batch_size, bool)
        or not isinstance(target_batch_size, int)
        or target_batch_size < 1
    ):
        raise ValueError("target_batch_size must be a positive Python integer")
    if callable(method):
        if with_stencils:
            raise ValueError("a projected interpolator does not provide interpolation stencils")
        return _resample_projected(image, grid, method, target_batch_size)
    _term_count(method)
    coordinates = ImageCoordinates.from_centres(
        image.latitude_rad, image.longitude_rad, image.geolocation_valid
    )
    transformer = prepare_wgs84_transform(grid)
    source_shape = (image.values.shape[0], image.values.shape[1])
    n = grid.shape[0] * grid.shape[1]
    output = np.empty(n, dtype=image.values.dtype)
    status = np.empty(n, dtype=np.int8)
    retained = _allocate_stencils(source_shape, grid.shape, method) if with_stencils else None
    for start in range(0, n, target_batch_size):
        span = slice(start, min(start + target_batch_size, n))
        lat, lon, transformed = wgs84_centres(
            grid, transformer, np.arange(span.start, span.stop, dtype=np.intp)
        )
        located, rc = coordinates.locate(lat, lon, transformed)
        output[span] = _sample(image.values, image.valid, located, rc, method, retained, start)
        status[span] = located
    result = _raster(image, grid, output, status)
    if retained is None:
        return result
    _freeze_stencils(retained)
    return result, retained


def sample_on_reference[P: Float](
    values: NDArray[P],
    valid: NDArray[np.bool_],
    source_rc: NDArray[Float],
    *,
    method: Literal["bilinear", "nearest"] = "bilinear",
    with_stencils: bool = False,
) -> ImageSamples[P]:
    """Sample a native image using a precomputed reference-to-source pixel map.

    Args:
        values: Nonempty 2D float32 or float64 image in native (row, column) order.
        valid: Aligned Boolean mask. Valid values must be finite.
        source_rc: Float32 or float64 map of shape `(R, C, 2)` in reference order.
            The last axis gives native fractional (row, column) coordinates, where
            integers address pixel centres. Nonfinite coordinates mark unusable mappings.
        method: `"bilinear"` (default) or `"nearest"`. Nearest ties round toward the
            larger row or column. Both require valid values at all nonzero terms.
        with_stencils: Retain the exact source indices and coefficients used.
    Returns:
        Samples and statuses. Nonfinite coordinates give `INDETERMINATE`, finite
        coordinates outside the native centre rectangle give `OUT_OF_FIELD`, and
        a missing required value gives `INVALID_SAMPLE`. There is no extrapolation.
    Raises:
        ValueError: Input arrays or method do not satisfy the sampling contract.
        FloatingPointError: An interpolated value is not representable.
    """
    _term_count(method)
    if (
        values.ndim != 2
        or not all(values.shape)
        or values.dtype.type not in (np.float32, np.float64)
        or valid.shape != values.shape
        or valid.dtype != np.bool_
        or source_rc.ndim != 3
        or source_rc.shape[2] != 2
        or source_rc.dtype.type not in (np.float32, np.float64)
    ):
        raise ValueError("expected a 2D float image, aligned Boolean mask and (R, C, 2) float map")
    if not np.isfinite(values[valid]).all():
        raise ValueError("valid source values must be finite")
    shape = (values.shape[0], values.shape[1])
    target = (source_rc.shape[0], source_rc.shape[1])
    rc = source_rc.reshape(-1, 2).astype(np.float64, copy=False)
    status = np.full(rc.shape[0], RemapStatus.OUT_OF_FIELD, dtype=np.int8)
    status[~np.isfinite(rc).all(axis=1)] = RemapStatus.INDETERMINATE
    status[((rc >= 0) & (rc <= np.asarray(shape, dtype=np.intp) - 1)).all(axis=1)] = RemapStatus.OK
    retained = _allocate_stencils(shape, target, method) if with_stencils else None
    output = _sample(values, valid, status, rc, method, retained, 0).reshape(target)
    output.setflags(write=False)
    status.setflags(write=False)
    if retained is not None:
        _freeze_stencils(retained)
    return ImageSamples(output, status.reshape(target), retained)


def _raster[P: Float](
    image: GeolocatedImage2D[P], grid: RasterGrid, output: NDArray[P], status: NDArray[np.int8]
) -> Raster[RasterGrid, P]:
    output.setflags(write=False)
    status.setflags(write=False)
    return Raster(
        grid, image.quantity, image.unit, output.reshape(grid.shape), status.reshape(grid.shape)
    )


def _resample_projected[P: Float](
    image: GeolocatedImage2D[P], grid: RasterGrid, method: ProjectedInterpolator, batch_size: int
) -> Raster[RasterGrid, P]:
    lat = image.latitude_rad.astype(np.float64, copy=False)
    lon = image.longitude_rad.astype(np.float64, copy=False)
    usable = image.geolocation_valid & (np.abs(lat) < np.pi / 2)
    xy = np.full((*image.values.shape, 2), np.nan, dtype=np.float64)
    if usable.any():
        xy[usable] = project_wgs84_centres(grid, lat[usable], lon[usable])
    valid = image.valid & np.isfinite(xy).all(axis=-1)
    n = grid.shape[0] * grid.shape[1]
    output = np.full(n, np.nan, dtype=image.values.dtype)
    status = np.full(n, RemapStatus.OUT_OF_FIELD, dtype=np.int8)
    xy.setflags(write=False)
    valid.setflags(write=False)
    evaluate = method(xy, image.values, valid) if valid.any() else None
    for start in range(0, n, batch_size):
        ids = np.arange(start, min(start + batch_size, n), dtype=np.intp)
        target = raster_centres_xy(grid, ids)
        finite = np.isfinite(target).all(axis=1)
        status[ids[~finite]] = RemapStatus.INDETERMINATE
        if evaluate is None or not finite.any():
            continue
        result = evaluate(target[finite])
        if (
            not isinstance(result, np.ndarray)
            or result.shape != (np.count_nonzero(finite),)
            or result.dtype.type not in (np.float32, np.float64)
            or np.isinf(result).any()
        ):
            raise ValueError("projected interpolation must return one float or NaN per target")
        with np.errstate(over="raise"):
            output[ids[finite]] = result.astype(image.values.dtype, copy=False)
        status[ids[finite][np.isfinite(result)]] = RemapStatus.OK
    return _raster(image, grid, output, status)


def _term_count(method: Literal["bilinear", "nearest"]) -> int:
    if method == "nearest":
        return 1
    if method == "bilinear":
        return 4
    raise ValueError("method must be 'bilinear' or 'nearest' for native sampling")


def _allocate_stencils(
    shape: tuple[int, int], target: tuple[int, int], method: Literal["bilinear", "nearest"]
) -> ImageStencils:
    table_shape = (target[0] * target[1], _term_count(method))
    return ImageStencils(
        shape, target, np.zeros(table_shape, dtype=np.intp), np.zeros(table_shape, dtype=np.float64)
    )


def _freeze_stencils(stencils: ImageStencils) -> None:
    stencils._indices.setflags(write=False)
    stencils._weights.setflags(write=False)


def _sample[P: Float](
    values: NDArray[P],
    valid: NDArray[np.bool_],
    status: NDArray[np.int8],
    rc: NDArray[np.float64],
    method: Literal["bilinear", "nearest"],
    retained: ImageStencils | None,
    start: int,
) -> NDArray[P]:
    located = status == RemapStatus.OK
    locations = np.flatnonzero(located)
    rows, cols, weights = _point_terms(rc[located], (values.shape[0], values.shape[1]), method)
    required = weights != 0
    accepted = (valid[rows, cols] | ~required).all(axis=1)
    status[locations[~accepted]] = RemapStatus.INVALID_SAMPLE
    locations = locations[accepted]
    weights = weights[accepted]
    rows, cols = rows[accepted], cols[accepted]
    operands = values[rows, cols].astype(np.float64, copy=False)
    operands = np.where(required[accepted], operands, np.float64(0))
    with np.errstate(over="ignore", invalid="ignore"):
        interpolated = np.sum(operands * weights, axis=1)
    if not np.isfinite(interpolated).all():
        raise FloatingPointError("interpolated native value is not representable")
    output = np.full(rc.shape[0], np.nan, dtype=values.dtype)
    with np.errstate(over="raise"):
        output[locations] = interpolated.astype(values.dtype, copy=False)
    if retained is not None:
        retained._weights[start + locations] = weights
        retained._indices[start + locations] = rows * values.shape[1] + cols
    return output


def _point_terms(
    points: NDArray[np.float64],
    shape: tuple[int, int],
    method: Literal["bilinear", "nearest"],
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    if method == "bilinear":
        return _bilinear_terms(points, shape)
    base = np.floor(points)
    nearest = (base + (points - base >= 0.5)).astype(np.intp)
    rows, cols = nearest[:, :1], nearest[:, 1:]
    return rows, cols, np.ones(rows.shape, dtype=np.float64)


def _bilinear_terms(
    rc: NDArray[np.float64],
    shape: tuple[int, int],
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    base = np.floor(rc)
    lower = base.astype(np.intp)
    upper = np.minimum(lower + 1, np.asarray(shape, dtype=np.intp) - 1)
    r, c = (rc - base).T
    rows = np.stack((lower[:, 0], lower[:, 0], upper[:, 0], upper[:, 0]), axis=1)
    cols = np.stack((lower[:, 1], upper[:, 1], lower[:, 1], upper[:, 1]), axis=1)
    weights = np.stack(((1 - r) * (1 - c), (1 - r) * c, r * (1 - c), r * c), axis=1)
    return rows, cols, weights
