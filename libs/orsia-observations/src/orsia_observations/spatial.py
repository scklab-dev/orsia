"""Resample band values and available capabilities on an explicit target placement."""

from math import prod
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_array, vstack

from orsia_foundations.measurement import MeasurementSpace
from orsia_geometry.grids import RasterGrid
from orsia_geometry.sampling import AreaOverlap, LinearInterpolator
from orsia_geometry.sampling import resample as sample_values
from orsia_instrument.reads import MeasurementStatus

from .bands import BandImage
from .measure import ErrorAssumption, ReadProjection, compose_response, project_errors
from .temporal_support import mapped_support

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import FloatDenseMatrix, MaskRC
    from orsia_geometry.footprints import AreaCoverage, PixelFootprints
    from orsia_geometry.sampling import Interpolator

    from .placement import ImagePlacement


_STATUS = np.array(
    [
        MeasurementStatus.VALID,
        MeasurementStatus.OUTSIDE_DOMAIN,
        MeasurementStatus.SOURCE_GAP,
        MeasurementStatus.MASKED_SOURCE,
        MeasurementStatus.AMBIGUOUS,
        MeasurementStatus.INCOMPLETE_SUPPORT,
        MeasurementStatus.NO_CONTRIBUTION,
        MeasurementStatus.INVALID_GEOMETRY,
    ],
    dtype=np.uint8,
)


def resample(
    band: BandImage,
    *,
    target: ImagePlacement,
    method: Callable[[FloatDenseMatrix, MaskRC], Interpolator],
    source_admit_rc: MaskRC | None = None,
) -> BandImage:
    """Prepare `method` on this band's values and admission and sample the target frame.

    The caller aligns the geometry retained by `method` to `band` and `target`. An
    optional `source_admit_rc` restricts the band admission. Only a fixed linear
    interpolator can transfer the available response, errors, flags and time support.
    A nonzero linear contributor with incomplete support marks its output row
    incomplete without changing the value or admission. Without contributor
    information, the interpolator's sampling status does not establish source quality.

    Returns:
        A band in source precision on the same `target` instance.
    Raises:
        ValueError: Admission, interpolator shapes or values and coefficients disagree.
    """
    admit = band.valid_rc
    if source_admit_rc is not None:
        if source_admit_rc.dtype != np.bool_ or source_admit_rc.shape != admit.shape:
            raise ValueError("additional admission must be a Boolean mask of the source shape")
        admit = admit & source_admit_rc
        admit.setflags(write=False)
    interpolator = method(band.values_rc, admit)
    shape = target.shape_rc
    if interpolator.source_shape != admit.shape or interpolator.target_shape != shape:
        raise ValueError("interpolator must match the source and target placement shapes")
    values, codes = sample_values(interpolator)
    if values.dtype != band.values_rc.dtype:
        raise ValueError("resampling must preserve the source value dtype")
    valid = np.isfinite(values)
    status = _STATUS[codes].reshape(shape)
    flags = np.zeros(shape, dtype=np.uint32)
    response = errors = support = projection = None
    if isinstance(interpolator, LinearInterpolator):
        matrix = _validated_operator(interpolator, valid, admit, band.values_rc, values)
        if (native := band.read_projection) is not None:
            projection = ReadProjection(native.sources, matrix @ native.weights)
        rows = np.flatnonzero(valid.ravel())
        output = MeasurementSpace(("row", "column"), shape, band.quantity, band.unit)
        selected = cast("csr_array", matrix[rows, :])
        response = compose_response(
            ((band.space, band.response),), output, selected, output_positions=rows
        )
        errors = project_errors(
            band.errors,
            output,
            selected,
            output_positions=rows,
            assumptions=frozenset(ErrorAssumption),
        )
        flags = mapped_flags(matrix, band.flags_rc.ravel()).reshape(shape)
        support = mapped_support(matrix, ((band.temporal_support, admit.size),))
        partial = band.status_rc.ravel() == MeasurementStatus.INCOMPLETE_SUPPORT
        partial_weights = cast("csr_array", matrix[:, partial])
        status.ravel()[np.diff(partial_weights.indptr) > 0] = MeasurementStatus.INCOMPLETE_SUPPORT
    return BandImage(
        band.quantity,
        band.unit,
        values,
        valid,
        flags,
        status,
        target,
        support,
        response,
        errors,
        projection,
    )


def resample_by_overlap(
    band: BandImage,
    *,
    source: PixelFootprints | RasterGrid,
    target: ImagePlacement,
    area_crs: str,
    target_cells: PixelFootprints | None = None,
    source_admit_rc: MaskRC | None = None,
) -> tuple[BandImage, AreaCoverage]:
    """Resample intensive values and report coverage on the same target placement.

    Explicit `target_cells` take precedence over a nominal raster in the target
    placement. The caller aligns source and target contours with their placements.
    The value, projected capabilities and coverage use the same source admission.

    Returns:
        The resampled band and coverage in target row/column order.
    Raises:
        ValueError: A target lacks nominal or explicit cells, the source raster
            differs from the band's raster, or the area inputs violate the
            interpolation contract.
    """
    if isinstance(source, RasterGrid) and isinstance(band.placement.grid, RasterGrid):
        if source != band.placement.grid:
            raise ValueError("source raster must match the band's raster placement")
    if target_cells is not None:
        cells = target_cells
    elif isinstance(target.grid, RasterGrid):
        cells = target.grid
    else:
        raise ValueError("area resampling requires explicit target cells or a target raster")
    prepared = None

    def method(values: FloatDenseMatrix, admit: MaskRC) -> AreaOverlap:
        nonlocal prepared
        prepared = AreaOverlap(values, admit=admit, source=source, target=cells, area_crs=area_crs)
        return prepared

    output = resample(band, target=target, method=method, source_admit_rc=source_admit_rc)
    assert prepared is not None
    return output, prepared.coverage(slice(0, target.shape_rc[0]))


def _validated_operator(
    interpolator: LinearInterpolator,
    valid: MaskRC,
    admit: MaskRC,
    source: FloatDenseMatrix,
    output: FloatDenseMatrix,
) -> csr_array:
    rows, cols = interpolator.target_shape
    step = max(1, 8192 // cols)
    blocks = []
    for first in range(0, rows, step):
        stop = min(first + step, rows)
        w = interpolator.coefficients(slice(first, stop))
        if (
            not isinstance(w, csr_array)
            or w.dtype != np.float64
            or w.shape != ((stop - first) * cols, prod(interpolator.source_shape))
        ):
            raise ValueError("linear interpolator must return aligned float64 CSR coefficients")
        coo = w.tocoo(copy=True)
        w = csr_array((coo.data, (coo.row, coo.col)), shape=w.shape)
        w.eliminate_zeros()
        if not np.isfinite(w.data).all() or not admit.ravel()[w.indices].all():
            raise ValueError("coefficients must be finite and use only admitted contributors")
        present = np.diff(w.indptr) > 0
        if np.any(present != valid[first:stop].ravel()):
            raise ValueError("only finite interpolated values may have nonempty coefficient rows")
        result = w @ source.ravel()
        if not np.allclose(
            result[present],
            output[first:stop].ravel()[present],
            rtol=8 * np.finfo(output.dtype).eps,
            atol=0,
        ):
            raise ValueError("interpolation coefficients must reproduce the finite values")
        blocks.append(w)
    return cast("csr_array", vstack(blocks, format="csr"))


def mapped_flags(
    matrix: csr_array, source: np.ndarray[tuple[int], np.dtype[np.uint32]]
) -> np.ndarray[tuple[int], np.dtype[np.uint32]]:
    """Reduce read flags over the effective columns of each operator row.

    Returns:
        A flag vector on the row axis. Empty rows carry zero.
    """
    output = np.zeros(matrix.indptr.size - 1, dtype=np.uint32)
    for row in np.flatnonzero(np.diff(matrix.indptr)):
        indices = matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]]
        output[row] = np.bitwise_or.reduce(source[indices])
    return output
