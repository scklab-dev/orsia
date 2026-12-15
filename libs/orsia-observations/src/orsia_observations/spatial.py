"""Resample band values and available capabilities on an explicit target placement."""

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_array, vstack

from orsia_foundations.measurement import MeasurementSpace
from orsia_geometry.sampling import CoverageInterpolator, LinearInterpolator
from orsia_geometry.sampling import resample as sample_values
from orsia_instrument.bands import BandImage
from orsia_instrument.measure import (
    ErrorAssumption,
    ReadProjection,
    compose_response,
    project_errors,
)
from orsia_instrument.reads import MeasurementStatus

from .temporal_support import mapped_support

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, MaskRC
    from orsia_geometry.footprints import AreaCoverage
    from orsia_geometry.sampling import InterpolationMethod
    from orsia_instrument.placement import ImagePlacement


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


@dataclass(frozen=True, slots=True, eq=False)
class ResamplingResult:
    """Resampled measurements and optional coverage in target row and column order.

    Attributes:
        band: Band on the requested placement, in source units and precision.
        coverage: Target cell and union areas in square metres, or `None` for
            methods without area coverage. An unknown fraction is `NaN`.
    """

    band: BandImage
    coverage: AreaCoverage | None


def resample(
    band: BandImage,
    *,
    target: ImagePlacement,
    interpolator: InterpolationMethod,
    source_admit_rc: MaskRC | None = None,
) -> ResamplingResult:
    """Sample `band` on `target` with the geometry configured by `interpolator`.

    Align maps and explicit footprints with their respective image placements.
    The optional Boolean `source_admit_rc` restricts `band.valid_rc` for values,
    coefficients and coverage alike. Only a fixed linear
    interpolator can transfer the available response, errors, flags and time support.
    A nonzero linear contributor with incomplete support marks its output row
    incomplete without changing the value or admission. Without contributor
    information, the interpolator's sampling status does not establish source quality.

    Returns:
        The band on the same `target` instance and coverage when available.
    Raises:
        ValueError: Invalid geometry or admission, inconsistent shapes or precision,
            or coefficients that disagree with the admission or sampled values.
    """
    admit = band.valid_rc
    if source_admit_rc is not None:
        if source_admit_rc.dtype != np.bool_ or source_admit_rc.shape != admit.shape:
            raise ValueError("additional admission must be a Boolean mask of the source shape")
        admit = admit & source_admit_rc
        admit.setflags(write=False)
    prepared = interpolator.prepare(
        band.values_rc, admit=admit, source_grid=band.placement.grid, target_grid=target.grid
    )
    shape = target.shape_rc
    if prepared.source_shape != admit.shape or prepared.target_shape != shape:
        raise ValueError("interpolator must match the source and target placement shapes")
    values, codes = sample_values(prepared)
    if values.dtype != band.values_rc.dtype:
        raise ValueError("resampling must preserve the source value dtype")
    valid = np.isfinite(values)
    status = _STATUS[codes].reshape(shape)
    flags = np.zeros(shape, dtype=np.uint32)
    response = errors = support = projection = None
    if isinstance(prepared, LinearInterpolator):
        matrix = _validated_operator(prepared, valid, admit, band.values_rc, values)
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
    coverage = None
    if isinstance(prepared, CoverageInterpolator):
        coverage = prepared.coverage(slice(0, shape[0]))
        if coverage.status_rc.shape != shape:
            raise ValueError("coverage must match the target placement shape")
    output_band = BandImage(
        values,
        valid,
        flags,
        status,
        target,
        support,
        response,
        errors,
        projection,
        band_id=band.band_id,
    )
    return ResamplingResult(output_band, coverage)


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
