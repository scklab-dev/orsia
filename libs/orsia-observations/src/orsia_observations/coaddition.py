"""Combine aligned bands with explicit weights on a shared placement."""

from math import isfinite, prod
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.precision import require_float_dtype
from orsia_geometry.sampling import row_bounds
from orsia_instrument.bands import BandImage
from orsia_instrument.measure import (
    ErrorAssumption,
    MeasurementErrors,
    ReadProjection,
    compose_response,
    project_errors,
    stack_read_projections,
)
from orsia_instrument.reads import MeasurementStatus

from .spatial import mapped_flags
from .temporal_support import mapped_support

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from orsia_foundations.arrays import FloatDenseMatrix, FloatVector, IndexVector, MaskRC
    from orsia_foundations.covariance import Covariance
    from orsia_foundations.indexing import Positions
    from orsia_instrument.placement import ImagePlacement


type _Weight = float | FloatDenseMatrix


def coadd_coefficients(
    placement: ImagePlacement,
    inputs: Sequence[tuple[MaskRC, _Weight]],
    target_rows: slice,
) -> csr_array:
    """Normalize explicit weights over admitted values on one shared image frame.

    Masks and array weights use the shape of `placement`. `target_rows` is a nonempty
    unit-step slice; columns always cover full input bands in sequence order and then
    C order. A positive weight on a masked input does not contribute.

    Returns:
        Float64 CSR coefficients for the requested target rows. Empty rows have no value.
    Raises:
        ValueError: Inputs, masks, slice bounds or weights are invalid.
    """
    if not inputs:
        raise ValueError("coaddition requires at least one pair of admission and weights")
    rows, cols = placement.shape_rc
    start, stop = row_bounds(target_rows, rows)
    q = np.stack(
        [_weight_block(admit, weight, placement.shape_rc, target_rows) for admit, weight in inputs]
    )
    q = q.reshape(len(inputs), -1)
    largest = q.max(axis=0)
    calculated = largest > 0
    q[:, calculated] /= largest[calculated]
    q[:, calculated] /= q[:, calculated].sum(axis=0)
    item, cell = np.nonzero(q)
    columns = item * rows * cols + start * cols + cell
    return csr_array(
        (q[item, cell], (cell, columns)), shape=((stop - start) * cols, len(inputs) * rows * cols)
    )


def coadd(
    inputs: Sequence[tuple[BandImage, _Weight]],
    *,
    covariance_provider: Callable[[Positions], Covariance | None] | None = None,
) -> BandImage:
    """Average already aligned bands with the supplied per-cell or scalar weights.

    Each band must share the same placement instance and band identifier. The caller
    establishes physical and temporal compatibility and supplies any cross-band error
    terms through `covariance_provider`, on the concatenated aligned value axis.

    Returns:
        Band on the original placement, with response and propagated errors when known.
    Raises:
        ValueError: Inputs are empty, weights or spatial alignment are invalid, or
            contributing temporal supports use different epochs.
    """
    if not inputs:
        raise ValueError("coaddition requires at least one band")
    first = inputs[0][0]
    bands = tuple(band for band, _ in inputs)
    if any(b.placement is not first.placement or b.band_id != first.band_id for b in bands):
        raise ValueError("coaddition requires the same placement and band identifier")
    shape = first.placement.shape_rc
    matrix = coadd_coefficients(
        first.placement,
        tuple((b.valid_rc, w) for b, w in inputs),
        slice(0, shape[0]),
    )
    present = np.diff(matrix.indptr) > 0
    admitted = np.flatnonzero(present)
    y = np.concatenate(tuple(b.values_rc.ravel() for b in bands))
    result = np.full(prod(shape), np.nan, dtype=y.dtype)
    w = cast("csr_array", matrix[admitted, :])
    with np.errstate(over="raise", invalid="raise"):
        result[present] = w @ y
    if not np.isfinite(result[present]).all():
        raise ValueError("coadded values must be finite")
    response = compose_response(
        tuple((b.space, b.response) for b in bands), first.space, w, output_positions=admitted
    )
    errors = _coadd_errors(bands, covariance_provider, w, admitted)
    flags = mapped_flags(matrix, np.concatenate(tuple(b.flags_rc.ravel() for b in bands)))
    partial = np.concatenate(
        tuple(b.status_rc.ravel() == MeasurementStatus.INCOMPLETE_SUPPORT for b in bands)
    )
    status = np.full(present.size, MeasurementStatus.NO_CONTRIBUTION, dtype=np.uint8)
    status[present] = MeasurementStatus.VALID
    partial_weights = cast("csr_array", matrix[:, partial])
    status[np.diff(partial_weights.indptr) > 0] = MeasurementStatus.INCOMPLETE_SUPPORT
    temporal = mapped_support(matrix, tuple((b.temporal_support, prod(shape)) for b in bands))
    return BandImage(
        result.reshape(shape),
        present.reshape(shape),
        flags.reshape(shape),
        status.reshape(shape),
        first.placement,
        temporal,
        response,
        errors,
        _coadd_projection(bands, matrix),
        band_id=first.band_id,
    )


def _coadd_projection(bands: tuple[BandImage, ...], matrix: csr_array) -> ReadProjection | None:
    size = matrix.shape[0]
    used = np.unique(matrix.indices // size)
    if not used.size:
        return None
    parts = []
    for i in used:
        projection = bands[i].read_projection
        if projection is None:
            return None
        parts.append(projection)
    joined = stack_read_projections(parts)
    if len(used) != len(bands):
        matrix = cast("csr_array", matrix[:, np.repeat(np.isin(np.arange(len(bands)), used), size)])
    return ReadProjection(joined.sources, matrix @ joined.weights)


def _weight_block(
    admit: MaskRC, weight: _Weight, shape: tuple[int, int], rows: slice
) -> FloatDenseMatrix[np.float64]:
    if admit.shape != shape or admit.dtype != np.bool_:
        raise ValueError("coaddition admission must be a Boolean mask of the placement shape")
    if isinstance(weight, np.ndarray):
        require_float_dtype(weight.dtype)
        if weight.shape != shape or not (np.isfinite(weight) & (weight >= 0)).all():
            raise ValueError("array weights must match the placement and be finite and nonnegative")
        weight = weight[rows]
    elif not isfinite(weight) or weight < 0:
        raise ValueError("scalar weights must be finite and nonnegative")
    return np.where(admit[rows], weight, 0).astype(np.float64, copy=False)


def _coadd_errors(
    bands: tuple[BandImage, ...],
    supplied: Callable[[Positions], Covariance | None] | None,
    weights: csr_array,
    admitted: IndexVector,
) -> MeasurementErrors | None:
    size = prod(bands[0].placement.shape_rc)
    parts = tuple(b.errors for b in bands)
    used = set(map(int, weights.indices // size))
    biases = {k: part.signed_bias for k, part in enumerate(parts) if k in used and part is not None}
    bias: FloatVector | None = None
    if used and biases.keys() == used and all(b is not None for b in biases.values()):
        bias = np.zeros(len(bands) * size, dtype=np.float64)
        for k, b in biases.items():
            assert b is not None
            bias[k * size : (k + 1) * size] = b
    assumptions = frozenset({ErrorAssumption.FIXED_ADMISSION, ErrorAssumption.FIXED_WEIGHTS}).union(
        *(p.assumptions for k, p in enumerate(parts) if k in used and p is not None)
    )

    def one_band(columns: Positions) -> Covariance | None:
        if not len(columns):
            return None
        item = int(columns[0]) // size
        local = np.asarray(columns, dtype=np.intp) - item * size
        if np.any((local < 0) | (local >= size)):
            return None
        errors = parts[item]
        if errors is None or errors.covariance_provider is None:
            return None
        return errors.covariance_provider(local)

    has_provider = any(
        p.covariance_provider is not None
        for k, p in enumerate(parts)
        if k in used and p is not None
    )
    provider = supplied if supplied is not None else one_band if has_provider else None
    output = bands[0].space
    source = MeasurementSpace(("position",), (len(bands) * size,), output.quantity, output.unit)
    return project_errors(
        MeasurementErrors(source, bias, provider, assumptions),
        output,
        weights,
        output_positions=admitted,
    )
