"""Compose measurement responses and associate numerical errors with their value space."""

from dataclasses import dataclass
from enum import Enum
from math import prod
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_array, vstack

from orsia_foundations.covariance import propagate, propagate_bias
from orsia_foundations.indexing import checked_positions
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.radiometry import PredictionStatus

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from orsia_foundations.arrays import (
        Float64Vector,
        FloatDenseMatrix,
        FloatVector,
        IndexVector,
        MaskVector,
        UInt8Vector,
    )
    from orsia_foundations.covariance import Covariance
    from orsia_foundations.indexing import Positions
    from orsia_foundations.measurement import MeasurementResponse, MeasurementSpace
    from orsia_foundations.radiometry import PupilRadiance
    from orsia_instrument.reads import CalibratedReads


type _Source = tuple[MeasurementSpace, MeasurementResponse | None]


@dataclass(frozen=True, slots=True, eq=False)
class ReadProjection:
    """Fixed linear map from calibrated reads to a product's measurement axis.

    Attributes:
        sources: Distinct calibrated products by identity. Each supplies its full
            native axis, including its schedule, read IDs and calibration sensitivity.
        weights: Dimensionless float64 CSR snapshot. Rows follow the product and
            columns concatenate the sources in order. Treat the matrix as read-only.

    Raises:
        ValueError: Sources repeat, or coefficients are nonfinite or misaligned.
    """

    sources: tuple[CalibratedReads, ...]
    weights: csr_array

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("a projection needs distinct calibrated sources")
        width = sum(source.values.size for source in sources)
        matrix = _coefficients(self.weights, (self.weights.shape[0], width))
        for array in (matrix.data, matrix.indices, matrix.indptr):
            array.flags.writeable = False
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "weights", matrix)


def stack_read_projections(parts: Sequence[ReadProjection]) -> ReadProjection:
    """Join product rows on one native read axis for a joint Jacobian or covariance.

    Args:
        parts: Projections in the desired output order, with compatible units.
    Returns:
        Stacked rows. Each calibrated product appears once, in first occurrence order.
        Reusing the same instance identifies shared reads across products.
    Raises:
        ValueError: No projections were supplied.
    """
    if not parts:
        raise ValueError("supply at least one read projection")
    offsets: dict[CalibratedReads, int] = {}
    width = 0
    for part in parts:
        for source in part.sources:
            if source not in offsets:
                offsets[source] = width
                width += source.values.size
    blocks = []
    for part in parts:
        matrix = part.weights
        # Translate only occupied columns, even for a sparse selection on a long schedule.
        ends = np.cumsum([source.values.size for source in part.sources], dtype=np.intp)
        starts = np.array([offsets[source] for source in part.sources], dtype=np.intp)
        starts[1:] -= ends[:-1]
        owner = np.searchsorted(ends, matrix.indices, side="right")
        indices = matrix.indices + starts[owner]
        blocks.append(
            csr_array((matrix.data, indices, matrix.indptr), shape=(matrix.shape[0], width))
        )
    return ReadProjection(tuple(offsets), cast("csr_array", vstack(blocks, format="csr")))


class ErrorAssumption(Enum):
    """Processing properties held fixed when establishing error propagation."""

    FIXED_MAP = "fixed_map"
    FIXED_ADMISSION = "fixed_admission"
    FIXED_WEIGHTS = "fixed_weights"


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementErrors:
    """Bias and covariance on the flattened C-order axis of `space`.

    `signed_bias` is in the value unit and retained as a read-only snapshot. An optional
    `covariance_provider` returns covariance in squared value units, with both axes in
    requested order. Each capability can be unknown independently. `assumptions` describe
    the held-fixed steps of the propagation, when applicable.
    """

    space: MeasurementSpace
    signed_bias: FloatVector | None = None
    covariance_provider: Callable[[Positions], Covariance | None] | None = None
    assumptions: frozenset[ErrorAssumption] = frozenset()

    def __post_init__(self) -> None:
        if self.signed_bias is not None:
            bias = self.signed_bias
            require_float_dtype(bias.dtype)
            if bias.shape != (prod(self.space.shape),) or not np.isfinite(bias).all():
                raise ValueError("signed bias must be a finite vector on the full measurement axis")
            snapshot = bias.copy(order="C")
            snapshot.setflags(write=False)
            object.__setattr__(self, "signed_bias", snapshot)
        assumptions = frozenset(self.assumptions)
        if any(not isinstance(assumption, ErrorAssumption) for assumption in assumptions):
            raise ValueError("error assumptions must be ErrorAssumption members")
        object.__setattr__(self, "assumptions", assumptions)


def compose_response(
    inputs: Sequence[_Source],
    output: MeasurementSpace,
    weights: FloatDenseMatrix | csr_array,
    *,
    output_positions: Positions | None = None,
) -> MeasurementResponse | None:
    """Build a fixed linear response from ordered input spaces and optional responses.

    `weights` has one column per flattened C-order input position, concatenated in
    `inputs` order. Its rows follow `output_positions`, or the complete C-order `output`
    axis by default. The caller establishes the units and physical alignment. Only final
    nonzero coefficients require an available input; a defined empty row predicts zero.

    Returns:
        A response on `output`, or None if no requested row has an established operator.
    Raises:
        ValueError: Weights, indices or response axes are incompatible.
    """
    size = prod(output.shape)
    rows = (
        np.arange(size, dtype=np.intp)
        if output_positions is None
        else checked_positions(output_positions, size)
    )
    sources = tuple(inputs)
    domain = _input_domain(sources)
    matrix = _coefficients(weights, (rows.size, domain.size))
    unavailable = cast("csr_array", matrix[:, ~domain])
    established = np.diff(unavailable.indptr) == 0
    if not established.any():
        return None
    active = np.zeros(size, dtype=np.bool_)
    active[rows[established]] = True
    active.setflags(write=False)
    table_rows = np.full(size, -1, dtype=np.intp)
    table_rows[rows[established]] = np.flatnonzero(established)
    table_rows.setflags(write=False)
    return _ComposedResponse(output, active, matrix, table_rows, sources)


def project_errors(
    source: MeasurementErrors | None,
    output: MeasurementSpace,
    weights: FloatDenseMatrix | csr_array,
    *,
    output_positions: Positions | None = None,
    assumptions: frozenset[ErrorAssumption] = frozenset(),
) -> MeasurementErrors | None:
    """Project known errors from one source along the same rows as a fixed value operator.

    Bias is propagated in the output unit with zero placeholders at undefined positions.
    For covariance, the output provider only requests effective source columns, in their
    original order. A query containing an undefined position cannot establish covariance.

    Returns:
        Propagated capabilities and combined assumptions, or None without a known capability.
    """
    if source is None or (source.signed_bias is None and source.covariance_provider is None):
        return None
    n = prod(output.shape)
    rows = (
        np.arange(n, dtype=np.intp)
        if output_positions is None
        else checked_positions(output_positions, n)
    )
    matrix = _coefficients(weights, (rows.size, prod(source.space.shape)))
    bias = None
    if source.signed_bias is not None:
        bias = np.zeros(n, dtype=source.signed_bias.dtype)
        bias[rows] = propagate_bias(source.signed_bias, matrix)
    provider = source.covariance_provider
    covariance = None
    if provider is not None:
        indices = np.full(n, -1, dtype=np.intp)
        indices[rows] = np.arange(rows.size, dtype=np.intp)
        covariance = _ProjectCovariance(provider, indices, matrix)
    return MeasurementErrors(output, bias, covariance, source.assumptions | assumptions)


@dataclass(frozen=True, slots=True, eq=False)
class _ProjectCovariance:
    source: Callable[[Positions], Covariance | None]
    indices: IndexVector
    matrix: csr_array

    def __call__(self, positions: Positions) -> Covariance | None:
        rows = self.indices[checked_positions(positions, self.indices.size)]
        if not rows.size or np.any(rows < 0):
            return None
        selected = cast("csr_array", self.matrix[rows, :])
        columns = np.unique(selected.indices).astype(np.intp, copy=False)
        if not columns.size:
            return None
        covariance = self.source(columns)
        return (
            None
            if covariance is None
            else propagate(covariance, cast("csr_array", selected[:, columns]))
        )


@dataclass(frozen=True, slots=True, eq=False)
class _ComposedResponse:
    space: MeasurementSpace
    domain: MaskVector
    matrix: csr_array
    table_rows: IndexVector
    sources: tuple[_Source, ...]

    def predict(
        self, field: PupilRadiance, positions: Positions | None = None
    ) -> tuple[Float64Vector, UInt8Vector]:
        size = self.domain.size
        rows = (
            np.arange(size, dtype=np.intp)
            if positions is None
            else checked_positions(positions, size)
        )
        active = self.domain[rows]
        values = np.full(rows.shape, np.nan, dtype=np.float64)
        status = np.full(rows.shape, PredictionStatus.OUTSIDE_RESPONSE, dtype=np.uint8)
        if active.any():
            matrix = cast("csr_array", self.matrix[self.table_rows[rows[active]], :])
            values[active], status[active] = _predict_rows(matrix, self.sources, field)
        return values, status


def _coefficients(weights: FloatDenseMatrix | csr_array, shape: tuple[int, int]) -> csr_array:
    require_float_dtype(weights.dtype)
    if weights.shape != shape:
        raise ValueError("coefficients must align to the declared input and output positions")
    if isinstance(weights, csr_array):
        # Reconstruct through COO so a caller's flags about sorting or canonical form
        # cannot conceal mutable duplicates. Sum in float64 before applying admission.
        coo = weights.tocoo(copy=True)
        matrix = csr_array((coo.data.astype(np.float64), (coo.row, coo.col)), shape=shape)
    else:
        matrix = csr_array(weights, dtype=np.float64)
    if not np.isfinite(matrix.data).all():
        raise ValueError("effective coefficients must be finite")
    matrix.eliminate_zeros()
    return matrix


def _input_domain(sources: tuple[_Source, ...]) -> MaskVector:
    parts = []
    for space, response in sources:
        size = prod(space.shape)
        if response is None:
            parts.append(np.zeros(size, dtype=np.bool_))
        else:
            domain = response.domain
            if response.space != space or domain.shape != (size,) or domain.dtype != np.bool_:
                raise ValueError("input response must match its declared measurement space")
            parts.append(domain)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.bool_)


def _predict_rows(
    matrix: csr_array, sources: tuple[_Source, ...], field: PupilRadiance
) -> tuple[Float64Vector, UInt8Vector]:
    columns = np.unique(matrix.indices).astype(np.intp, copy=False)
    restricted = cast("csr_array", matrix[:, columns])
    y = np.empty(columns.size, dtype=np.float64)
    codes = np.zeros(columns.size, dtype=np.uint8)
    offset = first = 0
    for space, response in sources:
        stop = offset + prod(space.shape)
        last = int(np.searchsorted(columns, stop))
        if last > first:
            assert response is not None  # The response domain was used to admit all these rows.
            samples, status = response.predict(field, columns[first:last] - offset)
            _validate_prediction(samples, status, last - first)
            y[first:last], codes[first:last] = samples, status
        first, offset = last, stop
    invalid = codes != PredictionStatus.VALID
    y[invalid] = 0
    values = restricted @ y
    status = np.zeros(values.shape, dtype=np.uint8)
    unavailable_weights = cast("csr_array", restricted[:, invalid])
    for row in np.flatnonzero(np.diff(unavailable_weights.indptr)):
        required = restricted.indices[restricted.indptr[row] : restricted.indptr[row + 1]]
        unavailable = required[invalid[required]]
        status[row] = codes[unavailable[0]]
        values[row] = np.nan
    if not np.isfinite(values[status == PredictionStatus.VALID]).all():
        raise ValueError("composed response must be finite on valid rows")
    return values, status


def _validate_prediction(values: FloatVector, status: UInt8Vector, count: int) -> None:
    require_float_dtype(values.dtype)
    if values.shape != (count,) or status.shape != (count,) or status.dtype != np.uint8:
        raise ValueError("prediction must return aligned values and uint8 statuses")
    if (
        np.any(status > PredictionStatus.UNAVAILABLE)
        or not np.isfinite(values[status == PredictionStatus.VALID]).all()
    ):
        raise ValueError("prediction must return known statuses and finite valid values")
