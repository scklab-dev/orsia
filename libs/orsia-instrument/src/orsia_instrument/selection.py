"""Select measured or planned components on a common ordered axis."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.covariance import Covariance
from orsia_foundations.indexing import checked_positions
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.radiometry import PredictionStatus

from .acquisition.reads import MeasurementStatus
from .products import L1B

if TYPE_CHECKING:
    from orsia_foundations.arrays import (
        Float64Vector,
        FloatDenseMatrix,
        FloatVector,
        IndexVector,
        MaskVector,
        UInt8Vector,
    )
    from orsia_foundations.indexing import Positions
    from orsia_foundations.measurement import MeasurementResponse
    from orsia_foundations.precision import Float
    from orsia_foundations.radiometry import PupilRadiance

    from .errors import JointErrors
    from .products import Measurement, RadianceComponent


@dataclass(frozen=True, slots=True, kw_only=True)
class SelectionRules:
    """Analysis choices applied within the requested positions.

    Attributes:
        elements: Exact scene addresses, or None for all.
        cycles: Exact cycle start times in elapsed seconds, or None for all.
        labels: Component names to return, or None for all.
        required: Labels that must all survive in each retained measurement.
        require_closed: Require the acquisition watermark to close the cycle.
        require_complete: Require completeness of the entire instrument measurement.
        min_coverage: Inclusive component coverage fraction, or None to ignore it.
        min_common_coverage: Inclusive common fraction for the full measurement,
            or None to ignore it. Unknown fractions fail an active threshold.
    """

    elements: frozenset[tuple[float, ...]] | None = None
    cycles: frozenset[float] | None = None
    labels: frozenset[str] | None = None
    required: frozenset[str] = frozenset()
    require_closed: bool = False
    require_complete: bool = False
    min_coverage: float | None = None
    min_common_coverage: float | None = None

    def __post_init__(self) -> None:
        for threshold in (self.min_coverage, self.min_common_coverage):
            if threshold is not None and not 0 <= threshold <= 1:
                raise ValueError("coverage thresholds must be fractions in [0, 1]")
        if self.labels is not None and not self.required <= self.labels:
            raise ValueError("required labels must be included in the requested labels")


@dataclass(frozen=True, slots=True)
class PlannedComponent:
    """Describe a component before acquisition.

    Attributes:
        label: Component name within the measurement.
        status: Assumed availability in this study.
        coverage: Individual footprint fraction, if known.
        wavenumber_m_inv: Spectral coordinate in inverse metres, if known.
        read_ids: Contributing scene reads in resolved command order.
    """

    label: str
    status: MeasurementStatus = MeasurementStatus.VALID
    coverage: float | None = None
    wavenumber_m_inv: float | None = None
    read_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class PlannedMeasurement:
    """Describe one proposed measurement without assigning observed values.

    Attributes:
        element: Scene index or optical field.
        cycle: Start time in elapsed seconds.
        components: Full component axis, including assumed losses.
        cycle_closed: Assumed state of the acquisition watermark.
        common_coverage: Fraction common to all components, if known.
        coverage_ok: Whether the instrument's common coverage condition holds.
    """

    element: tuple[float, ...]
    cycle: float
    components: tuple[PlannedComponent, ...]
    cycle_closed: bool
    common_coverage: float | None = None
    coverage_ok: bool = True

    @property
    def complete(self) -> bool:
        """Whether every planned component and the required coverage are available."""
        return (
            bool(self.components)
            and self.coverage_ok
            and all(c.status == MeasurementStatus.VALID for c in self.components)
        )


@dataclass(frozen=True, slots=True)
class ComponentRef:
    """Identify a row even when several measurements share an element and cycle.

    Attributes:
        measurement_index: Zero-based position in the input measurement tuple.
        component_index: Zero-based position within this measurement.
        measurement: Original measurement with its element, cycle and common coverage.
    """

    measurement_index: int
    component_index: int
    measurement: Measurement | PlannedMeasurement

    @property
    def component(self) -> RadianceComponent | PlannedComponent:
        """Original component with its label, spectral coordinate and coverage."""
        return self.measurement.components[self.component_index]


@dataclass(frozen=True, slots=True, eq=False)
class _Exclusions:
    excluded_positions: IndexVector
    excluded_status: UInt8Vector
    excluded_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class SelectionRejection(_Exclusions):
    """Explain why no requested row survived.

    Attributes:
        excluded_positions: Owned read-only intp vector in request order.
        excluded_status: Owned read-only uint8 product or planned statuses.
        excluded_reasons: First failed condition per excluded position.
        reason: Empty request, no valid inputs or analysis rules excluded all valid inputs.
    """

    reason: Literal["empty_request", "no_valid_value", "filtered_out"]


@dataclass(frozen=True, slots=True, eq=False)
class ComponentSelection(_Exclusions):
    """Ordered component subset for a retrieval or performance study.

    Attributes:
        source_size: Full component count, including unavailable rows.
        positions: Owned read-only intp vector of retained source positions.
        rows: References to the corresponding components in the same order.
        excluded_positions: Owned read-only intp vector in request order.
        excluded_status: Owned read-only uint8 product or planned statuses.
        excluded_reasons: First failed condition per excluded position.
    """

    source_size: int
    positions: IndexVector
    rows: tuple[ComponentRef, ...]

    def select_jacobian[P: Float](self, jacobian: FloatDenseMatrix[P]) -> FloatDenseMatrix[P]:
        """Select rows of `jacobian` in component by parameter order.

        Returns:
            Independent matrix in input precision and units with all parameter columns.
        Raises:
            ValueError: The matrix does not span the full component axis.
        """
        if jacobian.ndim != 2 or jacobian.shape[0] != self.source_size:
            raise ValueError("Jacobian must have one row per source component")
        return jacobian[self.positions, :]

    def select_errors(self, errors: JointErrors) -> JointErrors:
        """Restrict full-axis `errors` to the selected signals.

        Returns:
            Read-only snapshots in input units with the original coordinate axes.
        Raises:
            ValueError: The errors do not span the full component axis.
        """
        if errors.bias.size != self.source_size:
            raise ValueError("errors must have one entry per source component")
        return errors.select(self.positions)


@dataclass(frozen=True, slots=True, eq=False)
class SelectedResponse:
    """Predict selected components on the original instrument support.

    Attributes:
        space: Output quantity and unit on the selected axis.
        domain: Read-only availability mask in selected order.
        source: Borrowed full response, including its original support when supplied.
        source_positions: Read-only indices into the full response.
    """

    space: MeasurementSpace
    domain: MaskVector
    source: MeasurementResponse
    source_positions: IndexVector

    def predict(
        self, field: PupilRadiance, positions: Positions | None = None
    ) -> tuple[FloatVector, UInt8Vector]:
        """Predict `field` at optional `positions` relative to the selected axis.

        Returns:
            Values in product units and uint8 prediction statuses in request order.
        Raises:
            ValueError: Invalid positions or inconsistent prediction values or codes.
        """
        source = self.source_positions
        if positions is not None:
            source = source[checked_positions(positions, source.size)]
        values, status = self.source.predict(field, source)
        require_float_dtype(values.dtype)
        if values.shape != source.shape or status.shape != source.shape or status.dtype != np.uint8:
            raise ValueError("prediction must return aligned values and uint8 statuses")
        valid = status == PredictionStatus.VALID
        if np.any(status > PredictionStatus.UNAVAILABLE) or not np.isfinite(values[valid]).all():
            raise ValueError("prediction must return known statuses and finite valid values")
        return values, status


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementSelection(ComponentSelection):
    """A component selection with observed values and their prediction operator.

    Attributes:
        space: Selected component axis with the product quantity and unit.
        y: Owned read-only float64 radiances in retained order.
        response: Response on that order, borrowing the original instrument support.
        errors: Joint errors on the selected signal axis, including unknown entries.
    """

    space: MeasurementSpace
    y: Float64Vector
    response: SelectedResponse
    errors: JointErrors

    @property
    def signed_bias(self) -> Float64Vector:
        """Read-only estimate minus reference in product units, NaN where unknown."""
        return self.errors.bias

    @property
    def covariance(self) -> Covariance | None:
        """Materialize signal covariance in squared product units if fully known."""
        matrix = self.errors.covariance
        if matrix is None or not np.isfinite(matrix).all():
            return None
        return Covariance.from_matrix(matrix)


_DEFAULT_RULES = SelectionRules()


def select_measurements(
    product: L1B,
    positions: Positions | None = None,
    *,
    rules: SelectionRules = _DEFAULT_RULES,
) -> MeasurementSelection | SelectionRejection:
    """Select valid radiances from `product` under the analysis `rules`.

    Optional `positions` are distinct flattened indices in the desired order.
    Keep the product response and its configuration fixed while using the result.

    Returns:
        Selected observations in request order or a rejection with exclusion reasons.
    Raises:
        TypeError: The product is not an L1B.
        ValueError: Positions repeat or lie outside the component axis.
    """
    if not isinstance(product, L1B):
        raise TypeError("select_measurements requires an L1B product")
    plan = select_components(product.measurements, positions, rules=rules)
    if isinstance(plan, SelectionRejection):
        return plan
    p = plan.positions
    space = MeasurementSpace(("component",), (p.size,), product.quantity, product.unit)
    domain = product.response.domain[p]
    y = product.values[p]
    domain.flags.writeable = y.flags.writeable = False
    return MeasurementSelection(
        plan.excluded_positions,
        plan.excluded_status,
        plan.excluded_reasons,
        plan.source_size,
        p,
        plan.rows,
        space,
        y,
        SelectedResponse(space, domain, product.response, p),
        plan.select_errors(product.errors),
    )


def select_components(
    measurements: tuple[PlannedMeasurement, ...] | tuple[Measurement, ...],
    positions: Positions | None = None,
    *,
    rules: SelectionRules = _DEFAULT_RULES,
) -> ComponentSelection | SelectionRejection:
    """Apply `rules` to planned or delivered `measurements` without reading values.

    Optional `positions` select distinct zero-based rows on the flattened component
    axis. By default all rows participate in measurement then component order.

    Returns:
        An ordered subset for selecting Jacobians and errors, or a rejection.
    Raises:
        ValueError: Invalid, repeated or out-of-range positions.
    """
    offsets = np.cumsum([0, *(len(m.components) for m in measurements)], dtype=np.intp)
    size = int(offsets[-1])
    request = (
        np.arange(size, dtype=np.intp) if positions is None else checked_positions(positions, size)
    )
    indices = np.searchsorted(offsets, request, side="right") - 1
    rows = tuple(
        ComponentRef(int(i), int(p - offsets[i]), measurements[i])
        for p, i in zip(request, indices, strict=True)
    )
    reasons = _exclusion_reasons(rows, rules)
    keep = np.array([reason is None for reason in reasons], dtype=np.bool_)
    retained, excluded = request[keep], request[~keep]
    codes = np.array([row.component.status for row in rows], dtype=np.uint8)[~keep]
    failures = tuple(reason for reason in reasons if reason is not None)
    for vector in (retained, excluded, codes):
        vector.flags.writeable = False
    if not retained.size:
        if not request.size:
            return SelectionRejection(excluded, codes, failures, "empty_request")
        return SelectionRejection(
            excluded,
            codes,
            failures,
            "filtered_out" if np.any(codes == MeasurementStatus.VALID) else "no_valid_value",
        )
    selected = tuple(row for row, ok in zip(rows, keep, strict=True) if ok)
    return ComponentSelection(excluded, codes, failures, size, retained, selected)


def _exclusion_reasons(rows: tuple[ComponentRef, ...], rules: SelectionRules) -> list[str | None]:
    # Completeness scans a whole spectrum. Check it once per requested measurement.
    incomplete = set()
    if rules.require_complete:
        requested = {row.measurement_index: row.measurement for row in rows}
        incomplete = {index for index, m in requested.items() if not m.complete}
    reasons = [_exclusion(row, rules, row.measurement_index in incomplete) for row in rows]
    if rules.required:
        labels: dict[int, set[str]] = {}
        for row, reason in zip(rows, reasons, strict=True):
            if reason is None:
                labels.setdefault(row.measurement_index, set()).add(row.component.label)
        missing = {i for i, available in labels.items() if not rules.required <= available}
        for i, row in enumerate(rows):
            if reasons[i] is None and row.measurement_index in missing:
                reasons[i] = "missing_required"
    return reasons


def _exclusion(row: ComponentRef, rules: SelectionRules, incomplete: bool) -> str | None:
    m, c = row.measurement, row.component
    if c.status != MeasurementStatus.VALID:
        return "invalid_component"
    if rules.elements is not None and m.element not in rules.elements:
        return "element"
    if rules.cycles is not None and m.cycle not in rules.cycles:
        return "cycle"
    if rules.labels is not None and c.label not in rules.labels:
        return "label"
    if rules.require_closed and not m.cycle_closed:
        return "open_cycle"
    if incomplete:
        return "incomplete_measurement"
    if rules.min_common_coverage is not None and not _covers(
        m.common_coverage, rules.min_common_coverage
    ):
        return "common_coverage"
    if rules.min_coverage is not None and not _covers(c.coverage, rules.min_coverage):
        return "coverage"
    return None


def _covers(fraction: float | None, minimum: float) -> bool:
    return fraction is not None and minimum <= fraction <= 1
