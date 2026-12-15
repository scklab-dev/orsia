"""Select admitted measurements and their aligned capabilities on the native read axis."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.covariance import Covariance
from orsia_foundations.indexing import checked_positions
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.radiometry import PredictionStatus
from orsia_instrument.bands import BandImage
from orsia_instrument.measure import ErrorAssumption, ReadProjection
from orsia_instrument.products import L1B
from orsia_instrument.reads import CalibratedReads

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatVector, IndexVector, MaskVector, UInt8Vector
    from orsia_foundations.indexing import Positions
    from orsia_foundations.measurement import MeasurementResponse
    from orsia_foundations.radiometry import PupilRadiance
    from orsia_instrument.spectra import ReadSpectralMetadata


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementSelection:
    """Admitted values in request order and their original positions.

    If supplied, `spectral_metadata` still describes the full read schedule. Index its
    metadata by `positions` for admitted values or by `excluded_positions` for gaps.
    When available, `read_projection` maps native reads to `y` at fixed geometry,
    weights and admission, independently of response and error availability.
    """

    space: MeasurementSpace
    y: FloatVector
    positions: IndexVector
    excluded_positions: IndexVector
    excluded_status: UInt8Vector
    response: MeasurementResponse | None = None
    signed_bias: FloatVector | None = None
    covariance: Covariance | None = None
    error_assumptions: frozenset[ErrorAssumption] = frozenset()
    spectral_metadata: ReadSpectralMetadata | None = None
    read_projection: ReadProjection | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SelectionRejection:
    """A selection with no admitted value.

    Attributes:
        excluded_positions: Owned, read-only intp vector of all requested positions
            in request order, empty for an empty request.
        excluded_status: Owned, read-only uint8 vector with one product status code
            per excluded position in the same order.
        reason: `empty_request` for zero positions or `no_valid_value` when all
            requested values were invalid.
    """

    excluded_positions: IndexVector
    excluded_status: UInt8Vector
    reason: Literal["empty_request", "no_valid_value"]


def select_measurements(
    product: CalibratedReads | BandImage | L1B,
    positions: Positions | None = None,
    *,
    spectral_metadata: ReadSpectralMetadata | None = None,
) -> MeasurementSelection | SelectionRejection:
    """Select values, response, signed bias and covariance in the same order.

    Positions use the native read axis, C-order band axis or L1B component order.

    For `CalibratedReads`, optional `spectral_metadata` must use the product's `ReadSchedule`
    instance. The result retains this metadata on the original axis, without reordering or
    copying profiles. Missing metadata, response or covariance does not affect admission.
    The covariance provider receives only the admitted original positions, in `y` order.

    Returns:
        The nonempty selection or a rejection with the original positions and status codes.
    Raises:
        ValueError: A position is repeated or out of bounds, the covariance axis is misaligned,
            or spectral metadata does not share the calibrated read schedule.
    """
    if spectral_metadata is not None and (
        not isinstance(product, CalibratedReads) or spectral_metadata.timing is not product.timing
    ):
        raise ValueError("spectral metadata must use the product's read schedule")
    values, valid, codes, native_bias, provider, assumptions, axis = _selection_axis(product)
    count = values.size
    requested = (
        np.arange(count, dtype=np.intp)
        if positions is None
        else checked_positions(positions, count)
    )
    admit = valid[requested]
    retained, excluded = requested[admit], requested[~admit]
    status = codes[excluded]
    for index in (retained, excluded, status):
        index.flags.writeable = False
    if not retained.size:
        return SelectionRejection(
            excluded, status, "no_valid_value" if excluded.size else "empty_request"
        )
    n = retained.size
    space = MeasurementSpace((axis,), (n,), product.quantity, product.unit)
    covariance = None if provider is None else provider(retained)
    if isinstance(product, L1B) and (sub := product.errors.submatrix(retained)) is not None:
        if np.isfinite(sub).all():
            covariance = Covariance.from_matrix(sub)
    if covariance is not None and covariance.shape != (n, n):
        raise ValueError("covariance must have both axes in the retained read order")
    response = _select_response(product.response, space, retained)
    y = values[retained]
    y.flags.writeable = False
    bias = None if native_bias is None else native_bias[retained]
    if bias is not None:
        bias.flags.writeable = False
    projection = None
    if isinstance(product, BandImage):
        if (native := product.read_projection) is not None:
            projection = ReadProjection(native.sources, native.weights[retained, :])
    elif isinstance(product, CalibratedReads):
        weights = csr_array(
            (np.ones(n, dtype=np.float64), (np.arange(n), retained)), shape=(n, count)
        )
        projection = ReadProjection((product,), weights)
    return MeasurementSelection(
        space,
        y,
        retained,
        excluded,
        status,
        response,
        bias,
        covariance,
        assumptions,
        spectral_metadata,
        projection,
    )


def _select_response(
    response: MeasurementResponse | None, space: MeasurementSpace, positions: IndexVector
) -> MeasurementResponse | None:
    if response is None:
        return None
    domain = response.domain[positions]
    if not domain.any():
        return None
    domain.flags.writeable = False
    return _SelectedResponse(space, domain, response, positions)


@dataclass(frozen=True, slots=True, eq=False)
class _SelectedResponse:
    space: MeasurementSpace
    domain: MaskVector
    source: MeasurementResponse
    source_positions: IndexVector

    def predict(
        self, field: PupilRadiance, positions: Positions | None = None
    ) -> tuple[FloatVector, UInt8Vector]:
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


def _selection_axis(product):
    if isinstance(product, L1B):
        values, codes = product.values, product.status
        valid = codes == 0
        native_bias = product.errors.bias
        provider = None
        assumptions = frozenset()
        axis = "component"
    elif isinstance(product, BandImage):
        values, valid, codes = (
            product.values_rc.ravel(),
            product.valid_rc.ravel(),
            product.status_rc.ravel(),
        )
        errors, axis = product.errors, "position"
        native_bias = None if errors is None else errors.signed_bias
        provider = None if errors is None else errors.covariance_provider
        assumptions = frozenset() if errors is None else errors.assumptions
    else:
        values, valid, codes = product.values, product.valid, product.status
        native_bias, provider = product.native_bias, product.covariance_provider
        axis, assumptions = "read", frozenset()
    return values, valid, codes, native_bias, provider, assumptions, axis
