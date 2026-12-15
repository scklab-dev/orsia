"""Check component admission, identity and alignment on delivered and planned axes."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from scipy.sparse import csr_array

from orsia_foundations.measurement import MeasurementSpace
from orsia_instrument.acquisition.reads import MeasurementStatus
from orsia_instrument.errors import ErrorSource, JointErrors
from orsia_instrument.products import L1B, Measurement, RadianceComponent
from orsia_instrument.selection import (
    ComponentSelection,
    MeasurementSelection,
    PlannedComponent,
    PlannedMeasurement,
    SelectionRejection,
    SelectionRules,
    select_components,
    select_measurements,
)


def doubles(x):
    return np.array(x, dtype=np.float64)


def product():
    unit = "W m^-2 sr^-1"

    class Response:
        space = MeasurementSpace(("component",), (4,), "radiance", unit)
        domain = np.array([True, True, True, False])

        def predict(self, field, positions=None):
            assert positions is not None
            return positions + 7.0, np.zeros(len(positions), dtype=np.uint8)

    a = RadianceComponent("a", 8, MeasurementStatus.VALID, 0.9, 5000)
    b = RadianceComponent("b", 9, MeasurementStatus.VALID, 0.7, 5100)
    first = Measurement((0, 0), 0.0, (a, b), False, 0.6)
    second = Measurement(
        (0, 1),
        2.0,
        (
            replace(a, value=12, coverage=None),
            replace(b, value=np.nan, status=MeasurementStatus.MISSING_READ),
        ),
        True,
        None,
        False,
    )
    errors = JointErrors(
        doubles([1, -2, 3, np.nan]),
        doubles([[4, 0, -1, np.nan], [0, 5, 0, np.nan], [-1, 0, 9, np.nan], [np.nan] * 4]),
    )
    return L1B((first, second), unit, Response(), errors)


def test_two_cells_allow_individual_components_or_require_a_pair():
    data = product()
    all_valid = select_measurements(data)
    assert isinstance(all_valid, MeasurementSelection)
    np.testing.assert_array_equal(all_valid.y, [8, 9, 12])
    single = select_measurements(data, rules=SelectionRules(labels=frozenset({"a"})))
    assert isinstance(single, MeasurementSelection)
    np.testing.assert_array_equal(single.positions, [0, 2])
    pair = select_measurements(data, rules=SelectionRules(required=frozenset({"a", "b"})))
    assert isinstance(pair, MeasurementSelection)
    np.testing.assert_array_equal(pair.positions, [0, 1])
    np.testing.assert_array_equal(pair.excluded_positions, [2, 3])
    np.testing.assert_array_equal(
        pair.excluded_status, [MeasurementStatus.VALID, MeasurementStatus.MISSING_READ]
    )
    assert pair.excluded_reasons == ("missing_required", "invalid_component")


@pytest.mark.parametrize(
    ("rules", "expected", "reason"),
    [
        (SelectionRules(require_closed=True), [2], "open_cycle"),
        (SelectionRules(require_complete=True), [0, 1], "incomplete_measurement"),
        (SelectionRules(elements=frozenset({(0, 1)})), [2], "element"),
        (SelectionRules(cycles=frozenset({0.0})), [0, 1], "cycle"),
        (SelectionRules(min_common_coverage=0.6), [0, 1], "common_coverage"),
        (SelectionRules(min_coverage=0.9), [0], "coverage"),
    ],
)
def test_independent_filters(rules, expected, reason):
    selection = select_measurements(product(), rules=rules)
    assert isinstance(selection, MeasurementSelection)
    np.testing.assert_array_equal(selection.positions, expected)
    assert selection.excluded_reasons[0] == reason


def test_requested_order_is_shared_by_every_axis_and_subprediction():
    data = product()
    request = np.array([2, 3, 0], dtype=np.intp)
    selected = select_measurements(data, request)
    request[:] = 0
    assert isinstance(selected, MeasurementSelection)
    assert (
        selected.response.space
        == selected.space
        == MeasurementSpace(("component",), (2,), data.quantity, data.unit)
    )
    row = selected.rows[0]
    assert (row.measurement_index, row.component_index) == (1, 0)
    assert (row.measurement.element, row.measurement.cycle, row.component.label) == ((0, 1), 2, "a")
    assert row.component.wavenumber_m_inv == 5000 and selected.rows[1].component.coverage == 0.9
    np.testing.assert_array_equal(selected.y, [12, 8])
    np.testing.assert_array_equal(selected.signed_bias, [3, 1])
    covariance = selected.covariance
    assert covariance is not None
    np.testing.assert_array_equal(covariance.to_dense(max_bytes=32), [[9, -1], [-1, 4]])
    np.testing.assert_array_equal(selected.response.predict(cast(Any, None))[0], [9, 7])
    np.testing.assert_array_equal(selected.response.predict(cast(Any, None), [1])[0], [7])
    for vector in (
        selected.y,
        selected.positions,
        selected.excluded_positions,
        selected.excluded_status,
        selected.signed_bias,
        selected.response.domain,
    ):
        assert not vector.flags.writeable


@pytest.mark.parametrize("sparse", [True, False])
def test_partial_signal_covariance_and_shared_coordinate_source(sparse):
    key = ("time", "s", "epoch")
    source = ErrorSource(doubles([1, 0, -2, 0]), {key: doubles([1, 3, 5])})
    residual = np.eye(4, dtype=np.float64)
    residual[0, 2] = residual[2, 0] = np.nan
    errors = JointErrors(
        doubles([1, 2, np.nan, 4]),
        csr_array(residual) if sparse else residual,
        {"clock": source},
        {key: doubles([0, 2, 4])},
    )
    selected = select_measurements(replace(product(), errors=errors), [2, 0, 1])
    assert isinstance(selected, MeasurementSelection) and selected.covariance is None
    e = selected.errors
    np.testing.assert_array_equal(e.bias, [np.nan, 1, 2])
    np.testing.assert_array_equal(e.covariance, [[5, np.nan, 0], [np.nan, 2, 0], [0, 0, 1]])
    assert e.coordinate_bias and e.sources
    np.testing.assert_array_equal(e.coordinate_bias[key], [0, 2, 4])
    np.testing.assert_array_equal(e.sources["clock"].signal, [-2, 1, 0])
    np.testing.assert_array_equal(
        e.coordinate_covariance(key, with_signal=True), [[-2, -6, -10], [1, 3, 5], [0, 0, 0]]
    )
    np.testing.assert_array_equal(errors.select([2]).covariance, [[5]])


def test_preflight_group_is_local_and_ignores_unrelated_losses():
    a, b = PlannedComponent("a", coverage=1), PlannedComponent("b", coverage=0.75)
    c = PlannedComponent("c", MeasurementStatus.SATURATED)
    measurements = (
        PlannedMeasurement((1,), 0, (a, b, c), True),
        PlannedMeasurement((1,), 0, (b,), True),
    )
    rules = SelectionRules(required=frozenset({"a", "b"}))
    plan = select_components(measurements, [3, 1, 0, 2], rules=rules)
    assert isinstance(plan, ComponentSelection)
    np.testing.assert_array_equal(plan.positions, [1, 0])
    jac = np.arange(8, dtype=np.float32).reshape(4, 2)
    j = plan.select_jacobian(jac)
    assert j.dtype == np.float32 and not np.shares_memory(j, jac)
    np.testing.assert_array_equal(j, [[2, 3], [0, 1]])
    noise = plan.select_errors(JointErrors(doubles([2, 3, 4, 5])))
    assert noise.covariance is None
    np.testing.assert_array_equal(noise.bias, [3, 2])
    for request, policy in (
        ([0, 3], rules),
        ([0, 1], replace(rules, min_coverage=0.8)),
        ([0, 1], replace(rules, require_complete=True)),
    ):
        rejected = select_components(measurements, request, rules=policy)
        assert isinstance(rejected, SelectionRejection) and rejected.reason == "filtered_out"
    with pytest.raises(ValueError, match="Jacobian"):
        plan.select_jacobian(j)
    with pytest.raises(ValueError, match="errors"):
        plan.select_errors(noise)


def test_empty_invalid_and_inconsistent_requests():
    data = product()
    empty = select_measurements(data, [])
    assert isinstance(empty, SelectionRejection) and empty.reason == "empty_request"
    assert empty.excluded_positions.size == 0
    invalid = select_measurements(data, [3])
    assert isinstance(invalid, SelectionRejection) and invalid.reason == "no_valid_value"
    assert invalid.excluded_reasons == ("invalid_component",)
    for positions in ([2, 2], [4]):
        with pytest.raises(ValueError):
            select_measurements(data, positions)
    with pytest.raises(TypeError, match="L1B"):
        select_measurements(cast(Any, data.measurements))
    with pytest.raises(ValueError, match="required"):
        SelectionRules(labels=frozenset({"a"}), required=frozenset({"b"}))
    for bad in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="coverage"):
            SelectionRules(min_coverage=bad)
