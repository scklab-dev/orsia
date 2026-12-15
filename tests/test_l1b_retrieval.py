"""Use the same two-pass selection for local information and retrieval."""

from typing import Any, cast

import numpy as np

from orsia_foundations.covariance import Covariance
from orsia_foundations.measurement import MeasurementSpace
from orsia_instrument.acquisition.reads import MeasurementStatus
from orsia_instrument.errors import JointErrors
from orsia_instrument.products import L1B, Measurement, RadianceComponent
from orsia_instrument.selection import (
    ComponentSelection,
    MeasurementSelection,
    PlannedComponent,
    PlannedMeasurement,
    SelectionRules,
    select_components,
    select_measurements,
)
from orsia_inverse.fit import FitSolution, fit_state
from orsia_inverse.information import LocalInformation, local_information
from orsia_inverse.model import StateParameter


def test_planned_information_and_retrieval_share_response_order_and_noise():
    jac = np.array([[1, 0], [1, 2], [1, 1], [1, 4]], dtype=np.float64)
    noise = JointErrors(
        np.array([0.3, 0, -0.25, 0.9], dtype=np.float64),
        np.array([[4, 0, 0, 1], [0, 4, 0, 0], [0, 0, 5, 1], [1, 0, 1, 6]], dtype=np.float64),
    )
    rules = SelectionRules(labels=frozenset({"a", "b"}))
    request = [3, 0, 1, 2]
    valid, missing = MeasurementStatus.VALID, MeasurementStatus.MISSING_READ
    passes = (
        PlannedMeasurement((0,), 0, (PlannedComponent("a"), PlannedComponent("b", missing)), True),
        PlannedMeasurement((0,), 1, (PlannedComponent("a"), PlannedComponent("b")), True),
    )
    plan = select_components(passes, request, rules=rules)
    assert isinstance(plan, ComponentSelection)
    params = (StateParameter("level", 1), StateParameter("contrast", 2))
    matrix = plan.select_errors(noise).covariance
    assert matrix is not None
    info = local_information(
        plan.select_jacobian(jac),
        Covariance.from_matrix(matrix),
        params,
        min_correlation_eigenvalue_ratio=0,
    )
    assert isinstance(info, LocalInformation) and info.rank == 2
    expected_cov = np.array([[6, 1, 1], [1, 4, 0], [1, 0, 5]], dtype=np.float64)
    scaled = jac[[3, 0, 2]] * np.array([1, 2], dtype=np.float64)
    np.testing.assert_allclose(
        info.data_precision, scaled.T @ np.linalg.solve(expected_cov, scaled)
    )

    class LinearResponse:
        space = MeasurementSpace(("component",), (4,), "radiance", "W m^-2 sr^-1")
        domain = np.array([True, False, True, True])

        def predict(self, field, positions=None):
            values = jac @ field
            values[1] = np.nan
            codes = (~self.domain).astype(np.uint8)
            if positions is None:
                return values, codes
            return values[positions], codes[positions]

    # Observed radiances include signed bias for the true state (2, 3).
    data = L1B(
        (
            Measurement(
                (0,),
                0,
                (RadianceComponent("a", 2.3, valid), RadianceComponent("b", np.nan, missing)),
                True,
            ),
            Measurement(
                (0,),
                1,
                (RadianceComponent("a", 4.75, valid), RadianceComponent("b", 14.9, valid)),
                True,
            ),
        ),
        LinearResponse.space.unit,
        LinearResponse(),
        noise,
    )
    selected = select_measurements(data, request, rules=rules)
    assert isinstance(selected, MeasurementSelection)
    assert selected.response.source is data.response
    np.testing.assert_array_equal(selected.positions, plan.positions)
    cov = selected.covariance
    assert cov is not None
    np.testing.assert_allclose(cov.to_dense(max_bytes=72), expected_cov)

    def forward(state):
        values, codes = selected.response.predict(cast(Any, state))
        assert not codes.any()
        return values, selected.select_jacobian(jac)

    result = fit_state(
        selected.y - selected.signed_bias,
        forward,
        cov,
        params,
        np.ones(2, dtype=np.float64),
        state_step_tolerance=1e-10,
        cost_change_tolerance=1e-10,
        gradient_tolerance=1e-10,
        max_evaluations=12,
        min_correlation_eigenvalue_ratio=0,
    )
    assert isinstance(result, FitSolution)
    np.testing.assert_allclose(result.state, [2, 3])
