"""Exercise the fit contract, including rejected trials and local uncertainty."""

from math import exp
from typing import Any, cast

import numpy as np
import pytest

from orsia_foundations.covariance import Covariance
from orsia_inverse.fit import FitRejection, FitSolution, fit_state
from orsia_inverse.information import LocalInformation, local_information
from orsia_inverse.model import StateParameter, StatePrior


def a(values):
    return np.array(values, dtype=np.float64)


PARAMETER = (StateParameter("m", 1),)
OPTIONS = dict(
    state_step_tolerance=1e-10,
    cost_change_tolerance=1e-10,
    gradient_tolerance=1e-10,
    max_evaluations=100,
    min_correlation_eigenvalue_ratio=0,
)


def solve(predict, *, y=2, x=0, parameters=PARAMETER, **options: Any):
    return fit_state(
        a([y]),
        predict,
        Covariance.from_variances(a([1])),
        parameters,
        a([x]),
        **cast(Any, OPTIONS | options),
    )


def test_trf_can_start_inside_a_bound_and_return_an_active_solution():
    points = []

    def predict(x):
        points.append(x[0])
        return x, a([[1]])

    result = solve(predict, y=-1, parameters=(StateParameter("m", 2, lower=0),))
    assert isinstance(result, FitSolution)
    assert 0 < points[0] < 1e-8 and result.evaluations == len(points)
    assert 0 <= result.state[0] < 1e-8
    assert result.reason == "gradient_tolerance" and result.active_bounds == ("lower",)
    assert result.gauss_newton_covariance is None and result.observation_gain is None


def test_upper_bound_is_active_and_raw_residual_is_not_whitened():
    result = solve(lambda x: (x, a([[1]])), parameters=(StateParameter("m", 2, upper=1),))
    assert isinstance(result, FitSolution) and result.active_bounds == ("upper",)
    np.testing.assert_allclose(result.state, [1], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(result.residual, result.state - 2)
    assert result.cost == pytest.approx(0.5) and result.gauss_newton_covariance is None


def test_initial_unpredictable_includes_derivative_only_unavailable():
    def predict(x):
        assert x[0] == 0  # Values are finite, but derivative is not available here.
        values, derivative = a([1]), None
        return None if derivative is None else (values, derivative)

    result = solve(predict)
    assert isinstance(result, FitRejection) and result.reason == "initial_unpredictable"
    assert result.evaluations == 1


def test_nonlinear_fit_uses_the_supplied_pair_once_per_evaluation():
    points = []

    def predict(x):
        points.append(x[0])
        value = exp(x[0])
        return a([value]), a([[value]])

    result = solve(predict)
    assert isinstance(result, FitSolution) and result.evaluations == len(points)
    assert len(set(points)) == len(points) > 2
    np.testing.assert_allclose(result.state, [np.log(2)], atol=1e-10)


def test_unpredictable_trial_aborts_even_on_the_last_allowed_call():
    points = []

    def predict(x):
        points.append(x[0])
        return None if x[0] > 1 else (x, a([[1]]))

    result = solve(predict, x=1, max_evaluations=2)
    assert isinstance(result, FitRejection) and result.reason == "trial_unpredictable"
    assert result.evaluations == len(points) == 2 and points[0] == 1 and points[1] > 1


def test_evaluation_limit_counts_valid_predictor_calls():
    valid = solve(lambda x: (x, a([[1]])), max_evaluations=1)
    assert isinstance(valid, FitRejection) and valid.reason == "evaluation_limit"


def test_diagnostics_use_the_returned_state_not_a_higher_cost_trial():
    def predict(x):
        u = x[0]
        return a([1 + u + 10 * u**2]), a([[1 + 20 * u]])

    result = solve(predict, state_step_tolerance=2)
    assert isinstance(result, FitSolution) and result.reason == "state_step_tolerance"
    assert result.evaluations == 2
    np.testing.assert_array_equal(result.state, [0])
    np.testing.assert_array_equal(result.residual, [-1])
    np.testing.assert_array_equal(result.observation_gain, [[1]])
    assert result.cost == 0.5


def test_partially_identified_data_prior_and_gain_match_independent_reference():
    jac = a([[1, 1], [2, 2]])
    c = a([[4, 1], [1, 2]])
    prior = StatePrior(a([0.3, 0.1]), a([[0, 0.5]]))
    parameters = (StateParameter("ppm", 2, name="first"), StateParameter("1", 3, name="second"))
    cov = Covariance.from_matrix(c)
    y = a([2, 4.1])

    def run(values):
        result = fit_state(
            values, lambda x: (jac @ x, jac), cov, parameters, a([0, 0]), prior=prior, **OPTIONS
        )
        assert isinstance(result, FitSolution)
        return result

    result = run(y)
    information = local_information(jac, cov, parameters, min_correlation_eigenvalue_ratio=0)
    assert isinstance(information, LocalInformation)
    assert result.data_rank == information.rank == 1 and result.augmented_rank == 2
    assert result.gauss_newton_covariance is not None and result.observation_gain is not None
    a_ta = prior.precision_root.T @ prior.precision_root
    jtci = np.linalg.solve(c, jac).T
    expected_cov = np.linalg.inv(jtci @ jac + a_ta)
    np.testing.assert_allclose(result.gauss_newton_covariance.to_dense(max_bytes=32), expected_cov)
    gain = result.observation_gain
    np.testing.assert_allclose(gain, expected_cov @ jtci, atol=1e-12)
    np.testing.assert_allclose(result.state, expected_cov @ (jtci @ y + a_ta @ prior.reference))
    delta = a([1e-5, -2e-5])
    np.testing.assert_allclose(run(y + delta).state - result.state, gain @ delta, atol=1e-13)
    assert not np.allclose(gain @ c @ gain.T, expected_cov)


def test_empty_singular_outside_and_malformed_results():
    def predictor(x):
        return x, a([[1]])

    bounded = (StateParameter("m", 1, lower=1),)
    rejected = solve(predictor, parameters=bounded)
    assert isinstance(rejected, FitRejection) and rejected.reason == "initial_outside_bounds"
    rejected = fit_state(
        a([]), predictor, Covariance.from_variances(a([])), PARAMETER, a([0]), **OPTIONS
    )
    assert isinstance(rejected, FitRejection) and rejected.reason == "empty_rows"
    rejected = fit_state(
        a([0]), predictor, Covariance.from_variances(a([0])), PARAMETER, a([0]), **OPTIONS
    )
    assert isinstance(rejected, FitRejection) and rejected.reason == "singular_covariance"
    for value, deriv in [(a([0, 0]), a([[1]])), (a([0]), a([[np.nan]]))]:
        with pytest.raises(ValueError, match="predictor"):
            solve(lambda x, value=value, deriv=deriv: (value, deriv))
    for kwargs in (
        {"max_evaluations": 0},
        {"state_step_tolerance": 0},
        {"min_correlation_eigenvalue_ratio": 1},
    ):
        with pytest.raises(ValueError):
            solve(predictor, **kwargs)


def test_unidentifiable_data_has_no_covariance_and_overflow_is_numerical_rejection():
    result = solve(lambda x: (a([2]), a([[0]])))
    assert isinstance(result, FitSolution) and result.data_rank == result.augmented_rank == 0
    assert result.gauss_newton_covariance is None and result.observation_gain is None
    rejected = solve(lambda x: (a([1e300]), a([[1]])))
    assert isinstance(rejected, FitRejection) and rejected.reason == "numerical_failure"


@pytest.mark.parametrize("lower", [None, -1.0])
def test_overflow_inside_trf_reports_numerical_failure(lower):
    result = solve(
        lambda x: (1e308 * x, a([[1e308]])),
        y=-3,
        parameters=(StateParameter("m", 1, lower=lower),),
    )
    assert isinstance(result, FitRejection)
    assert result.reason == "numerical_failure" and result.evaluations == 1
