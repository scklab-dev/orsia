from typing import TYPE_CHECKING, Never

import numpy as np
import pytest
from scipy.sparse import csr_array

from orsia_inverse.fit import FitRejection, solve_sparse

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector


def test_sparse_solve_rejects_an_initial_state_outside_bounds_without_evaluation() -> None:
    def evaluate(_: Float64Vector) -> Never:
        pytest.fail("out-of-bounds initial state must not be evaluated")

    initial = np.array([3], dtype=np.float64)
    lower = np.array([0], dtype=np.float64)
    upper = np.array([2], dtype=np.float64)
    result = solve_sparse(evaluate, initial, (lower, upper))
    assert isinstance(result, FitRejection)
    assert (result.reason, result.evaluations) == ("initial_outside_bounds", 0)


def test_sparse_solve_rejects_residual_rows_that_change_with_state() -> None:
    initial = np.array([0, 0], dtype=np.float64)
    lower = np.full(2, -np.inf, dtype=np.float64)
    upper = np.full(2, np.inf, dtype=np.float64)

    def evaluate(state: Float64Vector) -> tuple[Float64Vector, csr_array]:
        if np.array_equal(state, initial):
            return state - 1, csr_array(np.eye(2, dtype=np.float64))
        return state[:1] - 1, csr_array(np.array([[1, 0]], dtype=np.float64))

    with pytest.raises(ValueError, match="row count must stay fixed"):
        solve_sparse(evaluate, initial, (lower, upper))


@pytest.mark.parametrize(("residual", "derivative"), [(1e200, 1.0), (1e150, 1e200)])
def test_sparse_solve_reports_overflow_as_numerical_failure(
    residual: float, derivative: float
) -> None:
    initial = np.array([1, 1], dtype=np.float64)
    lower = np.full(2, -np.inf, dtype=np.float64)
    upper = np.full(2, np.inf, dtype=np.float64)
    values = np.array([residual], dtype=np.float64)
    matrix = csr_array(np.array([[derivative, 0]], dtype=np.float64))
    result = solve_sparse(lambda _: (values, matrix), initial, (lower, upper))
    assert isinstance(result, FitRejection)
    assert result.reason == "numerical_failure" and result.evaluations == 1
