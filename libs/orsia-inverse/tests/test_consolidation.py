"""Compare operator consolidation with the dense normal equations on a small map."""

import numpy as np
import pytest
from scipy.sparse import csr_array

from orsia_foundations.covariance import Covariance
from orsia_inverse.consolidation import consolidate_estimates


def test_correlated_log_estimates_match_dense_map_and_separate_costs():
    y = np.log(np.array([402, 409, 406, 391, 404, 401], dtype=np.float64) / 400)
    common = np.array([1, 5, 2, 6, 2, 1], dtype=np.float64) * 0.001
    c = np.diag(np.linspace(1e-5, 5e-5, 6, dtype=np.float64)) + np.outer(common, common)
    r = np.array([[1, -2, 1, 0, 0, 0], [0, 0, 0, 1, -2, 1]], dtype=np.float64) / 0.005
    precision = np.linalg.inv(c)
    expected = np.linalg.solve(precision + r.T @ r, precision @ y)
    # The shared mode couples the two otherwise disjoint curvature rows.
    assert (r @ c @ r.T)[0, 1] != 0
    correction = expected - y
    covariance = Covariance.from_matrix(c)
    result = consolidate_estimates(y, covariance, csr_array(r))
    np.testing.assert_allclose(400 * np.exp(result.state), 400 * np.exp(expected), rtol=1e-12)
    np.testing.assert_allclose(result.data_cost, correction @ precision @ correction / 2)
    np.testing.assert_allclose(result.penalty_cost, np.linalg.norm(r @ expected) ** 2 / 2)
    assert result.relative_residual <= 1e-10 and not result.state.flags.writeable
    with pytest.raises(np.linalg.LinAlgError, match="tolerance"):
        consolidate_estimates(y, covariance, csr_array(r), max_iterations=1)


def test_singular_shared_error_preserves_exact_contrasts_and_zero_penalty():
    y = np.array([3, 5], dtype=np.float32)
    covariance = Covariance.from_factor(csr_array(np.ones((2, 1), dtype=np.float32)))
    contrast = csr_array(np.array([[1, -1]], dtype=np.float32))
    result = consolidate_estimates(y, covariance, contrast)
    np.testing.assert_array_equal(result.state, y)
    assert result.data_cost == 0 and result.penalty_cost == 2
    constant = consolidate_estimates(np.ones_like(y), covariance, contrast)
    assert constant.iterations == 0 and constant.relative_residual == 0
    with pytest.raises(ValueError, match="axis"):
        consolidate_estimates(y, covariance, csr_array((1, 3), dtype=np.float64))
