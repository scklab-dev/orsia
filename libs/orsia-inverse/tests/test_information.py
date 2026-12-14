"""Compare local information to independent precision and rank references."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from orsia_foundations.covariance import Covariance
from orsia_inverse.information import LocalInformation, local_information
from orsia_inverse.model import StateParameter, StatePrior

OPTIONS = {"min_correlation_eigenvalue_ratio": 0.0}


def test_correlated_rows_see_only_one_combination_of_physical_parameters():
    matrix = np.array([[4, 1], [1, 2]], dtype=np.float64)
    jacobian = np.array([[1, 1], [2, 2]], dtype=np.float32)
    covariance = Covariance.from_matrix(matrix)
    parameters = (
        StateParameter("1", 2, lower=1, name="first"),
        StateParameter("1", 3, upper=2, name="second"),
    )
    scaled = jacobian * np.array([2, 3], dtype=np.float64)
    expected_precision = scaled.T @ np.linalg.solve(matrix, scaled)
    result = local_information(jacobian, covariance, parameters, **OPTIONS)
    assert isinstance(result, LocalInformation)
    assert result.rank == 1 and result.row_count == 2 and result.parameters == parameters
    np.testing.assert_allclose(result.data_precision, expected_precision)
    np.testing.assert_allclose(
        result.singular_values, [np.sqrt(np.trace(expected_precision)), 0], atol=1e-14
    )
    direction = np.array([2, 3], dtype=np.float64) / np.sqrt(13)
    np.testing.assert_allclose(
        result.retained_directions @ result.retained_directions.T, np.outer(direction, direction)
    )
    for array in (result.singular_values, result.data_precision, result.retained_directions):
        assert array.dtype == np.float64 and not array.flags.writeable
    renamed = tuple(replace(p, name="display", lower=None, upper=None) for p in parameters)
    updated = local_information(jacobian, covariance, renamed, **OPTIONS)
    assert isinstance(updated, LocalInformation)
    assert updated.rank == result.rank
    np.testing.assert_array_equal(updated.data_precision, result.data_precision)
    assert replace(parameters[0], name="display") == parameters[0]


def test_strict_rank_threshold_keeps_precision_before_truncation_and_handles_zero():
    c = Covariance.from_variances(np.ones(2, dtype=np.float64))
    p = (StateParameter("1", 1),) * 2
    j = np.diag(np.array([2.0, 0.5], dtype=np.float64))
    result = local_information(j, c, p, rank_relative=0.25, rank_absolute=0.4, **OPTIONS)
    assert isinstance(result, LocalInformation) and result.rank == 1
    np.testing.assert_array_equal(result.singular_values, [2, 0.5])
    np.testing.assert_array_equal(result.data_precision, [[4, 0], [0, 0.25]])
    result = local_information(np.zeros_like(j), c, p, **OPTIONS)
    assert isinstance(result, LocalInformation) and result.rank == 0
    assert result.retained_directions.shape == (2, 0)
    np.testing.assert_array_equal(result.data_precision, np.zeros_like(j))


@pytest.mark.parametrize("absolute,relative", [(-1.0, None), (np.inf, None), (0.0, np.nan)])
def test_invalid_rank_thresholds(absolute, relative):
    j = np.ones((1, 1), dtype=np.float32)
    c = Covariance.from_variances(j[:, 0])
    with pytest.raises(ValueError, match="rank threshold"):
        local_information(
            j,
            c,
            (StateParameter("1", 1),),
            rank_absolute=absolute,
            rank_relative=relative,
            **OPTIONS,
        )


def test_empty_rows_and_covariance_failures_are_distinct_from_zero_information():
    p = (StateParameter("1", 1),)
    empty = Covariance.from_variances(np.empty(0, dtype=np.float64))
    assert (
        local_information(np.empty((0, 1), dtype=np.float64), empty, p, **OPTIONS) == "empty_rows"
    )
    singular = Covariance.from_variances(np.zeros(1, dtype=np.float64))
    assert local_information(np.ones((1, 1), dtype=np.float64), singular, p, **OPTIONS) == (
        "singular_covariance"
    )
    ill = Covariance.from_matrix(np.array([[1, 0.9], [0.9, 1]], dtype=np.float64))
    assert (
        local_information(
            np.ones((2, 1), dtype=np.float64), ill, p, min_correlation_eigenvalue_ratio=0.1
        )
        == "ill_conditioned_covariance"
    )
    large = Covariance.from_factor(np.eye(513, dtype=np.float64))
    assert local_information(np.ones((513, 1), dtype=np.float64), large, p, **OPTIONS) == (
        "whitening_unavailable"
    )


def test_information_validation_and_numerical_failure():
    p = (StateParameter("1", 1),)
    c = Covariance.from_variances(np.ones(1, dtype=np.float64))
    valid = np.ones((1, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="column"):
        local_information(valid, c, (), **OPTIONS)
    with pytest.raises(ValueError, match="both axes"):
        local_information(np.ones((2, 1), dtype=np.float64), c, p, **OPTIONS)
    with pytest.raises(ValueError, match="finite"):
        local_information(np.array([[np.inf]], dtype=np.float64), c, p, **OPTIONS)
    with pytest.raises(ValueError, match="ratio"):
        local_information(valid, c, p, min_correlation_eigenvalue_ratio=1.0)
    assert local_information(np.array([[1e300]], dtype=np.float64), c, p, **OPTIONS) == (
        "numerical_failure"
    )


def test_rank_one_float32_loading_does_not_create_local_information():
    jacobian = np.eye(2, dtype=np.float64)
    covariance = Covariance.from_factor(np.array([[0.1, 0.2], [0.125, 0.25]], dtype=np.float32))
    result = local_information(
        jacobian, covariance, (StateParameter("1", 1),) * 2, min_correlation_eigenvalue_ratio=1e-9
    )
    assert result == "singular_covariance"


@pytest.mark.parametrize(
    "kwargs",
    [{"scale": 0}, {"scale": np.nan}, {"unit": ""}, {"upper": np.inf}, {"lower": 3, "upper": 3}],
)
def test_parameter_validation(kwargs):
    with pytest.raises(ValueError):
        StateParameter(**({"unit": "m", "scale": 1} | kwargs))


def test_prior_snapshots_arrays_of_independent_precision():
    state = np.array([1, 3], dtype=np.float32)
    root = np.array([[0, 2]], dtype=np.float64)
    prior = StatePrior(state, root)
    state[0] = 0
    root[0, 1] = 0
    np.testing.assert_array_equal(prior.reference, [1, 3])
    np.testing.assert_array_equal(prior.precision_root, [[0, 2]])
    assert prior.reference.dtype == np.float32 and prior.precision_root.dtype == np.float64
    assert not prior.reference.flags.writeable and not prior.precision_root.flags.writeable
    with pytest.raises(ValueError, match="align"):
        StatePrior(state, root.T)
    with pytest.raises(ValueError, match="finite"):
        StatePrior(state, np.full((1, 2), np.inf, dtype=np.float64))
    with pytest.raises(ValueError, match="dtype"):
        StatePrior(cast(Any, np.array([1, 2], dtype=np.intp)), root)
