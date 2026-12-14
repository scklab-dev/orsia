from typing import TYPE_CHECKING

import numpy as np
from numpy.testing import assert_allclose

from orsia_foundations.covariance import Covariance
from orsia_inverse.blocks import (
    BlockFitRejection,
    BlockFitSolution,
    BlockProblem,
    MeasurementBlock,
    fit_blocks,
)
from orsia_inverse.model import StateParameter

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, FloatVector


def _identity(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
    return x, np.eye(x.size, dtype=np.float64)


def test_joint_fit_keeps_row_weights_and_shares_a_reordered_coordinate() -> None:
    observations = np.array([3, 8], dtype=np.float32)
    variances = np.array([1, 4], dtype=np.float32)
    first = MeasurementBlock(
        "pair", observations, Covariance.from_variances(variances), (1, 0), _identity
    )
    second = MeasurementBlock(
        "repeat", observations[1:], Covariance.from_variances(variances[1:]), (1,), _identity
    )
    problem = BlockProblem(
        (first, second),
        (StateParameter("m", 2), StateParameter("m", 0.5)),
        np.zeros(2, dtype=np.float64),
    )
    observations[:] = 0
    variances[:] = 0
    result = fit_blocks(problem)
    assert isinstance(result, BlockFitSolution)
    # Coordinate 0 fits 8 exactly. Coordinate 1 fits (3 + 8/4) / (1 + 1/4).
    assert_allclose(result.state, [8, 4], atol=1e-10, rtol=0)
    assert_allclose(result.cost, 2.5, atol=1e-12, rtol=0)


def test_unavailable_trial_rejects_even_when_another_block_can_fit_alone() -> None:
    def limited(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix] | None:
        return _identity(x) if x[0] == 0 else None

    y = np.ones(1, dtype=np.float64)
    covariance = Covariance.from_variances(y)
    blocks = (
        MeasurementBlock("full", y, covariance, (0,), _identity),
        MeasurementBlock("limited", y, covariance, (0,), limited),
    )
    problem = BlockProblem(blocks, (StateParameter("m", 1),), np.zeros_like(y))
    result = fit_blocks(problem)
    assert isinstance(result, BlockFitRejection)
    assert (result.stop_reason, result.failed_block_id) == ("trial_unpredictable", "limited")
    assert result.evaluations == 2
