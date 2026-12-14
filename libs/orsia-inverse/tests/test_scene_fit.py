from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event, get_ident
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_allclose

from orsia_foundations.covariance import Covariance
from orsia_inverse.blocks import (
    BlockFitRejection,
    BlockFitSolution,
    BlockProblem,
    MeasurementBlock,
    fit_blocks,
)
from orsia_inverse.fit import FitSolution, fit_state
from orsia_inverse.model import StateParameter, StatePrior

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, FloatVector
    from orsia_inverse.model import Predict


def _f64(values: list[float]) -> FloatVector:
    return np.array(values, dtype=np.float64)


def _model(r: float, g: float) -> tuple[FloatVector, FloatDenseMatrix]:
    return _f64([r * g, r, 2 * g + r**2]), np.array([[g, r], [1, 0], [2 * r, 2]], dtype=np.float64)


def _simple(*, predict: Predict | None = None) -> BlockProblem:
    def linear(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
        return x, np.ones((1, 1), dtype=np.float64)

    return BlockProblem(
        (
            MeasurementBlock(
                "first", _f64([2]), Covariance.from_variances(_f64([1])), (0,), predict or linear
            ),
        ),
        (StateParameter("m", 0.1, 0, 3),),
        _f64([1]),
    )


def test_scene_matches_dense_fit_with_fixed_correlations_and_selected_prior() -> None:
    # The two reflectances use different scales, and both blocks constrain one gain.
    # Neither the measurement nor the prior columns need to be sorted.
    c1 = np.array([[0.5, 0.1, 0.2], [0.1, 0.4, 0.05], [0.2, 0.05, 0.7]], dtype=np.float64)
    c2 = np.array([[0.6, -0.2, 0], [-0.2, 0.5, 0.1], [0, 0.1, 0.4]], dtype=np.float64)
    y1 = _model(0.35, 2.1)[0] + _f64([0.03, -0.04, 0.02])
    y2 = _model(0.75, 2.1)[0] + _f64([-0.02, 0.01, 0.09])

    def first(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
        assert x.dtype == np.float64 and not x.flags.writeable
        y, jac = _model(float(x[1]), float(x[0]))
        return y, jac[:, ::-1]

    def second(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
        return _model(float(x[0]), float(x[1]))

    parameters = (
        StateParameter("1", 0.1, 0, 1),
        StateParameter("1", 1, 0, 1),
        StateParameter("1", 10, 0.1, 5),
    )
    root = np.array([[0.7, -0.4], [0.0, 0.3]], dtype=np.float64)
    reference = _f64([1.7, 0.4])
    prior = StatePrior(reference, root)
    blocks = (
        MeasurementBlock("a", y1, Covariance.from_matrix(c1), (2, 0), first),
        MeasurementBlock("b", y2, Covariance.from_matrix(c2), (1, 2), second),
    )
    problem = BlockProblem(blocks, parameters, _f64([0.6, 0.25, 1.4]), (2,), (((2, 0), prior),))

    def dense_predict(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
        va, ja = _model(float(x[0]), float(x[2]))
        vb, jb = _model(float(x[1]), float(x[2]))
        jac = np.zeros((6, 3), dtype=np.float64)
        jac[:3, 0], jac[:3, 2] = ja.T
        jac[3:, 1], jac[3:, 2] = jb.T
        return np.concatenate((va, vb)), jac

    covariance = np.zeros((6, 6), dtype=np.float64)
    covariance[:3, :3], covariance[3:, 3:] = c1, c2
    prior_dense = np.zeros((2, 3), dtype=np.float64)
    prior_dense[:, 2], prior_dense[:, 0] = root.T
    dense = fit_state(
        np.concatenate((y1, y2)),
        dense_predict,
        Covariance.from_matrix(covariance),
        parameters,
        problem.initial_state,
        prior=StatePrior(_f64([0.4, 0, 1.7]), prior_dense),
        state_step_tolerance=1e-10,
        cost_change_tolerance=1e-14,
        gradient_tolerance=1e-10,
        max_evaluations=100,
        min_correlation_eigenvalue_ratio=0,
    )
    assert isinstance(dense, FitSolution)
    assert dense.data_rank == 3  # The measurements alone locally distinguish the gain.
    serial = fit_blocks(problem, cost_change_tolerance=1e-14)
    assert isinstance(serial, BlockFitSolution)
    assert not serial.state.flags.writeable
    assert_allclose(serial.state, dense.state, atol=1e-7, rtol=0)
    assert_allclose(serial.cost, dense.cost, atol=1e-14, rtol=0)
    assert serial.active_bounds == ("none", "none", "none")
    for workers in (2, 4, 8):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parallel = fit_blocks(problem, executor=pool, cost_change_tolerance=1e-14)
            assert pool.submit(pow, 2, 3).result() == 8
        assert isinstance(parallel, BlockFitSolution)
        assert_allclose(parallel.state, serial.state, atol=1e-13, rtol=0)
        assert_allclose(parallel.cost, serial.cost, atol=1e-15, rtol=0)
        assert (parallel.stop_reason, parallel.evaluations) == (
            serial.stop_reason,
            serial.evaluations,
        )


def test_fit_preserves_physical_bounds_and_reports_active_bound() -> None:
    calls: list[float] = []
    caller = get_ident()

    def linear(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
        assert get_ident() == caller
        assert 0 <= x[0] <= 1.5
        calls.append(float(x[0]))
        return x, np.ones((1, 1), dtype=np.float64)

    problem = replace(_simple(predict=linear), parameters=(StateParameter("m", 5, 0, 1.5),))
    result = fit_blocks(problem)
    assert result.evaluations == len(calls)
    assert isinstance(result, BlockFitSolution)
    assert_allclose(result.state, [1.5], atol=1e-7, rtol=0)
    assert result.active_bounds == ("upper",)
    assert_allclose(result.cost, 0.125, atol=1e-7, rtol=0)


def test_snapshots_and_constant_measurement_rows() -> None:
    observation = np.array([3], dtype=np.float32)
    start = np.array([0.75], dtype=np.float32)

    def constant(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix]:
        assert x.shape == (0,)
        return np.array([1], dtype=np.float32), np.empty((1, 0), dtype=np.float32)

    problem = _simple()
    block = MeasurementBlock(
        "constant", observation, Covariance.from_variances(_f64([4])), (), constant
    )
    problem = replace(problem, initial_state=start, blocks=(*problem.blocks, block))
    observation[:] = 99
    start[:] = 99
    assert problem.initial_state.dtype == block.observations.dtype == np.float32
    assert not problem.initial_state.flags.writeable and not block.observations.flags.writeable
    result = fit_blocks(problem)
    assert isinstance(result, BlockFitSolution)
    assert_allclose(result.state, [2], atol=1e-7, rtol=0)
    assert_allclose(result.cost, 0.5, atol=1e-14, rtol=0)


@pytest.mark.parametrize("trial", [False, True])
def test_unavailable_state_rejects_without_changing_rows(trial: bool) -> None:
    def unavailable(x: FloatVector) -> tuple[FloatVector, FloatDenseMatrix] | None:
        if trial and x[0] == 1:
            return x, np.ones((1, 1), dtype=np.float64)
        return None

    result = fit_blocks(_simple(predict=unavailable))
    assert isinstance(result, BlockFitRejection)
    assert result.stop_reason == ("trial_unpredictable" if trial else "initial_unpredictable")
    assert result.evaluations == (2 if trial else 1)
    assert result.failed_block_id == "first"


def test_parallel_failure_uses_block_order_and_drains_a_bounded_window() -> None:
    caller = get_ident()
    barrier = Barrier(2, timeout=5)
    second_started = Event()
    third_started = Event()

    def first(_: FloatVector) -> None:
        assert caller != get_ident()
        barrier.wait()
        assert second_started.wait(timeout=5)
        return None

    def second(_: FloatVector) -> None:
        barrier.wait()
        second_started.set()
        return None

    def forbidden(_: FloatVector) -> None:
        third_started.set()

    problem = _simple(predict=first)
    block = problem.blocks[0]
    problem = replace(
        problem,
        blocks=(
            block,
            replace(block, block_id="second", predict=second),
            replace(block, block_id="third", predict=forbidden),
        ),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = fit_blocks(problem, executor=pool, max_in_flight=2)
        assert pool.submit(pow, 2, 3).result() == 8
    assert isinstance(result, BlockFitRejection)
    assert result.failed_block_id == "first"
    assert result.stop_reason == "initial_unpredictable"
    assert not third_started.is_set()


def test_rejections_before_and_during_solve() -> None:
    problem = _simple()
    outside = fit_blocks(replace(problem, initial_state=_f64([4])))
    assert outside == BlockFitRejection("initial_outside_bounds", 0)
    exhausted = fit_blocks(problem, max_evaluations=1)
    assert exhausted == BlockFitRejection("evaluation_limit", 1)
    block = replace(problem.blocks[0], covariance=Covariance.from_variances(_f64([0])))
    singular = fit_blocks(replace(problem, blocks=(block,)))
    assert singular == BlockFitRejection("singular_covariance", 0, failed_block_id="first")
    scaled = fit_blocks(replace(problem, parameters=(StateParameter("m", 1e-320),)))
    assert scaled == BlockFitRejection("numerical_failure", 0)


def test_invalid_problem_data_and_settings() -> None:
    problem = _simple()
    block = problem.blocks[0]
    with pytest.raises(ValueError, match="covariance axes"):
        replace(block, observations=_f64([1, 2]))
    with pytest.raises(ValueError, match="finite vector"):
        replace(block, observations=_f64([np.nan]))
    with pytest.raises(ValueError, match="ID"):
        replace(block, block_id="")
    with pytest.raises(ValueError, match="one entry per parameter"):
        replace(problem, initial_state=_f64([1, 2]))
    with pytest.raises(ValueError, match="unique IDs"):
        replace(problem, blocks=(block, block))
    with pytest.raises(ValueError, match="distinct"):
        replace(problem, blocks=(replace(block, state_columns=(0, 0)),))
    with pytest.raises(ValueError, match="integer indices"):
        replace(problem, shared_columns=(1,))
    with pytest.raises(ValueError, match="prior state"):
        replace(problem, priors=(((0,), StatePrior(_f64([1, 2]), np.eye(2, dtype=np.float64))),))
    with pytest.raises(ValueError, match="max_in_flight"):
        fit_blocks(problem, max_in_flight=0)
    with pytest.raises(ValueError, match="eigenvalue_ratio"):
        fit_blocks(problem, min_correlation_eigenvalue_ratio=1)


@pytest.mark.parametrize(
    ("values", "jacobian", "message"),
    [
        (_f64([0, 1]), np.ones((1, 1), dtype=np.float64), "shape mismatch"),
        (_f64([0]), np.array([[np.inf]], dtype=np.float64), "must be finite"),
    ],
)
def test_malformed_predictions_raise(
    values: FloatVector, jacobian: FloatDenseMatrix, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        fit_blocks(_simple(predict=lambda _: (values, jacobian)))
