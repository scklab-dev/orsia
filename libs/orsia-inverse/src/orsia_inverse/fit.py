"""Fit fixed-covariance nonlinear least squares in physical state coordinates."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_array

from orsia_foundations.covariance import Covariance
from orsia_foundations.precision import require_float_dtype

from .numerical_rank import require_rank_thresholds, retained_rank

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, FloatVector
    from orsia_foundations.covariance import Whitening, WhiteningFailure

    from .model import Predict, StateParameter, StatePrior

type ActiveBound = Literal["none", "lower", "upper"]
type FitConvergence = Literal[
    "gradient_tolerance",
    "cost_change_tolerance",
    "state_step_tolerance",
    "cost_and_step_tolerances",
]

_STOP: dict[int, FitConvergence] = {
    1: "gradient_tolerance",
    2: "cost_change_tolerance",
    3: "state_step_tolerance",
    4: "cost_and_step_tolerances",
}
_BOUND: dict[int, ActiveBound] = {-1: "lower", 0: "none", 1: "upper"}


@dataclass(frozen=True, slots=True, eq=False)
class FitSolution:
    """An accepted state, its raw residual, cost and local rank and uncertainty diagnostics."""

    state: Float64Vector
    reason: FitConvergence
    evaluations: int
    residual: Float64Vector
    cost: float
    data_rank: int
    augmented_rank: int
    active_bounds: tuple[ActiveBound, ...]
    gauss_newton_covariance: Covariance | None = None
    observation_gain: FloatDenseMatrix[np.float64] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class FitRejection:
    """Why the fit supplied no solution and how many predictor calls were consumed."""

    reason: (
        Literal[
            "empty_rows",
            "initial_outside_bounds",
            "initial_unpredictable",
            "evaluation_limit",
            "trial_unpredictable",
            "numerical_failure",
        ]
        | WhiteningFailure
    )
    evaluations: int


@dataclass(frozen=True, slots=True, eq=False)
class SparseFitSolution:
    """The converged least-squares state, in the coordinates supplied to `solve_sparse`.

    Attributes:
        state: Owned, read-only float64 vector in the initial state's coordinate order.
        reason: Solver termination criterion.
        evaluations: Number of joint residual and Jacobian evaluations.
        cost: Half the squared norm of the final residual.
        active_bounds: Solver's active bound classification in state order.
    """

    state: Float64Vector
    reason: FitConvergence
    evaluations: int
    cost: float
    active_bounds: tuple[ActiveBound, ...]


@dataclass(frozen=True, slots=True)
class _Settings:
    step: float
    cost: float
    gradient: float
    budget: int
    rank_absolute: float
    rank_relative: float | None


@dataclass(slots=True, eq=False)
class _Problem:
    y: FloatVector
    predict: Predict
    whitening: Whitening
    scales: Float64Vector
    lower: Float64Vector
    upper: Float64Vector
    prior: StatePrior | None
    evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class _Point:
    z: Float64Vector
    x: Float64Vector
    raw: Float64Vector
    residual: Float64Vector
    jacobian: FloatDenseMatrix[np.float64]
    cost: float


class _Unpredictable(Exception):
    """The predictor could not supply a complete evaluation at this state."""


def fit_state(
    y: FloatVector,
    predict: Predict,
    covariance: Covariance,
    parameters: tuple[StateParameter, ...],
    initial: FloatVector,
    *,
    state_step_tolerance: float,
    cost_change_tolerance: float,
    gradient_tolerance: float,
    max_evaluations: int,
    min_correlation_eigenvalue_ratio: float,
    prior: StatePrior | None = None,
    rank_absolute: float = 0.0,
    rank_relative: float | None = None,
) -> FitSolution | FitRejection:
    """Adjust a physical state using fixed measurement covariance and an optional quadratic prior.

    The predictor returns values and their physical-state Jacobian together, or `None`
    if either is unavailable on any measurement row. SciPy's trust-region reflective
    solver controls the steps and can start slightly inside a bound. An unavailable
    evaluation ends the fit. The budget counts predictor calls, including a failed call.

    Returns:
        The fitted state and diagnostics, or a rejection without a substituted solution.
    Raises:
        ValueError: Invalid inputs or settings, or a malformed predictor result.
    """
    _validate_inputs(y, covariance, parameters, initial, prior)
    tolerances = (state_step_tolerance, cost_change_tolerance, gradient_tolerance)
    _validate_stopping(tolerances, max_evaluations)
    require_rank_thresholds(rank_absolute, rank_relative)
    if not 0 <= min_correlation_eigenvalue_ratio < 1:
        raise ValueError("min_correlation_eigenvalue_ratio must be in [0, 1)")
    if not y.size:
        return FitRejection("empty_rows", 0)
    lower = np.array(
        [p.lower if p.lower is not None else -np.inf for p in parameters], dtype=np.float64
    )
    upper = np.array(
        [p.upper if p.upper is not None else np.inf for p in parameters], dtype=np.float64
    )
    if np.any((initial < lower) | (initial > upper)):
        return FitRejection("initial_outside_bounds", 0)
    whitening = covariance.whitening(
        min_correlation_eigenvalue_ratio=min_correlation_eigenvalue_ratio
    )
    if isinstance(whitening, str):
        return FitRejection(whitening, 0)
    scales = np.array([p.scale for p in parameters], dtype=np.float64)
    problem = _Problem(y.copy(), predict, whitening, scales, lower, upper, prior)
    settings = _Settings(*tolerances, max_evaluations, rank_absolute, rank_relative)
    try:
        return _solve(problem, initial.astype(np.float64), settings)
    except _Unpredictable:
        reason = "initial_unpredictable" if problem.evaluations == 1 else "trial_unpredictable"
        return FitRejection(reason, problem.evaluations)
    except FloatingPointError, np.linalg.LinAlgError:
        return FitRejection("numerical_failure", problem.evaluations)


def solve_sparse(
    evaluate: Callable[[Float64Vector], tuple[Float64Vector, csr_array]],
    initial: Float64Vector,
    bounds: tuple[Float64Vector, Float64Vector],
    *,
    state_step_tolerance: float = 1e-8,
    cost_change_tolerance: float = 1e-8,
    gradient_tolerance: float = 1e-8,
    max_evaluations: int = 100,
) -> SparseFitSolution | FitRejection:
    """Minimize a prepared sum of squares with a CSR Jacobian using TRF and LSMR.

    Args:
        evaluate: Joint residual and Jacobian callback. Read the supplied state as
            an immutable float64 vector. Return a nonempty float64 residual vector
            and a float64 CSR Jacobian with matching rows and columns in state order.
            Keep the same rows at every state and give the solver ownership of both outputs.
        initial: Finite, nonempty float64 state in solver coordinates.
        bounds: Float64 lower and upper vectors in the same coordinates. Use
            negative or positive infinity for an absent lower or upper bound.
        state_step_tolerance: Relative state step tolerance in solver coordinates.
        cost_change_tolerance: Relative cost change tolerance.
        gradient_tolerance: Tolerance on the bound-scaled gradient infinity norm.
        max_evaluations: Positive budget for joint evaluations.
    Returns:
        The converged solution or a rejection without a substituted state. TRF can
        move the initial state slightly inside its bounds before evaluation. For
        a single state coordinate, TRF uses its exact one-column solve.
    Raises:
        ValueError: Invalid inputs, settings or evaluator output shape or dtype.
        Exceptions from the evaluator propagate, except floating-point and linear
        algebra errors, which reject the fit as a numerical failure.
    """
    lower, upper = bounds
    if any(array.dtype != np.float64 for array in (initial, lower, upper)):
        raise ValueError("initial state and bounds must use float64")
    if initial.ndim != 1 or not initial.size or not np.isfinite(initial).all():
        raise ValueError("initial state must be a nonempty finite vector")
    if lower.shape != initial.shape or upper.shape != initial.shape or not np.all(lower < upper):
        raise ValueError("bounds must align with the initial state with lower < upper")
    tolerances = (state_step_tolerance, cost_change_tolerance, gradient_tolerance)
    _validate_stopping(tolerances, max_evaluations)
    if np.any((initial < lower) | (initial > upper)):
        return FitRejection("initial_outside_bounds", 0)
    return _solve_sparse(evaluate, initial, bounds, tolerances, max_evaluations)


def _validate_stopping(tolerances: tuple[float, float, float], budget: int) -> None:
    if (
        not all(isfinite(t) and t > 0 for t in tolerances)
        or max(tolerances) < np.finfo(np.float64).eps
    ):
        raise ValueError(
            "tolerances must be finite and positive, at least one reaching float64 epsilon"
        )
    if type(budget) is not int or budget < 1:
        raise ValueError("max_evaluations must be a positive integer")


def _solve_sparse(
    evaluate: Callable[[Float64Vector], tuple[Float64Vector, csr_array]],
    initial: Float64Vector,
    bounds: tuple[Float64Vector, Float64Vector],
    tolerances: tuple[float, float, float],
    budget: int,
) -> SparseFitSolution | FitRejection:
    last_state: Float64Vector | None = None
    last_point: tuple[Float64Vector, csr_array] | None = None
    evaluations = 0
    caller_errstate = np.geterr()

    def point(z: Float64Vector) -> tuple[Float64Vector, csr_array]:
        nonlocal last_state, last_point, evaluations
        if last_point is None or not np.array_equal(last_state, z):
            evaluations += 1
            state = z.copy()
            state.flags.writeable = False
            with np.errstate(**caller_errstate):
                residual, jacobian = evaluate(state)
            _validate_sparse_point(residual, jacobian, state.size, last_point)
            last_state, last_point = state, (residual, jacobian)
        return last_point

    single_coordinate = initial.size == 1

    def jacobian_at(z: Float64Vector) -> csr_array | FloatDenseMatrix[np.float64]:
        residual, jacobian = point(z)
        if not np.isfinite(jacobian.T @ residual).all():
            raise FloatingPointError("nonfinite gradient")
        if single_coordinate:
            # SciPy's LSMR trust-region step can require a second state dimension.
            return jacobian.toarray()
        return jacobian

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            xtol, ftol, gtol = tolerances
            result = least_squares(
                lambda z: point(z)[0],
                initial,
                jac=jacobian_at,
                bounds=bounds,
                method="trf",
                tr_solver="exact" if single_coordinate else "lsmr",
                ftol=ftol,
                xtol=xtol,
                gtol=gtol,
                max_nfev=budget,
            )
    except FloatingPointError, np.linalg.LinAlgError:
        return FitRejection("numerical_failure", evaluations)
    if result.status == 0:
        return FitRejection("evaluation_limit", evaluations)
    reason = _STOP.get(result.status)
    if reason is None:
        return FitRejection("numerical_failure", evaluations)
    state = result.x.copy()
    state.flags.writeable = False
    return SparseFitSolution(
        state, reason, evaluations, float(result.cost), tuple(_BOUND[b] for b in result.active_mask)
    )


def _validate_sparse_point(
    residual: Float64Vector,
    jacobian: csr_array,
    columns: int,
    previous: tuple[Float64Vector, csr_array] | None,
) -> None:
    if residual.ndim != 1 or not residual.size or residual.dtype != np.float64:
        raise ValueError("residual must be a nonempty float64 vector")
    if previous is not None and residual.shape != previous[0].shape:
        raise ValueError("residual row count must stay fixed")
    if (
        not isinstance(jacobian, csr_array)
        or jacobian.dtype != np.float64
        or jacobian.shape != (residual.size, columns)
    ):
        raise ValueError("CSR Jacobian must be float64 and align with residual and state axes")
    if not np.isfinite(residual @ residual) or not np.isfinite(jacobian.data).all():
        raise FloatingPointError("nonfinite residual norm or Jacobian")


def _validate_inputs(
    y: FloatVector,
    covariance: Covariance,
    parameters: tuple[StateParameter, ...],
    initial: FloatVector,
    prior: StatePrior | None,
) -> None:
    require_float_dtype(y.dtype)
    require_float_dtype(initial.dtype)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("measurements must be a finite vector")
    if not parameters or initial.shape != (len(parameters),) or not np.isfinite(initial).all():
        raise ValueError("initial state must be finite with one entry per parameter")
    if covariance.shape != (y.size, y.size):
        raise ValueError("covariance must have both axes in measurement order")
    if prior is not None and prior.reference.shape != initial.shape:
        raise ValueError("prior state must match parameter order")


def _evaluate(problem: _Problem, z: Float64Vector) -> _Point:
    with np.errstate(over="raise", invalid="raise"):
        # Rounding on the scale conversion must not place x outside a physical bound.
        x = np.clip(z * problem.scales, problem.lower, problem.upper)
    problem.evaluations += 1
    result = problem.predict(x.copy())
    if result is None:
        raise _Unpredictable
    values, jac = result
    require_float_dtype(values.dtype)
    require_float_dtype(jac.dtype)
    if values.shape != problem.y.shape or jac.shape != (problem.y.size, x.size):
        raise ValueError("predictor values and jacobian must align with measurement and state axes")
    if not np.isfinite(values).all() or not np.isfinite(jac).all():
        raise ValueError(
            "predictor values and jacobian must be finite, or the predictor must return None"
        )
    with np.errstate(over="raise", invalid="raise"):
        raw = values.astype(np.float64) - problem.y
        residual = problem.whitening.apply(raw)
        matrix = problem.whitening.apply_columns(jac) * problem.scales
        if (prior := problem.prior) is not None:
            residual = np.concatenate((residual, prior.precision_root @ (x - prior.reference)))
            matrix = np.vstack((matrix, prior.precision_root * problem.scales))
        cost = float(0.5 * (residual @ residual))
    if not isfinite(cost) or not np.isfinite(matrix).all():
        raise FloatingPointError("nonfinite residual cost or jacobian")
    return _Point(z.copy(), x, raw, residual, matrix, cost)


def _solve(
    problem: _Problem, initial: Float64Vector, settings: _Settings
) -> FitSolution | FitRejection:
    last: _Point | None = None
    accepted: _Point | None = None
    caller_errstate = np.geterr()

    def residual(z: Float64Vector) -> Float64Vector:
        nonlocal last
        # Keep the caller's floating-point error policy inside its predictor.
        with np.errstate(**caller_errstate):
            last = _evaluate(problem, z)
        return last.residual

    def jacobian(z: Float64Vector) -> FloatDenseMatrix[np.float64]:
        # TRF requests the Jacobian at the initial and accepted states, after the residual.
        nonlocal accepted
        if last is None or not np.array_equal(last.z, z):
            raise FloatingPointError("TRF requested a Jacobian without a matching residual")
        # A BLAS dot product can overflow without raising under np.errstate.
        if not np.isfinite(last.jacobian.T @ last.residual).all():
            raise FloatingPointError("nonfinite gradient")
        accepted = last
        return accepted.jacobian

    with np.errstate(over="raise", invalid="raise"):
        z0 = initial / problem.scales
        lower = problem.lower / problem.scales
        upper = problem.upper / problem.scales
        if np.any(lower >= upper):
            raise FloatingPointError("distinct bounds coincide in scaled coordinates")
        result = least_squares(
            residual,
            z0,
            jac=jacobian,
            bounds=(lower, upper),
            method="trf",
            ftol=settings.cost,
            xtol=settings.step,
            gtol=settings.gradient,
            max_nfev=settings.budget,
        )
    if result.status == 0:
        return FitRejection("evaluation_limit", problem.evaluations)
    reason = _STOP.get(result.status)
    if reason is None or accepted is None or not np.array_equal(accepted.z, result.x):
        return FitRejection("numerical_failure", problem.evaluations)
    bounds = tuple(_BOUND[b] for b in result.active_mask)
    return _solution(problem, accepted, reason, bounds, settings)


def _solution(
    problem: _Problem,
    point: _Point,
    reason: FitConvergence,
    bounds: tuple[ActiveBound, ...],
    settings: _Settings,
) -> FitSolution:
    data = point.jacobian[: problem.y.size]
    rank_args = (settings.rank_absolute, settings.rank_relative)
    data_rank = retained_rank(np.linalg.svd(data, compute_uv=False), data.shape, *rank_args)
    u, s, vt = np.linalg.svd(point.jacobian, full_matrices=False)
    rank = retained_rank(s, point.jacobian.shape, *rank_args)
    covariance, gain = None, None
    if rank == point.x.size and all(b == "none" for b in bounds):
        covariance, gain = _diagnostics(problem, u[: problem.y.size], s, vt)
    point.x.flags.writeable = False
    point.raw.flags.writeable = False
    return FitSolution(
        point.x,
        reason,
        problem.evaluations,
        point.raw,
        point.cost,
        data_rank,
        rank,
        bounds,
        covariance,
        gain,
    )


def _diagnostics(
    problem: _Problem,
    u_data: FloatDenseMatrix[np.float64],
    singular: Float64Vector,
    right: FloatDenseMatrix[np.float64],
) -> tuple[Covariance | None, FloatDenseMatrix[np.float64] | None]:
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            root = problem.scales[:, None] * (right.T / singular)
            cov = Covariance.from_factor(root)
            gain = problem.whitening.apply_transpose_columns(u_data @ root.T).T
        gain.flags.writeable = False
        return cov, gain
    except ValueError, FloatingPointError, np.linalg.LinAlgError:
        return None, None
