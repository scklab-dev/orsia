"""Fit one state to fixed measurement blocks with local and shared coordinates."""

from collections import deque
from concurrent.futures import wait
from contextlib import closing
from dataclasses import dataclass
from itertools import chain, islice
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.precision import require_float_dtype

from .fit import FitRejection, solve_sparse

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from concurrent.futures import Executor, Future

    from numpy.typing import NDArray

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, FloatVector
    from orsia_foundations.covariance import Covariance, Whitening, WhiteningFailure
    from orsia_foundations.precision import Float

    from .fit import ActiveBound, FitConvergence
    from .model import Predict, StateParameter, StatePrior


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementBlock:
    """Fixed measurement rows and their forward model.

    Attributes:
        block_id: Nonempty ID, unique within a block problem.
        observations: Owned, read-only snapshot of a nonempty float32 or float64
            vector of M observations, in the predictor's row order and units.
        covariance: Fixed centered error covariance on those rows, in the
            products of the observation units. Blocks have zero cross-covariance.
        state_columns: K distinct zero-based Python integer indices in the global
            state. Use an empty tuple for a constant prediction.
        predict: Receives a read-only float64 vector of physical coordinates in
            `state_columns` order. Returns float32 or float64 prediction `(M,)`
            and physical-state Jacobian `(M, K)` in observation and selected state
            order, or `None` if the complete evaluation is unavailable. Returned
            arrays must remain stable while the block consumes them. Concurrent
            calls must be independent of execution order and safe to overlap.
    """

    block_id: str
    observations: FloatVector
    covariance: Covariance
    state_columns: tuple[int, ...]
    predict: Predict

    def __post_init__(self) -> None:
        if not self.block_id:
            raise ValueError("a block requires a nonempty ID")
        observations = _snapshot_vector(self.observations, "observations")
        if self.covariance.shape != (observations.size, observations.size):
            raise ValueError("covariance axes must align with the block observations")
        object.__setattr__(self, "observations", observations)


@dataclass(frozen=True, slots=True, eq=False)
class BlockProblem:
    """A fixed measurement layout and the state coordinates for a joint fit.

    Attributes:
        blocks: Nonempty tuple of measurement blocks, in assembly order.
        parameters: Nonempty tuple in global state order. Each parameter declares
            its unit, numerical scale and optional physical bounds.
        initial_state: Owned, read-only snapshot of a finite float32 or float64
            vector in global state order and physical units.
        shared_columns: Optional labels for shared coordinates, given as distinct
            global indices. Reusing an index across blocks always selects the same
            coordinate, even when the index has no label.
        priors: Pairs of distinct global indices and a quadratic prior in that
            index order, in physical coordinates. Priors add independent rows;
            use small groups to retain a sparse layout.
    """

    blocks: tuple[MeasurementBlock, ...]
    parameters: tuple[StateParameter, ...]
    initial_state: FloatVector
    shared_columns: tuple[int, ...] = ()
    priors: tuple[tuple[tuple[int, ...], StatePrior], ...] = ()

    def __post_init__(self) -> None:
        state = _snapshot_vector(self.initial_state, "initial state")
        if state.size != len(self.parameters):
            raise ValueError("initial state must have one entry per parameter")
        if not self.blocks or len({block.block_id for block in self.blocks}) != len(self.blocks):
            raise ValueError("provide at least one measurement block with unique IDs")
        _validate_columns(self.shared_columns, state.size, "shared_columns")
        for block in self.blocks:
            _validate_columns(block.state_columns, state.size, f"block {block.block_id!r}")
        for columns, prior in self.priors:
            _validate_columns(columns, state.size, "prior")
            if prior.reference.size != len(columns):
                raise ValueError("prior state must match its selected columns")
        object.__setattr__(self, "initial_state", state)


@dataclass(frozen=True, slots=True, eq=False)
class BlockFitSolution:
    """A converged joint fit in physical coordinates.

    Attributes:
        stop_reason: Convergence criterion met by the solver.
        evaluations: Number of joint residual and Jacobian evaluations.
        state: Owned, read-only float64 vector in global parameter order and
            physical units.
        cost: Half the sum of squared whitened measurement and prior residuals.
        active_bounds: One bound classification per parameter in global order.
    """

    stop_reason: FitConvergence
    evaluations: int
    state: Float64Vector
    cost: float
    active_bounds: tuple[ActiveBound, ...]


@dataclass(frozen=True, slots=True)
class BlockFitRejection:
    """The reason a joint fit supplied no solution.

    Attributes:
        stop_reason: Failure that prevented the fit from returning a state.
        evaluations: Number of attempted joint evaluations, including a failed
            evaluation and excluding covariance and bound checks before the solve.
        failed_block_id: ID of the first block in assembly order with unavailable
            whitening or prediction. Other failures have no block ID.
    """

    stop_reason: (
        WhiteningFailure
        | Literal[
            "empty_rows",
            "initial_outside_bounds",
            "initial_unpredictable",
            "trial_unpredictable",
            "evaluation_limit",
            "numerical_failure",
        ]
    )
    evaluations: int
    failed_block_id: str | None = None


def fit_blocks(
    problem: BlockProblem,
    *,
    executor: Executor | None = None,
    max_in_flight: int = 16,
    min_correlation_eigenvalue_ratio: float = 0.0,
    state_step_tolerance: float = 1e-8,
    cost_change_tolerance: float = 1e-8,
    gradient_tolerance: float = 1e-8,
    max_evaluations: int = 100,
) -> BlockFitSolution | BlockFitRejection:
    """Adjust all blocks and priors together in one bounded, sparse least-squares fit.

    Args:
        problem: Fixed blocks, priors and physical state coordinates.
        executor: Caller-owned executor whose tasks run in the same process and
            interpreter. `None` evaluates the blocks in order on the calling thread.
            The caller manages executor lifetime and worker count.
        max_in_flight: Positive cap on submitted block evaluations not yet assembled.
        min_correlation_eigenvalue_ratio: Threshold in [0, 1) for each block's
            covariance whitening. The ratio for its correlation must exceed it.
        state_step_tolerance: Relative state step tolerance in scaled coordinates.
        cost_change_tolerance: Relative cost change tolerance.
        gradient_tolerance: Tolerance on the bound-scaled gradient infinity norm.
        max_evaluations: Positive budget of joint evaluations.
    Returns:
        A `BlockFitSolution` in physical units or a `BlockFitRejection` without
        a state. If a predictor returns `None`, the rejection identifies the first
        unavailable block in assembly order. The fit cancels pending work where
        possible and waits for running blocks to finish. The executor stays open.
    Raises:
        ValueError: Invalid settings or malformed prediction values or Jacobian.
        Other predictor and executor exceptions propagate, except floating-point
        and linear algebra errors, which reject the fit as a numerical failure.
    """
    if type(max_in_flight) is not int or max_in_flight < 1:
        raise ValueError("max_in_flight must be a positive integer")
    if not 0 <= min_correlation_eigenvalue_ratio < 1:
        raise ValueError("min_correlation_eigenvalue_ratio must be in [0, 1)")
    state = _Scaling.from_parameters(problem.parameters)
    if np.any((problem.initial_state < state.lower) | (problem.initial_state > state.upper)):
        return BlockFitRejection("initial_outside_bounds", 0)
    try:
        initial, bounds = state.to_solver(problem.initial_state)
    except FloatingPointError:
        return BlockFitRejection("numerical_failure", 0)

    blocks: list[_PreparedBlock] = []
    for block in problem.blocks:
        whitening = block.covariance.whitening(
            min_correlation_eigenvalue_ratio=min_correlation_eigenvalue_ratio
        )
        if isinstance(whitening, str):
            return BlockFitRejection(whitening, 0, failed_block_id=block.block_id)
        columns = np.asarray(block.state_columns, dtype=np.intp)
        blocks.append(_PreparedBlock(block, columns, state.scales[columns], whitening))

    evaluate = _BlockEvaluation(problem, state, blocks, executor, max_in_flight)
    try:
        result = solve_sparse(
            evaluate,
            initial,
            bounds,
            state_step_tolerance=state_step_tolerance,
            cost_change_tolerance=cost_change_tolerance,
            gradient_tolerance=gradient_tolerance,
            max_evaluations=max_evaluations,
        )
    except _Unavailable as error:
        reason = "initial_unpredictable" if evaluate.count == 1 else "trial_unpredictable"
        return BlockFitRejection(reason, evaluate.count, failed_block_id=error.block_id)
    if isinstance(result, FitRejection):
        return BlockFitRejection(result.reason, result.evaluations)
    physical = state.to_physical(result.state)
    physical.flags.writeable = False
    return BlockFitSolution(
        result.reason, result.evaluations, physical, result.cost, result.active_bounds
    )


def _snapshot_vector[P: Float](
    values: np.ndarray[tuple[int], np.dtype[P]], label: str
) -> np.ndarray[tuple[int], np.dtype[P]]:
    require_float_dtype(values.dtype)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"{label} must be a nonempty finite vector")
    retained = values.copy()
    retained.flags.writeable = False
    return retained


def _validate_columns(columns: tuple[int, ...], width: int, label: str) -> None:
    if any(type(j) is not int or not 0 <= j < width for j in columns):
        raise ValueError(f"{label}: state columns must be integer indices in global state order")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{label}: state columns must be distinct")


@dataclass(frozen=True, slots=True, eq=False)
class _Scaling:
    scales: Float64Vector
    lower: Float64Vector
    upper: Float64Vector

    @classmethod
    def from_parameters(cls, parameters: tuple[StateParameter, ...]) -> _Scaling:
        return cls(
            np.array([p.scale for p in parameters], dtype=np.float64),
            np.array(
                [p.lower if p.lower is not None else -np.inf for p in parameters], dtype=np.float64
            ),
            np.array(
                [p.upper if p.upper is not None else np.inf for p in parameters], dtype=np.float64
            ),
        )

    def to_solver(
        self, initial: FloatVector
    ) -> tuple[Float64Vector, tuple[Float64Vector, Float64Vector]]:
        with np.errstate(over="raise", invalid="raise"):
            start = initial / self.scales
            lower, upper = self.lower / self.scales, self.upper / self.scales
        if np.any(lower >= upper):
            raise FloatingPointError("distinct bounds coincide in scaled coordinates")
        return start, (lower, upper)

    def to_physical(self, z: Float64Vector) -> Float64Vector:
        with np.errstate(over="raise", invalid="raise"):
            # Roundoff in z * scale can otherwise cross a physical bound.
            return np.clip(z * self.scales, self.lower, self.upper)


class _Unavailable(Exception):
    def __init__(self, block_id: str) -> None:
        super().__init__(block_id)
        self.block_id = block_id


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedBlock:
    block: MeasurementBlock
    columns: NDArray[np.intp]
    scales: Float64Vector
    whitening: Whitening

    def evaluate(self, x: Float64Vector) -> tuple[Float64Vector, FloatDenseMatrix[np.float64]]:
        local = x[self.columns]
        local.flags.writeable = False
        result = self.block.predict(local)
        if result is None:
            raise _Unavailable(self.block.block_id)
        values, jac = result
        require_float_dtype(values.dtype)
        require_float_dtype(jac.dtype)
        observations = self.block.observations
        if values.shape != observations.shape or jac.shape != (observations.size, local.size):
            raise ValueError(
                f"block {self.block.block_id!r}: prediction or Jacobian shape mismatch"
            )
        if not np.isfinite(values).all() or not np.isfinite(jac).all():
            raise ValueError(
                f"block {self.block.block_id!r}: prediction and Jacobian must be finite"
            )
        with np.errstate(over="raise", invalid="raise"):
            residual = self.whitening.apply(values.astype(np.float64, copy=False) - observations)
            matrix = self.whitening.apply_columns(jac) * self.scales
        return residual, matrix


@dataclass(frozen=True, slots=True, eq=False)
class _Pattern:
    shape: tuple[int, int]
    indices: NDArray[np.intp]
    indptr: NDArray[np.intp]
    spans: tuple[tuple[slice, slice], ...]

    @classmethod
    def from_rows(cls, width: int, groups: Iterable[tuple[int, tuple[int, ...]]]) -> _Pattern:
        specs = tuple(groups)
        rows = sum(count for count, _ in specs)
        indices = np.empty(sum(count * len(cols) for count, cols in specs), dtype=np.intp)
        indptr = np.empty(rows + 1, dtype=np.intp)
        indptr[0] = 0
        spans = []
        row = entry = 0
        for count, columns in specs:
            size = len(columns)
            row_span = slice(row, row + count)
            entry_span = slice(entry, entry + count * size)
            spans.append((row_span, entry_span))
            indices[entry_span].reshape((count, size))[:] = np.asarray(columns, dtype=np.intp)
            indptr[row + 1 : row + count + 1] = entry + size * np.arange(
                1, count + 1, dtype=np.intp
            )
            row += count
            entry += count * size
        return cls((rows, width), indices, indptr, tuple(spans))


class _BlockEvaluation:
    def __init__(
        self,
        problem: BlockProblem,
        state: _Scaling,
        blocks: list[_PreparedBlock],
        executor: Executor | None,
        max_in_flight: int,
    ) -> None:
        rows = ((block.observations.size, block.state_columns) for block in problem.blocks)
        prior_rows = ((prior.precision_root.shape[0], cols) for cols, prior in problem.priors)
        self.pattern = _Pattern.from_rows(problem.initial_state.size, chain(rows, prior_rows))
        self.blocks = blocks
        self.priors = tuple(
            (np.asarray(cols, dtype=np.intp), prior) for cols, prior in problem.priors
        )
        self.state = state
        self.executor = executor
        self.max_in_flight = max_in_flight
        self.count = 0

    def __call__(self, z: Float64Vector) -> tuple[Float64Vector, csr_array]:
        self.count += 1
        x = self.state.to_physical(z)
        pattern = self.pattern
        residual = np.empty(pattern.shape[0], dtype=np.float64)
        data = np.empty(pattern.indices.size, dtype=np.float64)
        spans = iter(pattern.spans)
        with closing(self._measurements(x)) as blocks:
            for values, jac in blocks:
                rows, entries = next(spans)
                residual[rows] = values
                data[entries] = jac.ravel()
        with np.errstate(over="raise", invalid="raise"):
            for (columns, prior), (rows, entries) in zip(self.priors, spans, strict=True):
                residual[rows] = prior.precision_root @ (x[columns] - prior.reference)
                data[entries] = (prior.precision_root * self.state.scales[columns]).ravel()
        return residual, csr_array((data, pattern.indices, pattern.indptr), shape=pattern.shape)

    def _measurements(
        self, x: Float64Vector
    ) -> Generator[tuple[Float64Vector, FloatDenseMatrix[np.float64]]]:
        if (executor := self.executor) is None:
            for block in self.blocks:
                yield block.evaluate(x)
            return

        caller_errstate = np.geterr()

        def run(block: _PreparedBlock) -> tuple[Float64Vector, FloatDenseMatrix[np.float64]]:
            with np.errstate(**caller_errstate):
                return block.evaluate(x)

        blocks = iter(self.blocks)
        pending: deque[Future[tuple[Float64Vector, FloatDenseMatrix[np.float64]]]] = deque()
        try:
            for block in islice(blocks, self.max_in_flight):
                pending.append(executor.submit(run, block))
            while pending:
                yield pending[0].result()
                pending.popleft()
                if (block := next(blocks, None)) is not None:
                    pending.append(executor.submit(run, block))
        finally:
            wait([future for future in pending if not future.cancel()])
