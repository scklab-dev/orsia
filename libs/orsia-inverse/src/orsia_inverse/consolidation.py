"""Consolidate correlated local estimates with a sparse quadratic penalty."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from orsia_foundations.precision import require_float_dtype

if TYPE_CHECKING:
    from scipy.sparse import csr_array

    from orsia_foundations.arrays import Float64Vector, FloatVector
    from orsia_foundations.covariance import Covariance


@dataclass(frozen=True, slots=True, eq=False)
class ConsolidatedEstimates:
    """Solution of the unconstrained identity-observation problem.

    Attributes:
        state: Owned, read-only float64 vector in input order and units.
        data_cost: Half the squared correction in the covariance metric.
        penalty_cost: Half the squared norm of the normalized penalty rows.
        iterations: Number of conjugate gradient steps.
        relative_residual: Recomputed relative residual on the penalty axis,
            zero when the input already satisfies all penalty rows exactly.
    """

    state: Float64Vector
    data_cost: float
    penalty_cost: float
    iterations: int
    relative_residual: float


def consolidate_estimates(
    estimates: FloatVector,
    covariance: Covariance,
    penalty: csr_array,
    *,
    relative_tolerance: float = 1e-10,
    max_iterations: int = 1000,
) -> ConsolidatedEstimates:
    """Adjust correlated estimates without assembling a global identity Jacobian.

    Args:
        estimates: Borrowed finite float32 or float64 vector y of N local estimates.
        covariance: Fixed centered error covariance C in the same coordinates.
        penalty: Borrowed float32 or float64 CSR matrix R of shape (K, N).
            R @ state gives dimensionless residuals with zero target.
        relative_tolerance: Required relative residual in (0, 1) for the dual solve.
        max_iterations: Positive limit on conjugate gradient steps.
    Returns:
        The adjusted estimates, separate costs and convergence diagnostics. The
        correction lies in the range of C, so exact directions remain fixed.
    Raises:
        ValueError: Inputs are nonfinite, incompatible or outside their domains.
        numpy.linalg.LinAlgError: The solve fails the residual check or gives
            a nonfinite solution or invalid cost.
    """
    require_float_dtype(estimates.dtype)
    require_float_dtype(penalty.dtype)
    n = estimates.size
    if not n or estimates.ndim != 1 or not np.isfinite(estimates).all():
        raise ValueError("estimates must be a nonempty finite vector")
    if covariance.shape != (n, n) or penalty.ndim != 2 or penalty.shape[1] != n:
        raise ValueError("estimates, covariance and penalty columns must share an axis")
    if not np.isfinite(penalty.data).all():
        raise ValueError("penalty coefficients must be finite")
    if not 0 < relative_tolerance < 1 or type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("expected a relative tolerance in (0, 1) and a positive iteration limit")

    y = estimates.astype(np.float64, copy=False)
    rhs = penalty @ y
    norm = float(np.linalg.norm(rhs))
    if not isfinite(norm) or (norm == 0 and rhs.any()):
        raise ValueError("penalty residual norm is outside float64 range")
    iterations = 0

    def apply(z: Float64Vector) -> Float64Vector:
        return z + penalty @ covariance.apply(penalty.T @ z)

    def count_step(_: Float64Vector) -> None:
        nonlocal iterations
        iterations += 1

    # Solve on the penalty rows. Even when C is singular, I + R C R.T is positive definite.
    operator = LinearOperator((rhs.size, rhs.size), matvec=apply, dtype=np.float64)
    dual, info = cg(
        operator, rhs, rtol=relative_tolerance, maxiter=max_iterations, callback=count_step
    )
    gradient = penalty.T @ dual
    correction = covariance.apply(gradient)
    state = y - correction
    residual = penalty @ state
    relative = float(np.linalg.norm(residual - dual)) / norm if norm else 0.0
    # SciPy may exhaust its loop immediately after a successful final update.
    if info < 0 or not relative <= relative_tolerance:
        raise np.linalg.LinAlgError("consolidation did not meet the relative residual tolerance")
    data_cost = float(gradient @ correction) / 2
    penalty_cost = float(residual @ residual) / 2
    if not np.isfinite(state).all() or not isfinite(data_cost + penalty_cost) or data_cost < 0:
        raise np.linalg.LinAlgError("invalid consolidated state or cost")
    state.flags.writeable = False
    return ConsolidatedEstimates(state, data_cost, penalty_cost, iterations, relative)
