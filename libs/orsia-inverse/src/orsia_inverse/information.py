"""Measure local data precision and identifiable directions before acquisition."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.precision import require_float_dtype

from .numerical_rank import require_rank_thresholds, retained_rank

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix
    from orsia_foundations.covariance import Covariance, WhiteningFailure

    from .model import StateParameter

type InformationRejection = Literal["empty_rows", "numerical_failure"] | WhiteningFailure


@dataclass(frozen=True, slots=True, eq=False)
class LocalInformation:
    """Local information of the data alone in scaled state coordinates.

    Precision, descending singular values and retained directions in columns are read-only.
    `rank` counts the directions above the threshold. `row_count` counts the input rows.
    """

    data_precision: FloatDenseMatrix[np.float64]
    singular_values: Float64Vector
    rank: int
    retained_directions: FloatDenseMatrix[np.float64]
    parameters: tuple[StateParameter, ...]
    row_count: int


def local_information(
    jacobian: FloatDenseMatrix,
    covariance: Covariance,
    parameters: tuple[StateParameter, ...],
    *,
    min_correlation_eigenvalue_ratio: float,
    rank_absolute: float = 0.0,
    rank_relative: float | None = None,
) -> LocalInformation | InformationRejection:
    """Analyze `M = B J D`, where B whitens covariance and D scales state perturbations.

    `jacobian` has measurement rows and physical state columns in `parameters` order.
    Parameter bounds do not enter the calculation. By default the relative rank
    threshold is float64 epsilon times the greater of the row and column counts.

    Returns:
        Precision `M.T @ M`, the untruncated singular values, and the subspace above
        both rank thresholds, or a reason numerical information cannot be established.
    Raises:
        ValueError: Parameters are empty, shape or dtype is incompatible, a sensitivity
            is nonfinite, or a threshold is invalid.
    """
    parameters = tuple(parameters)
    require_float_dtype(jacobian.dtype)
    if jacobian.ndim != 2 or not parameters or jacobian.shape[1] != len(parameters):
        raise ValueError("jacobian must have one column per parameter on a nonempty state axis")
    if not np.isfinite(jacobian).all():
        raise ValueError("jacobian must be finite")
    rows = jacobian.shape[0]
    if covariance.shape != (rows, rows):
        raise ValueError("covariance must have both axes in jacobian row order")
    require_rank_thresholds(rank_absolute, rank_relative)
    if not 0 <= min_correlation_eigenvalue_ratio < 1:
        raise ValueError("min_correlation_eigenvalue_ratio must be in [0, 1)")
    if rows == 0:
        return "empty_rows"
    whitening = covariance.whitening(
        min_correlation_eigenvalue_ratio=min_correlation_eigenvalue_ratio
    )
    if isinstance(whitening, str):
        return whitening
    scales = np.array([parameter.scale for parameter in parameters], dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise"):
            factor = whitening.apply_columns(jacobian) * scales
            precision = factor.T @ factor
        if not np.isfinite(precision).all():
            return "numerical_failure"
        singular, retained = _retained_subspace(factor, rank_absolute, rank_relative)
    except FloatingPointError, np.linalg.LinAlgError:
        return "numerical_failure"
    for array in (precision, singular, retained):
        array.flags.writeable = False
    return LocalInformation(precision, singular, retained.shape[1], retained, parameters, rows)


def _retained_subspace(
    factor: FloatDenseMatrix[np.float64], absolute: float, relative: float | None
) -> tuple[Float64Vector, FloatDenseMatrix[np.float64]]:
    _, singular, right = np.linalg.svd(factor, full_matrices=False)
    if not np.isfinite(singular).all():
        raise FloatingPointError("SVD produced nonfinite singular values")
    retained = right[: retained_rank(singular, factor.shape, absolute, relative)].T.copy()
    return singular, retained
