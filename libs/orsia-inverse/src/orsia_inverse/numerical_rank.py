"""Internal numerical rank rule shared by information analysis and fitting."""

from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector

__all__ = ()


def retained_rank(
    singular: Float64Vector, shape: tuple[int, int], absolute: float, relative: float | None
) -> int:
    """Count singular values strictly above both thresholds.

    Returns:
        Number of retained singular values.
    """
    if relative is None:
        relative = float(np.finfo(np.float64).eps) * max(shape)
    return int(np.count_nonzero(singular > max(absolute, relative * float(singular[0]))))


def require_rank_thresholds(absolute: float, relative: float | None) -> None:
    """Reject nonfinite or negative rank thresholds.

    Raises:
        ValueError: A threshold is invalid.
    """
    if not isfinite(absolute) or absolute < 0:
        raise ValueError("absolute rank threshold must be finite and nonnegative")
    if relative is not None and (not isfinite(relative) or relative < 0):
        raise ValueError("relative rank threshold must be finite and nonnegative")
