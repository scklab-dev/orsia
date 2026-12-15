"""Internal read coefficient evaluation, dark charge and reset-cycle accumulation."""

from collections.abc import Callable
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector

    from .scheduling import ReadSchedule

__all__ = ()

type ScalarLaw = float | Callable[[ReadSchedule, int], float | None]


def evaluate_scalar(law: ScalarLaw, timing: ReadSchedule, position: int) -> float | None:
    """Evaluate one scheduled scalar coefficient.

    Returns:
        The finite supplied coefficient or None if unknown.
    Raises:
        ValueError: A supplied scalar is nonfinite.
    """
    value = law(timing, position) if callable(law) else law
    if value is not None and not isfinite(value):
        raise ValueError("a supplied read coefficient must be finite")
    return value


def _coefficient_vector(timing: ReadSchedule, law: ScalarLaw) -> Float64Vector:
    values = np.full(timing.read_ids.size, np.nan, dtype=np.float64)
    for i in range(values.size):
        value = evaluate_scalar(law, timing, i)
        if value is not None:
            values[i] = value
    return values


def dark_increments(timing: ReadSchedule, rate: ScalarLaw) -> Float64Vector:
    """Evaluate mean dark charge in electrons on every physical increment.

    Returns:
        Increments in input order. NaN records an unknown rate.
    Raises:
        ValueError: A rate is negative or nonfinite, or charge overflows.
    """
    start, stop = timing.accumulation_bounds_s.T
    previous = timing._previous_read
    duration = stop - np.where(previous >= 0, stop[previous], start)
    charge = np.full(stop.shape, np.nan, dtype=np.float64)
    for i, dt in enumerate(duration):
        value = evaluate_scalar(rate, timing, i)
        if value is None:
            continue
        total = value * float(dt)
        if value < 0 or not isfinite(total):
            raise ValueError("dark charge must be finite and dark rate nonnegative")
        charge[i] = total
    return charge


def cumulative_charge(timing: ReadSchedule, increments: Float64Vector) -> Float64Vector:
    """Accumulate increments in order within cycles and return the input order.

    Returns:
        Cumulative charge, with unknown increments propagating until the next reset.
    Raises:
        ValueError: Cumulative charge overflows.
    """
    out = increments.copy()
    for index in timing._read_order:
        previous = timing._previous_read[index]
        if previous >= 0:
            out[index] = float(out[index]) + float(out[previous])
    if np.isinf(out).any():
        raise ValueError("cumulative charge overflowed")
    return out
