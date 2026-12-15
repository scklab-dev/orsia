"""Internal propagation of exposure intervals through coaddition and spatial remapping."""

from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.timebase import TemporalSupports
from orsia_instrument.placement import ReadPlacement

if TYPE_CHECKING:
    from datetime import datetime

    from scipy.sparse import csr_array

    from orsia_foundations.arrays import FloatDenseMatrix

__all__ = ()


type _Support = TemporalSupports | ReadPlacement | None
type _Interval = tuple[datetime, FloatDenseMatrix[np.float64]] | None


def mapped_support(
    weights: csr_array, sources: tuple[tuple[_Support, int], ...]
) -> TemporalSupports | None:
    """Union the intervals of effective contributors in a common UTC epoch.

    Returns:
        Support by output row, or None when no source supplies time information.
    Raises:
        ValueError: A row mixes known intervals at different epochs.
    """
    if all(support is None for support, _ in sources):
        return None
    inputs = [_interval(support, k) for support, size in sources for k in range(size)]
    n = weights.indptr.size - 1
    offsets = np.zeros(n + 1, dtype=np.intp)
    indices = np.full(n, -1, dtype=np.intp)
    epoch_table: dict[datetime, int] = {}
    intervals: list[tuple[float, float]] = []
    for i in range(n):
        columns = weights.indices[weights.indptr[i] : weights.indptr[i + 1]]
        terms = [inputs[k] for k in columns]
        if terms and all(term is not None for term in terms):
            known = [term for term in terms if term is not None]
            epoch, _ = known[0]
            if any(other != epoch for other, _ in known):
                raise ValueError("contributing time supports must share a UTC epoch")
            indices[i] = epoch_table.setdefault(epoch, len(epoch_table))
            intervals.extend(_union([bounds for _, bounds in known]))
        offsets[i + 1] = len(intervals)
    table = np.array(intervals, dtype=np.float64).reshape(-1, 2)
    return TemporalSupports(table, offsets, tuple(epoch_table), indices)


def _interval(support: _Support, k: int) -> _Interval:
    if support is None:
        return None
    if isinstance(support, ReadPlacement):
        row = support.read_indices[k]
        if row < 0:
            return None
        bounds = support.timing.windows.bounds_s[row]
        return support.timing.epoch, bounds[bounds[:, 1] > bounds[:, 0]]
    index = support.epoch_index[k]
    return (
        None
        if index < 0
        else (
            support.epochs_utc[index],
            support.bounds_s[support.offsets[k] : support.offsets[k + 1]],
        )
    )


def _union(parts: list[FloatDenseMatrix[np.float64]]) -> list[tuple[float, float]]:
    bounds = sorted((float(a), float(b)) for part in parts for a, b in part)
    out: list[tuple[float, float]] = []
    for lo, hi in bounds:
        if out and lo <= out[-1][1]:
            out[-1] = out[-1][0], max(hi, out[-1][1])
        else:
            out.append((lo, hi))
    return out
