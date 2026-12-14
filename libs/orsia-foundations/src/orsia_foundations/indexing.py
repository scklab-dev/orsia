"""Validate explicit selections of positions on a C-order axis."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .arrays import IndexVector

type Positions = Sequence[int] | IndexVector


def checked_positions(positions: Positions, size: int) -> IndexVector:
    """Return distinct positions in request order on a zero-based axis of length `size`.

    The returned array is independent of the input. Empty selections are valid.

    Returns:
        A one-dimensional native `intp` array.
    Raises:
        ValueError: The representation is invalid or positions repeat or lie outside the axis.
    """
    if isinstance(positions, np.ndarray):
        if positions.ndim != 1 or positions.dtype != np.intp:
            raise ValueError("positions must be a one-dimensional intp array")
        result = positions.copy()
        if np.any((result < 0) | (result >= size)):
            raise ValueError("positions lie outside the axis")
    elif isinstance(positions, Sequence) and not isinstance(positions, (str, bytes)):
        if any(not isinstance(p, int) or isinstance(p, bool) for p in positions):
            raise ValueError("a position sequence must contain Python integers")
        if any(p < 0 or p >= size for p in positions):
            raise ValueError("positions lie outside the axis")
        result = np.array(positions, dtype=np.intp)
    else:
        raise ValueError("positions must be an integer sequence or intp vector")
    if np.unique(result).size != result.size:
        raise ValueError("positions must be distinct")
    return result
