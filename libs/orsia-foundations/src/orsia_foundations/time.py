"""Share UTC epochs and elapsed SI seconds without a time-conversion backend."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, timedelta
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from datetime import datetime

    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class TimeInterval:
    """One closed interval in elapsed SI seconds (including leap seconds) from `epoch`.

    The UTC epoch has an explicit zero offset. Finite bounds satisfy `start_s <= stop_s`;
    equal bounds represent one instant. No conversion to or from calendar times is performed.

    Raises:
        ValueError: The epoch is not UTC or the bounds are nonfinite or reversed.
    """

    epoch: datetime
    start_s: float
    stop_s: float

    def __post_init__(self) -> None:
        validate_utc_epoch(self.epoch)
        if not (isfinite(self.start_s) and isfinite(self.stop_s) and self.start_s <= self.stop_s):
            raise ValueError("time interval bounds must be finite and ordered")

    def contains_time(self, time_s: float) -> bool:
        """Test an elapsed time at this epoch.

        Returns:
            True for times between the inclusive bounds, otherwise False.
        """
        return bool(self.start_s <= time_s <= self.stop_s)

    def contains(self, other: TimeInterval) -> bool:
        """Test another interval at the same epoch.

        Returns:
            True if both of the other interval's bounds lie in this interval, otherwise False.

        Raises:
            ValueError: The epochs differ.
        """
        self._require_common_epoch(other)
        return self.contains_time(other.start_s) and self.contains_time(other.stop_s)

    def intersection(self, other: TimeInterval) -> TimeInterval | None:
        """Intersect two intervals at the same epoch.

        Returns:
            The closed overlap, or None if the intervals do not intersect.

        Raises:
            ValueError: The epochs differ.
        """
        self._require_common_epoch(other)
        start = max(self.start_s, other.start_s)
        stop = min(self.stop_s, other.stop_s)
        return TimeInterval(self.epoch, start, stop) if start <= stop else None

    def _require_common_epoch(self, other: TimeInterval) -> None:
        if self.epoch.astimezone(UTC) != other.epoch.astimezone(UTC):
            raise ValueError("time intervals must share the same UTC epoch")


def validate_utc_epoch(epoch: datetime) -> None:
    """Require a timezone-aware datetime with zero UTC offset.

    Raises:
        ValueError: The epoch is naive or does not have zero UTC offset.
    """
    if epoch.tzinfo is None or epoch.utcoffset() != timedelta(0):
        raise ValueError("UTC epoch must be a timezone-aware UTC datetime")


def validate_times(times_s: NDArray[np.float64], validity: TimeInterval | None = None) -> None:
    """Require a finite, one-dimensional native float64 array of elapsed SI seconds.

    With `validity`, the caller supplies seconds measured at `validity.epoch`, and every
    sample must lie in its closed interval. Empty arrays, arbitrary order and repeats are allowed.

    Raises:
        ValueError: The array representation, shape, dtype, values or support are invalid.
    """
    if not isinstance(times_s, np.ndarray) or times_s.ndim != 1 or times_s.dtype != np.float64:
        raise ValueError("times must be a one-dimensional float64 array")
    if not np.isfinite(times_s).all():
        raise ValueError("times must be finite")
    if validity is not None and np.any((times_s < validity.start_s) | (times_s > validity.stop_s)):
        raise ValueError("times must lie in the closed validity interval")
