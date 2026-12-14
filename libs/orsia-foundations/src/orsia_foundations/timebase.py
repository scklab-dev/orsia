"""Represent effective shutter windows and known or unknown light supports."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .time import validate_utc_epoch

if TYPE_CHECKING:
    from datetime import datetime

    from .arrays import FloatCube, FloatDenseMatrix, IndexVector


@dataclass(frozen=True, slots=True, eq=False)
class OpticalWindows:
    """Effective half-open windows `(read, slot, bound)` in elapsed SI seconds.

    Equal endpoints give an empty slot. An optional `(read, slot)` transmission
    array must be zero on empty slots and in `(0, 1]` on open slots. Without the
    array each open slot has unit transmission. Arrays are read-only snapshots.
    """

    bounds_s: FloatCube[np.float64]
    transmittance: FloatDenseMatrix[np.float64] | None = None

    def __post_init__(self) -> None:
        bounds = self.bounds_s
        if bounds.dtype != np.float64 or bounds.ndim != 3 or bounds.shape[2] != 2:
            raise ValueError("window bounds must have float64 dtype and shape (N, W, 2)")
        start, stop = bounds[..., 0], bounds[..., 1]
        if not np.isfinite(bounds).all() or np.any(stop < start):
            raise ValueError("optical window bounds must be finite and ordered")
        if np.any(start[:, 1:] < stop[:, :-1]):
            raise ValueError("optical windows must be ordered and disjoint within each read")
        transmission = self.transmittance
        if transmission is not None:
            if transmission.dtype != np.float64 or transmission.shape != bounds.shape[:2]:
                raise ValueError("window transmission must have float64 dtype and shape (N, W)")
            valid = np.where(
                start == stop, transmission == 0, (transmission > 0) & (transmission <= 1)
            )
            if not valid.all():
                raise ValueError(
                    "transmission must be zero on empty windows and in (0, 1] otherwise"
                )
            object.__setattr__(self, "transmittance", _snapshot(transmission))
        object.__setattr__(self, "bounds_s", _snapshot(bounds))


@dataclass(frozen=True, slots=True, eq=False)
class TemporalSupports:
    """Ordered disjoint light intervals for a number of output positions.

    For position `j`, slice the `(M, 2)` bounds with `offsets[j:j+2]`.
    The `epoch_index` entry is `-1` for unknown support, which must have an empty
    slice. An empty slice with a UTC epoch means known absence of opening.
    Arrays are read-only snapshots, with no change of dtype.
    """

    bounds_s: FloatDenseMatrix[np.float64]
    offsets: IndexVector
    epochs_utc: tuple[datetime, ...]
    epoch_index: IndexVector

    def __post_init__(self) -> None:
        bounds, offsets, index = self.bounds_s, self.offsets, self.epoch_index
        if bounds.dtype != np.float64 or bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError("support bounds must have float64 dtype and shape (M, 2)")
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("support intervals must be finite and have positive duration")
        if index.dtype != np.intp or index.ndim != 1:
            raise ValueError("epoch_index must be an intp vector")
        if offsets.dtype != np.intp or offsets.shape != (index.size + 1,):
            raise ValueError("offsets must be an intp vector of length N + 1")
        if offsets[0] != 0 or offsets[-1] != len(bounds) or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("offsets must be nondecreasing from zero to the number of intervals")
        epochs = tuple(self.epochs_utc)
        for epoch in epochs:
            validate_utc_epoch(epoch)
        if np.any((index < -1) | (index >= len(epochs))):
            raise ValueError("epoch index lies outside the epoch table")
        if np.any((index == -1) & (offsets[1:] != offsets[:-1])):
            raise ValueError("unknown support may not contain intervals")
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            if hi - lo > 1 and np.any(bounds[lo + 1 : hi, 0] < bounds[lo : hi - 1, 1]):
                raise ValueError("support intervals must be ordered and disjoint within a position")
        object.__setattr__(self, "epochs_utc", epochs)
        object.__setattr__(self, "bounds_s", _snapshot(bounds))
        object.__setattr__(self, "offsets", _snapshot(offsets))
        object.__setattr__(self, "epoch_index", _snapshot(index))


def _snapshot[A: np.ndarray](array: A) -> A:
    retained = array.copy(order="C")
    retained.flags.writeable = False
    return retained
