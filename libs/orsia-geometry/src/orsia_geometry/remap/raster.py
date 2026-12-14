"""Scalar values and missing-value codes on a target grid."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.precision import Float, require_float_dtype
from orsia_geometry.remap.status import RemapStatus


class _Grid(Protocol):
    @property
    def shape(self) -> tuple[int, int]: ...


@dataclass(frozen=True, slots=True, eq=False)
class Raster[GridT: _Grid, P: Float]:
    """One scalar quantity and unit on a target grid, in (row, column) order.

    Borrowed `values` (native float32 or float64) and `status` (int8) must have
    `grid.shape`. Construction does not copy or convert the arrays.
    Values are finite at `RemapStatus.OK` and NaN otherwise. Remapping
    operations return owned, read-only arrays. Keep borrowed inputs unchanged.
    """

    grid: GridT
    quantity: str
    unit: str
    values: NDArray[P]
    status: NDArray[np.int8]

    def __post_init__(self) -> None:
        if self.values.shape != self.grid.shape or self.status.shape != self.grid.shape:
            raise ValueError("raster values and status must have the target grid shape")
        require_float_dtype(self.values.dtype)
        if self.status.dtype != np.int8:
            raise ValueError("raster status must be int8")
        if np.any((self.status < RemapStatus.OK) | (self.status > RemapStatus.INDETERMINATE)):
            raise ValueError("unknown raster status code")
        ok = self.status == RemapStatus.OK
        if not np.all(np.where(ok, np.isfinite(self.values), np.isnan(self.values))):
            raise ValueError("raster values must be finite at OK and NaN otherwise")
