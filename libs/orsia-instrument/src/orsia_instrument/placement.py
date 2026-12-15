"""Declare which image cells share a native frame or refer to scheduled reads."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from orsia_foundations.arrays import IndexVector
    from orsia_geometry.footprints import PixelFootprints
    from orsia_geometry.grids import CenterGrid, RasterGrid
    from orsia_instrument.scheduling import ReadSchedule


@dataclass(frozen=True, slots=True, eq=False)
class ReadPlacement:
    """One read index per flattened C-order cell, or -1 for no planned read.

    Indices refer to the full `timing` axis, are distinct where nonnegative, and
    are retained as a read-only snapshot.
    """

    timing: ReadSchedule
    read_indices: IndexVector

    def __post_init__(self) -> None:
        indices = self.read_indices
        if indices.ndim != 1 or indices.dtype != np.intp:
            raise ValueError("read placement indices must be an intp vector")
        if np.any((indices < -1) | (indices >= self.timing.read_ids.size)):
            raise ValueError("read placement positions lie outside the schedule")
        actual = indices[indices >= 0]
        if np.unique(actual).size != actual.size:
            raise ValueError("a read may occupy only one cell per placement")
        retained = indices.copy(order="C")
        retained.setflags(write=False)
        object.__setattr__(self, "read_indices", retained)


@dataclass(frozen=True, slots=True, eq=False)
class ImagePlacement:
    """Shared frame with optional geographic grid and footprints in image order."""

    shape_rc: tuple[int, int]
    grid: CenterGrid | RasterGrid | None = None
    footprints: PixelFootprints | None = None

    def __post_init__(self) -> None:
        shape = self.shape_rc
        if (
            not isinstance(shape, tuple)
            or len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)
        ):
            raise ValueError("placement shape must have two positive integer dimensions")
        if self.grid is not None and self.grid.shape != shape:
            raise ValueError("grid shape must match the placement")
        if self.footprints is not None and self.footprints.shape_rc != shape:
            raise ValueError("footprint shape must match the placement")
