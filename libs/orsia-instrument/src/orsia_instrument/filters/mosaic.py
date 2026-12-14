"""Assign optical filters to regular blocks of native detector pixels."""

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

from .optical_filter import OpticalFilter

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass(frozen=True, slots=True, init=False)
class FilterMosaic:
    """Tile a detector with one OpticalFilter per rectangular block of native pixels.

    The grid starts at native pixel (0, 0) and covers the detector with whole blocks.

    Attributes:
        pixels_per_block_rc: Positive numbers of native pixel rows and columns in each block.
    """

    _filters_rc: tuple[tuple[OpticalFilter, ...], ...]
    pixels_per_block_rc: tuple[int, int]

    def __init__(
        self, filters_rc: Sequence[Sequence[OpticalFilter]], *, pixels_per_block_rc: tuple[int, int]
    ) -> None:
        """Copy the grid containers and retain the supplied filter objects by reference.

        Args:
            filters_rc: A nonempty rectangular grid with one OpticalFilter per block, in
                block row and column order.
            pixels_per_block_rc: Common block size in native pixel rows and columns.

        Raises:
            ValueError: The grid is empty or ragged, or the block shape is not a positive pair.
            TypeError: An entry is not an OpticalFilter or a block dimension is not integral.
        """
        rows = tuple(tuple(row) for row in filters_rc)
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("filters_rc must be a nonempty rectangular grid")
        if any(not isinstance(filter_, OpticalFilter) for row in rows for filter_ in row):
            raise TypeError("filters_rc requires one OpticalFilter per block")
        shape = tuple(map(index, pixels_per_block_rc))
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("pixels_per_block_rc must be a positive (rows, columns) pair")
        object.__setattr__(self, "_filters_rc", rows)
        object.__setattr__(self, "pixels_per_block_rc", (shape[0], shape[1]))

    @property
    def detector_shape_rc(self) -> tuple[int, int]:
        """Return the native pixel shape covered by the full grid of blocks."""
        rows, cols = self.pixels_per_block_rc
        return len(self._filters_rc) * rows, len(self._filters_rc[0]) * cols

    def filter_at(self, pixel_rc: tuple[int, int]) -> OpticalFilter:
        """Select the filter covering a native pixel.

        Args:
            pixel_rc: Zero-based physical pixel row and column, not block indices.

        Returns:
            The retained OpticalFilter for the block containing the pixel.

        Raises:
            TypeError: A pixel index is not integral.
            ValueError: The pixel is outside the mosaic.
        """
        row, col = map(index, pixel_rc)
        rows, cols = self.pixels_per_block_rc
        block_row, block_col = row // rows, col // cols
        grid = self._filters_rc
        if not (0 <= block_row < len(grid) and 0 <= block_col < len(grid[0])):
            raise ValueError("physical pixel is outside the filter mosaic")
        return grid[block_row][block_col]

    def _map_filters(self, transform: Callable[[OpticalFilter], OpticalFilter]) -> FilterMosaic:
        """Apply transform once per filter object in block row and column order.

        Returns:
            The mosaic with the same block layout and transformed filters, or self if unchanged.
        """
        mapped: dict[int, OpticalFilter] = {}
        changed = False
        for row in self._filters_rc:
            for filter_ in row:
                key = id(filter_)
                if key not in mapped:
                    replacement = transform(filter_)
                    mapped[key] = replacement
                    changed |= replacement is not filter_
        if not changed:
            return self
        rows = tuple(tuple(mapped[id(filter_)] for filter_ in row) for row in self._filters_rc)
        return FilterMosaic(rows, pixels_per_block_rc=self.pixels_per_block_rc)
