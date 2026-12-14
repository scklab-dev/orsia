"""Identify physical detector pixels and continuous image coordinates."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .arrays import IndexRC, IndexVector

type PixelCoordinates = np.ndarray[tuple[int, int], np.dtype[np.float64]]


@dataclass(frozen=True, slots=True)
class PixelAddress:
    """One physical pixel with zero-based row and column, optionally on a named port."""

    detector: str
    row: int
    col: int
    port: str | None = None

    def __post_init__(self) -> None:
        _check_labels(
            (self.detector,) if self.port is None else (self.detector, self.port), unique=False
        )
        if any(type(index) is not int or index < 0 for index in (self.row, self.col)):
            raise ValueError("pixel indices must be nonnegative Python integers")


@dataclass(frozen=True, slots=True, eq=False)
class PixelAddresses:
    """Ordered physical pixel addresses, including repeat visits to the same pixel.

    `rc` is an `intp` array of shape `(N, 2)`. Both `intp` index vectors have `N`
    entries into their respective label tables. Use `port_index=-1` for no port.
    Construction retains read-only snapshots and immutable label tuples.
    """

    rc: IndexRC
    detectors: tuple[str, ...]
    detector_index: IndexVector
    ports: tuple[str, ...]
    port_index: IndexVector

    def __post_init__(self) -> None:
        if self.rc.dtype != np.intp or self.rc.ndim != 2 or self.rc.shape[1] != 2:
            raise ValueError("rc must have intp dtype and shape (N, 2)")
        if np.any(self.rc < 0):
            raise ValueError("pixel indices must be nonnegative")
        detectors, ports = tuple(self.detectors), tuple(self.ports)
        _check_labels(detectors)
        _check_labels(ports)
        _check_index(self.detector_index, self.rc.shape[0], 0, len(detectors))
        _check_index(self.port_index, self.rc.shape[0], -1, len(ports))
        for name in ("rc", "detector_index", "port_index"):
            value = getattr(self, name).copy(order="C")
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        object.__setattr__(self, "detectors", detectors)
        object.__setattr__(self, "ports", ports)

    def at(self, position: int) -> PixelAddress:
        """Return the address at a position on the full read axis.

        Returns:
            The detector, row, column and optional port for that position.
        Raises:
            IndexError: The position lies outside the read axis.
        """
        if not 0 <= position < self.rc.shape[0]:
            raise IndexError("pixel position lies outside the read axis")
        row, col = self.rc[position]
        port = self.port_index[position]
        return PixelAddress(
            self.detectors[self.detector_index[position]],
            int(row),
            int(col),
            None if port == -1 else self.ports[port],
        )


def _check_labels(labels: tuple[str, ...], *, unique: bool = True) -> None:
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("pixel labels must be nonempty strings")
    if unique and len(set(labels)) != len(labels):
        raise ValueError("pixel label tables must contain distinct labels")


def _check_index(index: IndexVector, size: int, minimum: int, stop: int) -> None:
    if index.dtype != np.intp or index.shape != (size,):
        raise ValueError("pixel label indices must be intp vectors aligned with rc")
    if np.any((index < minimum) | (index >= stop)):
        raise ValueError("pixel label index lies outside its label table")
