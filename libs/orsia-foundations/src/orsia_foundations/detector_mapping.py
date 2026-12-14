"""Define optical directions and detector coordinates with projection validity."""

from dataclasses import dataclass

import numpy as np

from .arrays import FloatDenseMatrix, MaskVector

__all__ = ["DetectorCoordinates", "OpticalDirections"]


@dataclass(frozen=True, slots=True, eq=False)
class OpticalDirections:
    """Optical directions and their projection validity in sample order.

    The record retains the supplied arrays without copying or changing their writeability.
    Treat both arrays as read-only to preserve their correspondence.

    Attributes:
        directions_i: Float64 array of shape (N, 3). Valid rows are optical-frame unit
            vectors in (x, y, z) order from the instrument towards the scene.
        valid: Boolean array of shape (N,). Ignore directions_i[k] when valid[k] is false.
    """

    directions_i: FloatDenseMatrix[np.float64]
    valid: MaskVector


@dataclass(frozen=True, slots=True, eq=False)
class DetectorCoordinates:
    """Continuous detector coordinates and their projection validity in sample order.

    The record retains the supplied arrays without copying or changing their writeability.
    Treat both arrays as read-only to preserve their correspondence.

    Attributes:
        pixels_rc: Float64 array of shape (N, 2). Valid rows are in (row, column) order,
            in pixel units with (0, 0) at the centre of the first pixel.
        valid: Boolean array of shape (N,). Ignore pixels_rc[k] when valid[k] is false.
    """

    pixels_rc: FloatDenseMatrix[np.float64]
    valid: MaskVector
