"""Represent physical spectral responses for band averages on a declared grid."""

from typing import Final

import numpy as np

from .grid import SpectralGrid
from .precision import Float, FloatArray, require_same_float_dtype


class BandResponse[P: Float]:
    """Bind a physical response shape to its grid for repeatable band means.

    Attributes:
        grid: Spectral grid that determines the sample order and integration weights.
        normalised_shape: Vector in grid order and dtype, in reciprocal coordinate units.
        coefficients: Dimensionless mean coefficients in grid order and dtype.

    The response shares the supplied grid and owns its normalised shape and
    coefficients. Treat both arrays as read-only to keep them consistent with
    each other and with the grid. Absolute sensitivity is separate from the band mean.
    """

    def __init__(self, grid: SpectralGrid[P], response_shape: FloatArray[P]) -> None:
        """Normalise the supplied response shape on its spectral grid.

        Args:
            grid: Spectral grid on which the response is sampled.
            response_shape: Finite, nonnegative, dimensionless vector in grid point
                order and dtype. The input array is unchanged and is not retained.

        Raises:
            ValueError: The samples or their dtype are invalid, the weighted integral
                is zero, or the normalised response is outside the dtype range.
        """
        require_same_float_dtype(grid.points, response_shape)
        samples = response_shape
        if samples.shape != grid.points.shape:
            raise ValueError("response shape must be a vector matching the grid length")
        if not np.all(np.isfinite(samples) & (samples >= 0)):
            raise ValueError("response shape must be finite and nonnegative")

        weights = grid.integration_weights
        peak = samples.max()
        if peak == 0:
            raise ValueError("response shape must have a nonzero integral")
        # Only the relative response matters; remove its scale before quadrature.
        scaled = samples / peak
        if np.any((scaled == 0) & (samples > 0)):
            raise ValueError(f"relative response is outside the {samples.dtype} range")
        with np.errstate(over="ignore"):
            integral = weights @ scaled
            if integral == 0:
                raise ValueError("response shape must have a nonzero integral")
            normalised = scaled / integral
        if not np.isfinite(integral) or not np.all(np.isfinite(normalised)):
            raise ValueError(f"normalised response is outside the {samples.dtype} range")
        self.grid: Final[SpectralGrid[P]] = grid
        self.normalised_shape: Final[FloatArray[P]] = normalised
        self.coefficients: Final[FloatArray[P]] = normalised * weights

    def mean(self, spectral_density: FloatArray[P]) -> P:
        """Average a spectral density sampled on the response's grid.

        Args:
            spectral_density: Finite vector, per unit of the grid's coordinate,
                in grid point order and dtype. Signed values are allowed.

        Returns:
            Band mean as a NumPy scalar in the grid dtype and input density unit,
            without absolute sensitivity.

        Raises:
            ValueError: The density is not a finite vector matching the grid length and dtype.
        """
        coefficients = self.coefficients
        require_same_float_dtype(coefficients, spectral_density)
        if spectral_density.shape != coefficients.shape or not np.all(
            np.isfinite(spectral_density)
        ):
            raise ValueError("spectral density must be a finite vector matching the grid length")
        return coefficients @ spectral_density
