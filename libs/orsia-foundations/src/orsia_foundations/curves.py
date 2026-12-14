"""Sampled functions of vacuum wavelength."""

from dataclasses import dataclass

import numpy as np

from .grid import SpectralCoordinate, SpectralCoverage
from .precision import Float, FloatArray, require_float_dtype, require_same_float_dtype


@dataclass(frozen=True, slots=True, eq=False)
class SpectralCurve[P: Float]:
    """Pair one finite value with each knot of a piecewise-linear spectral curve.

    Both inputs must be 1D NumPy arrays of the same native float32 or float64 dtype,
    with at least two samples. The curve retains read-only copies in that dtype.

    Attributes:
        wavelength_nm: Finite, positive, strictly increasing vacuum wavelengths in nm.
        values: Finite values in wavelength order, in the units defined by the caller.

    Raises:
        TypeError: An input is not a NumPy array.
        ValueError: The sample count, shapes, dtype, wavelengths or values are invalid.
    """

    wavelength_nm: FloatArray[P]
    values: FloatArray[P]

    def __post_init__(self) -> None:
        waves, values = self.wavelength_nm, self.values
        if not isinstance(waves, np.ndarray) or not isinstance(values, np.ndarray):
            raise TypeError("a spectral curve requires NumPy arrays")
        require_same_float_dtype(waves, values)
        if waves.ndim != 1 or waves.size < 2 or values.shape != waves.shape:
            raise ValueError("a spectral curve requires matching 1D samples and at least two knots")
        waves = np.frombuffer(waves.tobytes(), dtype=waves.dtype)
        values = np.frombuffer(values.tobytes(), dtype=values.dtype)
        if not (np.isfinite(waves) & (waves > 0)).all() or not (waves[1:] > waves[:-1]).all():
            raise ValueError("spectral curve wavelengths must be finite, positive and increasing")
        if not np.isfinite(values).all():
            raise ValueError("spectral curve values must be finite")
        object.__setattr__(self, "wavelength_nm", waves)
        object.__setattr__(self, "values", values)

    @property
    def coverage(self) -> SpectralCoverage:
        """Return the closed interpolated interval in vacuum nm."""
        waves = self.wavelength_nm
        return SpectralCoverage(
            SpectralCoordinate.WAVELENGTH_NM, ((float(waves[0]), float(waves[-1])),)
        )

    def evaluate[Q: Float](self, wavelength_nm: FloatArray[Q]) -> FloatArray[Q]:
        """Interpolate linearly at vacuum wavelengths using the wider of both dtypes.

        Args:
            wavelength_nm: Native float32 or float64 (K,) query wavelengths in nm, in any order.

        Returns:
            A fresh (K,) array in query order and dtype, in the units of the sampled values.

        Raises:
            ValueError: A query has invalid shape or dtype or lies outside coverage,
                or an interpolated value is nonfinite in the query dtype.
        """
        require_float_dtype(wavelength_nm.dtype)
        if wavelength_nm.ndim != 1:
            raise ValueError("spectral queries must be a 1D wavelength array")
        knots, values = self.wavelength_nm, self.values
        dtype = np.result_type(knots.dtype, wavelength_nm.dtype)
        queries = wavelength_nm.astype(dtype, copy=False)
        if not ((queries >= knots[0]) & (queries <= knots[-1])).all():
            raise ValueError("wavelengths exceed spectral curve support")
        right = np.clip(np.searchsorted(knots, queries), 1, knots.size - 1)
        left = right - 1
        low, high = knots[left].astype(dtype, copy=False), knots[right].astype(dtype, copy=False)
        part = (queries - low) / (high - low)
        with np.errstate(over="ignore", under="ignore"):
            result = ((1 - part) * values[left] + part * values[right]).astype(
                wavelength_nm.dtype, copy=False
            )
        if not np.isfinite(result).all():
            raise ValueError("interpolated spectral values must be finite in the query dtype")
        return result
