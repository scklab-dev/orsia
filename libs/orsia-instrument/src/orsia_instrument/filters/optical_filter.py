"""Describe a fixed filter through tabulated, constant or callable transmission."""

from dataclasses import dataclass
from math import isfinite, log
from typing import TYPE_CHECKING, Protocol

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray

from ..camera.components import require_spectral_fraction

if TYPE_CHECKING:
    from orsia_foundations.precision import FloatDType


class TransmissionLaw(Protocol):
    """Provide pointwise transmission for a mounted filter whose state is fixed during a pose."""

    def __call__(
        self,
        *,
        pixel_rc: tuple[int, int],
        focal_xy_m: FloatArray[Float],
        wavelength_nm: FloatArray[Float],
    ) -> Float | FloatArray[Float]:
        """Evaluate the transmission applied to the light reaching the selected pixel.

        Args:
            pixel_rc: Zero-based physical (row, column).
            focal_xy_m: Read-only (N, 2) nominal image positions (x, y) in metres relative
                to the optical axis. These are neither filter incidence angles nor ray
                positions within the PSF.
            wavelength_nm: Read-only (K,) vacuum wavelengths in nm, in any order. Both
                coordinate arrays retain the precision of their respective input coordinates
                in optical_response and use working_dtype in expected_read_photoelectrons.

        Returns:
            A NumPy float32 or float64 scalar or array of absolute fractions in [0, 1],
            broadcastable to (N, K). The result is checked before conversion to the working
            dtype. Each value is independent of sample ordering and grouping.

        Raises:
            ValueError: The law cannot evaluate a requested coordinate from its characterisation.
        """
        ...


def gaussian_transmission(
    *, centre_nm: float, fwhm_nm: float, peak: float = 1.0
) -> TransmissionLaw:
    """Build a Gaussian transmission law uniform across the focal plane.

    Args:
        centre_nm: Finite, positive centre wavelength in vacuum nm.
        fwhm_nm: Finite, positive full width at half maximum in nm.
        peak: Absolute transmission at the centre, in [0, 1].
    Returns:
        A law that returns (K,) float64 fractions in wavelength query order, with no cutoff.
        Exposure integration resolves the core and shoulders using the known width.
    Raises:
        ValueError: The centre, width or peak is outside its stated range.
    """
    _validate_profile(centre_nm, fwhm_nm, peak)

    return _GaussianTransmission(centre_nm, fwhm_nm, peak)


def lorentzian_transmission(
    *, centre_nm: float, fwhm_nm: float, peak: float = 1.0
) -> TransmissionLaw:
    """Build a Lorentzian transmission law uniform across the focal plane.

    Args:
        centre_nm: Finite, positive centre wavelength in vacuum nm.
        fwhm_nm: Finite, positive full width at half maximum in nm.
        peak: Absolute transmission at the centre, in [0, 1].
    Returns:
        A law that returns (K,) float64 fractions in wavelength query order, with no cutoff.
        Exposure integration partitions around the peak and along its wings using the known width.
    Raises:
        ValueError: The centre, width or peak is outside its stated range.
            Exposure preparation also rejects a nonzero profile whose half-maximum
            wavelengths cannot be distinguished in working_dtype.
    """
    _validate_profile(centre_nm, fwhm_nm, peak)

    return _LorentzianTransmission(centre_nm, fwhm_nm, peak)


@dataclass(frozen=True, slots=True)
class _LorentzianTransmission:
    centre_nm: float
    fwhm_nm: float
    peak: float

    def __call__(
        self,
        *,
        pixel_rc: tuple[int, int],
        focal_xy_m: FloatArray[Float],
        wavelength_nm: FloatArray[Float],
    ) -> FloatArray[np.float64]:
        with np.errstate(over="ignore", under="ignore"):
            offset = (wavelength_nm.astype(np.float64, copy=False) - self.centre_nm) / self.fwhm_nm
            # Divide twice to retain representable tails even when the denominator would overflow.
            scale = np.hypot(1.0, 2.0 * offset)
            return (self.peak / scale) / scale

    def wavelength_knots[P: Float](self, dtype: np.dtype[P]) -> FloatArray[P]:
        if not self.peak:
            return np.empty(0, dtype=dtype)
        centre = float(self.centre_nm)
        radius = float(self.fwhm_nm) / 2
        limit = float(np.finfo(dtype).max)
        with np.errstate(over="ignore", under="ignore"):
            if centre <= limit and dtype.type(centre - radius) == dtype.type(centre + radius):
                raise ValueError("Lorentzian filter width is not resolved in working_dtype")
        knots = [centre]
        # Unlike the Gaussian, this profile has algebraic tails. Keep splitting the
        # wings geometrically; the integrator uses only breaks inside the finite bands.
        while radius > 0:
            low, high = centre - radius, centre + radius
            knots.extend((low, high))
            if low <= 0 and high >= limit:
                break
            radius *= 2
        working = np.unique(np.array([k for k in knots if 0 < k <= limit], dtype=dtype))
        return working[working > 0]


@dataclass(frozen=True, slots=True)
class _GaussianTransmission:
    centre_nm: float
    fwhm_nm: float
    peak: float

    def __call__(
        self,
        *,
        pixel_rc: tuple[int, int],
        focal_xy_m: FloatArray[Float],
        wavelength_nm: FloatArray[Float],
    ) -> FloatArray[np.float64]:
        with np.errstate(over="ignore", under="ignore"):
            offset = (wavelength_nm.astype(np.float64, copy=False) - self.centre_nm) / self.fwhm_nm
            return self.peak * np.exp(-4.0 * log(2.0) * offset**2)

    def wavelength_knots(self, dtype: np.dtype[Float]) -> FloatArray[np.float64]:
        if not self.peak:
            return np.empty(0, dtype=np.float64)
        offsets = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
        low = self.centre_nm - self.fwhm_nm / 2
        high = self.centre_nm + self.fwhm_nm / 2
        with np.errstate(over="ignore", under="ignore"):
            if self.centre_nm <= np.finfo(dtype).max and dtype.type(low) == dtype.type(high):
                raise ValueError("Gaussian filter width is not resolved in working_dtype")
        knots = (
            self.centre_nm + sign * width * self.fwhm_nm for width in offsets for sign in (-1, 1)
        )
        limit = float(np.finfo(dtype).max)
        return np.array(sorted({k for k in knots if 0 < k <= limit}), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class OpticalFilter:
    """Describe absolute transmission for a fixed optical filter.

    Attributes:
        transmission: SpectralCurve, scalar or TransmissionLaw. A curve depends only on
            wavelength wherever this filter is used, and a scalar is constant. The model uses
            zero outside a curve's spectral support. A law supplies its own response at all
            requested coordinates, including any wavelengths at which it models zero transmission.
        band_id: Stable channel name required for frame imaging. Reuse the same
            filter object for all mosaic blocks of a channel.
    """

    transmission: SpectralCurve[Float] | float | TransmissionLaw
    band_id: str | None = None

    def __post_init__(self) -> None:
        """Validate the absolute transmission representation.

        Raises:
            ValueError: A scalar fraction or a tabulated fraction is outside [0, 1].
        """
        if isinstance(self.transmission, SpectralCurve) or not callable(self.transmission):
            require_spectral_fraction(self.transmission, "filter transmission")


def optical_filter_knots(
    filter_: OpticalFilter, dtype: FloatDType[Float]
) -> tuple[FloatArray[Float], ...]:
    """Collect the known tabulated or analytic breaks of a fixed filter.

    Returns:
        Increasing vacuum wavelength knots, or no groups for an unpartitioned law.

    Raises:
        ValueError: The working precision cannot resolve the calibrated response.
    """
    value = filter_.transmission
    if isinstance(value, SpectralCurve):
        return (value.wavelength_nm,)
    if isinstance(value, (_GaussianTransmission, _LorentzianTransmission)):
        return (value.wavelength_knots(np.dtype(dtype)),)
    return ()


def _validate_profile(centre_nm: float, fwhm_nm: float, peak: float) -> None:
    if not isfinite(centre_nm) or centre_nm <= 0:
        raise ValueError("centre_nm must be finite and positive")
    if not isfinite(fwhm_nm) or fwhm_nm <= 0:
        raise ValueError("fwhm_nm must be finite and positive")
    require_spectral_fraction(peak, "peak transmission")
