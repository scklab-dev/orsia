"""Describe optical point images before finite-pixel collection and detection."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from math import erf, erfc, isfinite, sqrt

import numpy as np
from scipy import special

from orsia_foundations.grid import SpectralCoverage
from orsia_foundations.precision import Float, FloatArray

from .components import validate_spectral_law

_ROOT_TWO = sqrt(2)


@dataclass(frozen=True, slots=True)
class IdealPointImage:
    """Declare a geometric point image with no optical blur."""


@dataclass(frozen=True, slots=True)
class GaussianPSF:
    """Use a separable Gaussian optical PSF with explicit rectangular truncation.

    Attributes:
        sigma_xy_m: Positive Gaussian standard deviations in metres along focal-plane x and y.
        truncation_sigma: Positive support half-width in standard deviations along each axis.
            Probability outside the retained rectangle is omitted without renormalisation.
    """

    sigma_xy_m: tuple[float, float]
    truncation_sigma: float

    def __post_init__(self) -> None:
        """Validate the Gaussian widths and retained support.

        Raises:
            ValueError: A width or its implied support is not finite and strictly positive.
        """
        sx, sy = map(float, self.sigma_xy_m)
        for width in (sx, sy):
            if not (0 < width < np.inf and 0 < width * self.truncation_sigma < np.inf):
                raise ValueError(
                    "Gaussian widths and truncation support must be finite and positive"
                )
        object.__setattr__(self, "sigma_xy_m", (sx, sy))

    @property
    def support_radius_xy_m(self) -> tuple[float, float]:
        """Return the x and y half-widths of retained optical support in metres."""
        sx, sy = self.sigma_xy_m
        return sx * self.truncation_sigma, sy * self.truncation_sigma


@dataclass(frozen=True, slots=True)
class OpticalPSF:
    """Describe retained optical PSF mass via an external rectangle integral.

    Attributes:
        support_radius_xy_m: Strictly positive finite half-widths in metres of a bounding
            rectangle centred at the nominal image. They must bound all retained mass over
            the modelled times and field points, for all wavelengths in spectral_coverage.
        pixel_fraction: Integral of the optical PSF over the supplied active rectangle,
            excluding mass outside the retained support. Receives UTC epoch, lower
            and upper corners each (2,) in metres, nominal image centres (N, 2) in metres,
            paired float64 elapsed SI seconds (N,), vacuum wavelengths (K,) in nm and working dtype.
            For optical_response, the spatial coordinates use the direction dtype and the
            wavelengths retain their dtype. For expected_read_photoelectrons, both use the working
            dtype. The spectral coverage bounds are rounded to the wavelength dtype.
            Return a NumPy float32 or float64 scalar or array broadcastable to (N, K), in [0, 1].
            The result is checked before conversion to the working dtype.
            The untruncated optical PSF has unit mass. Do not include filter transmission,
            QE, finite-pixel response beyond that rectangle integral, or renormalise tails.
            Coordinates are read-only; each value must be independent of sample grouping.
        spectral_coverage: Closed intervals on which the external PSF is characterised.
        chromatic_knots_nm: Optional increasing vacuum wavelengths in nm at known spectral
            features. Exposure integration uses these as breakpoints and evaluates the
            rectangle fraction directly between them. None and () add no breakpoints.
    """

    support_radius_xy_m: tuple[float, float]
    pixel_fraction: Callable[
        [
            datetime,
            FloatArray[Float],
            FloatArray[Float],
            FloatArray[Float],
            FloatArray[np.float64],
            FloatArray[Float],
            np.dtype[Float],
        ],
        Float | FloatArray[Float],
    ]
    spectral_coverage: SpectralCoverage = field(kw_only=True)
    chromatic_knots_nm: tuple[float, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Snapshot the support half-widths and validate the spectral law declaration.

        Raises:
            ValueError: A half-width or the spectral law declaration is invalid.
        """
        x, y = map(float, self.support_radius_xy_m)
        if not all(isfinite(r) and r > 0 for r in (x, y)):
            raise ValueError("optical PSF support half-widths must be finite and positive")
        object.__setattr__(self, "support_radius_xy_m", (x, y))
        knots = validate_spectral_law(self.spectral_coverage, self.chromatic_knots_nm)
        object.__setattr__(self, "chromatic_knots_nm", knots)


def gaussian_pixel_fraction[P: Float](
    psf: GaussianPSF,
    low_m: FloatArray[P],
    high_m: FloatArray[P],
    centres_m: FloatArray[P],
) -> FloatArray[P]:
    """Return (N, 1) retained Gaussian fractions for one active rectangle in metres.

    Args:
        psf: Gaussian widths and support in the same coordinate frame as the rectangle.
        low_m: (2,) lower x, y corner.
        high_m: (2,) upper x, y corner.
        centres_m: (N, 2) nominal x, y image centres, in the same dtype as the corners.

    Returns:
        The product of the two retained normal-probability integrals in the coordinate dtype.
        Each interval mass is evaluated in double precision before rounding, to limit
        cancellation when subtracting nearby cumulative probabilities.

    Raises:
        ValueError: The widths or truncation cannot be represented in the coordinate dtype.
    """
    dtype = centres_m.dtype
    with np.errstate(over="ignore", under="ignore"):
        width = np.asarray(psf.sigma_xy_m, dtype=dtype)
        truncation = dtype.type(psf.truncation_sigma)
    if not ((0 < width) & (width < np.inf)).all() or not 0 < truncation < np.inf:
        raise ValueError(
            "Gaussian widths and truncation must be representable in the coordinate dtype"
        )
    with np.errstate(over="ignore"):
        lo = np.maximum((low_m - centres_m) / width, -truncation)
        hi = np.minimum((high_m - centres_m) / width, truncation)
    # Exposure integration evaluates one ray at a time. Avoid array dispatch for that case.
    if len(centres_m) == 1:
        (lx, ly), (hx, hy) = lo[0], hi[0]
        mass = np.array([[_normal_interval(lx, hx), _normal_interval(ly, hy)]], dtype=dtype)
    else:
        mass = normal_interval_masses(lo.astype(np.float64), hi.astype(np.float64)).astype(dtype)
    return np.prod(mass, axis=1, keepdims=True)


def image_transitions(
    low: float, high: float, psf: IdealPointImage | GaussianPSF, axis: int
) -> tuple[float, ...]:
    """Find where the retained spot or Gaussian core crosses a detector edge.

    Give the active rectangle bounds in metres along the selected axis.

    Returns:
        Transition positions in metres, not necessarily in order or unique.
    """
    if isinstance(psf, IdealPointImage):
        return low, high
    radius = psf.support_radius_xy_m[axis]
    core = min(radius, 4 * psf.sigma_xy_m[axis])
    return (
        low - radius,
        high + radius,
        low + radius,
        high - radius,
        low - core,
        low,
        low + core,
        high - core,
        high,
        high + core,
    )


def _normal_interval(lo: float, hi: float) -> float:
    if lo >= hi:
        return 0.0
    if hi <= 0:
        lo, hi = -hi, -lo
    if lo < 0 or hi < 1:
        return 0.5 * (erf(float(hi) / _ROOT_TWO) - erf(float(lo) / _ROOT_TWO))
    return 0.5 * (erfc(float(lo) / _ROOT_TWO) - erfc(float(hi) / _ROOT_TWO))


def normal_interval_masses(
    lo: FloatArray[np.float64], hi: FloatArray[np.float64]
) -> FloatArray[np.float64]:
    """Evaluate clipped normal interval masses, using erfc in either tail.

    Returns:
        Probability masses with the same shape as the bounds; empty intervals give zero.
    """
    reflect = hi <= 0
    lower = np.where(reflect, -hi, lo)
    upper = np.where(reflect, -lo, hi)
    valid = lo < hi
    tail = valid & (lower >= 0) & (upper >= 1)
    central = valid & ~tail
    # SciPy's erfc can round to zero before the float64 subnormal range is exhausted.
    deep_tail = tail & (upper >= 37.5)
    tail &= ~deep_tail
    lower /= _ROOT_TWO
    upper /= _ROOT_TWO
    mass = np.zeros_like(lo)
    mass[central] = 0.5 * (special.erf(upper[central]) - special.erf(lower[central]))
    mass[tail] = 0.5 * (special.erfc(lower[tail]) - special.erfc(upper[tail]))
    # Check zeros from closely spaced endpoints with the original scalar calculation.
    scalar = valid & (mass == 0)
    mass[scalar] = [_normal_interval(a, b) for a, b in zip(lo[scalar], hi[scalar], strict=True)]
    return mass
