"""Translate an absolute transmission profile across one axis of the focal plane."""

from dataclasses import dataclass
from itertools import pairwise
from math import isfinite, pi, sqrt
from typing import Literal

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray

from ..camera.components import require_spectral_fraction
from ..camera.psf import GaussianPSF, normal_interval_masses


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearVariableFilter:
    """Describe a static focal-plane filter whose passband translates along one axis.

    Attributes:
        reference_transmission: Absolute piecewise-linear transmission in vacuum nm at
            reference_position_m. The shifted profile is zero outside its tabulated domain.
        axis: Gradient axis, "x" (increasing detector column) or "y" (increasing row).
        gradient_nm_per_m: Signed wavelength shift in vacuum nm per metre along axis.
            Zero uses the reference transmission uniformly across the focal plane.
        reference_position_m: Position on axis in metres relative to the optical axis.

    Raises:
        TypeError: The reference transmission is not a SpectralCurve.
        ValueError: The axis, registration, gradient or transmission is invalid.
    """

    reference_transmission: SpectralCurve[Float]
    axis: Literal["x", "y"]
    gradient_nm_per_m: float
    reference_position_m: float = 0.0

    def __post_init__(self) -> None:
        if self.axis not in ("x", "y"):
            raise ValueError("LVF axis must be 'x' or 'y'")
        gradient, reference = float(self.gradient_nm_per_m), float(self.reference_position_m)
        if not isfinite(gradient) or not isfinite(reference):
            raise ValueError("LVF gradient and reference position must be finite")
        if not isinstance(self.reference_transmission, SpectralCurve):
            raise TypeError("LVF reference transmission must be a SpectralCurve")
        require_spectral_fraction(self.reference_transmission, "LVF reference transmission")
        object.__setattr__(self, "gradient_nm_per_m", gradient)
        object.__setattr__(self, "reference_position_m", reference)

    @property
    def axis_index(self) -> int:
        """Return the index of the gradient axis in a focal-plane (x, y) pair."""
        return 0 if self.axis == "x" else 1

    def shifted_knots(self, positions_m: FloatArray[np.float64]) -> FloatArray[np.float64]:
        """Translate the reference transmission's wavelength grid.

        Args:
            positions_m: (N,) positions along the gradient axis, in focal-plane metres.
        Returns:
            Fresh (N, knots) float64 wavelengths in vacuum nm.
        Raises:
            ValueError: Shifted knots are not finite, positive and resolvably increasing.
        """
        with np.errstate(over="ignore", invalid="ignore"):
            knots = self.reference_transmission.wavelength_nm + self._shift_nm(positions_m)[:, None]
        if not ((0 < knots) & (knots < np.inf)).all() or not (knots[:, 1:] > knots[:, :-1]).all():
            raise ValueError("shifted LVF knots must be finite, positive and increasing")
        return knots

    def point_fraction(
        self, xy_m: FloatArray[Float], waves_nm: FloatArray[Float]
    ) -> FloatArray[np.float64]:
        """Evaluate local transmission for ideal point images.

        Args:
            xy_m: (N, 2) admitted ideal image positions in (x, y) focal-plane metres.
            waves_nm: (K,) vacuum wavelengths in nm, in query order.
        Returns:
            Fresh (N, K) float64 fractions, zero outside the local tabulated support.
        Raises:
            ValueError: Shifted knots are not finite, positive and resolvably increasing.
        """
        knots = self.shifted_knots(xy_m[:, self.axis_index].astype(np.float64, copy=False))
        result = np.empty((len(xy_m), len(waves_nm)), dtype=np.float64)
        for row, shifted in zip(result, knots, strict=True):
            row[:] = np.interp(
                waves_nm, shifted, self.reference_transmission.values, left=0, right=0
            )
        return result

    def gaussian_fraction(
        self,
        psf: GaussianPSF,
        bounds_m: tuple[FloatArray[Float], FloatArray[Float]],
        xy_m: FloatArray[Float],
        waves_nm: FloatArray[Float],
    ) -> FloatArray[np.float64]:
        """Integrate transmission times retained Gaussian density on an active rectangle.

        Args:
            psf: Separable Gaussian in focal-plane metres, with unnormalised truncation loss.
            bounds_m: Two (2,) corners of the active pixel rectangle in (x, y) metres.
            xy_m: (N, 2) nominal image centres in the same frame.
            waves_nm: (K,) vacuum wavelengths in nm, in query order.
        Returns:
            Fresh (N, K) float64 fractions without renormalisation.
        Raises:
            ValueError: The wavelength shift across the Gaussian cannot be represented.
        """
        axis = self.axis_index
        centres = xy_m.astype(np.float64, copy=False)
        low, high = (corner.astype(np.float64, copy=False) for corner in bounds_m)
        widths = np.asarray(psf.sigma_xy_m, dtype=np.float64)
        # At 39 sigma the omitted probability already rounds to zero in float64.
        reach = min(39.0, psf.truncation_sigma)
        with np.errstate(over="ignore"):
            lo = np.maximum((low - centres) / widths, -reach)
            hi = np.minimum((high - centres) / widths, reach)
        other = 1 - axis
        mass = normal_interval_masses(lo[:, other], hi[:, other])
        result = np.zeros((len(xy_m), len(waves_nm)), dtype=np.float64)
        active = (mass > 0) & (lo[:, axis] < hi[:, axis])
        if active.any():
            result[active] = mass[active, None] * self._weighted_axis_mass(
                lo[active, axis, None],
                hi[active, axis, None],
                centres[active, axis, None],
                waves_nm.astype(np.float64, copy=False),
                psf.sigma_xy_m[axis],
            )
        return result

    def _shift_nm(self, positions_m: FloatArray[np.float64]) -> FloatArray[np.float64]:
        return self.gradient_nm_per_m * (positions_m - self.reference_position_m)

    def _weighted_axis_mass(
        self,
        lo: FloatArray[np.float64],
        hi: FloatArray[np.float64],
        centre_m: FloatArray[np.float64],
        waves_nm: FloatArray[np.float64],
        sigma_m: float,
    ) -> FloatArray[np.float64]:
        """Integrate the filter profile on the gradient axis in standard normal coordinates.

        Returns:
            The (N, K) transmission-weighted mass on the gradient axis.
        Raises:
            ValueError: The wavelength shift across the Gaussian cannot be represented.
        """
        scale = self.gradient_nm_per_m * sigma_m
        with np.errstate(over="ignore", invalid="ignore"):
            shift = self._shift_nm(centre_m)
        if not isfinite(scale) or scale == 0 or not np.isfinite(shift).all():
            raise ValueError("LVF wavelength shift across the Gaussian PSF is not representable")
        table = self.reference_transmission
        pairs = tuple(zip(map(float, table.wavelength_nm), map(float, table.values), strict=True))
        # Higher reference wavelengths are reached at lower positions for a positive gradient.
        if scale > 0:
            pairs = pairs[::-1]
        result = np.zeros((len(lo), waves_nm.size), dtype=np.float64)
        for (w0, t0), (w1, t1) in pairwise(pairs):
            with np.errstate(over="ignore"):
                a = np.clip(((waves_nm - w0) - shift) / scale, lo, hi)
                b = np.clip(((waves_nm - w1) - shift) / scale, lo, hi)
            active = a < b
            if active.any():
                result[active] += _transmitted_normal_mass(
                    a[active], b[active], ((waves_nm - w0) - shift)[active], scale, w1 - w0, t0, t1
                )
        return np.minimum(result, normal_interval_masses(lo, hi))


def _transmitted_normal_mass(
    a: FloatArray[np.float64],
    b: FloatArray[np.float64],
    offset_nm: FloatArray[np.float64],
    scale: float,
    span_nm: float,
    t0: float,
    t1: float,
) -> FloatArray[np.float64]:
    """Integrate affine transmission using the Gaussian mass and first moment on [a, b].

    Returns:
        An array of transmission-weighted masses with the same shape as the bounds.
    """
    mass = normal_interval_masses(a, b)
    # The first moment is phi(a) - phi(b). expm1 avoids subtracting nearly equal densities.
    log_ratio = (b - a) * (b + a) / 2
    density = np.exp(-0.5 * np.minimum(np.abs(a), np.abs(b)) ** 2) / sqrt(2 * pi)
    moment = -density * np.expm1(-np.abs(log_ratio)) * np.sign(log_ratio)
    mean = (a + b) / 2
    # For very short intervals the CDF difference loses relative precision. The midpoint
    # approximation to mass and the first-order shift of the centroid retain that precision.
    width = b - a
    short = width * (1 + np.abs(mean)) < 1e-5
    mass[short] = density[short] * np.exp(-np.abs(log_ratio[short]) / 2) * width[short]
    mean[short] *= 1 - width[short] ** 2 / 12
    np.divide(moment, mass, out=mean, where=(mass > 0) & ~short)
    with np.errstate(over="ignore"):
        part = np.clip((offset_nm - scale * np.clip(mean, a, b)) / span_nm, 0, 1)
    return mass * ((1 - part) * t0 + part * t1)
