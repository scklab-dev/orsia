"""Evaluate AER MT_CKD water continuum coefficients."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orsia_foundations import SpectralCoordinate, SpectralGrid
from orsia_foundations.constants import BOLTZMANN_J_K
from orsia_foundations.precision import require_same_float_dtype
from orsia_spectroscopy.references import WaterContinuumReference

if TYPE_CHECKING:
    from scipy.sparse import csr_array

_MT_CKD_RADIATION_CM_K = 1.4387752


def evaluate_mt_ckd_water_continuum(
    reference: WaterContinuumReference,
    grid: SpectralGrid[np.float64],
    *,
    temperature_k: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate the MT_CKD 4.3 self and standard foreign water continua.

    Apply the self temperature exponent and the AER radiation factor at the
    reference knots before four-knot XINT interpolation. Remove the reference
    partner-density normalization. No local pressure, humidity or path length
    enters this operation.

    Args:
        reference: AER water coefficient table and declared temperature support.
        grid: Positive float64 vacuum wavenumbers in cm^-1. Points must lie between
            the second and penultimate native knots, inclusively, so that a
            complete interpolation stencil is available without extrapolation.
        temperature_k: Nonempty (layer,) temperature vector in kelvins, within
            the reference's inclusive temperature support.

    Returns:
        Self and foreign coefficients, in that order. Each is a new float64
        array in (layer, spectral point) order, in m^5 per molecule squared.
        The corresponding extinction factors are n_H2O squared and n_H2O
        times n_dry, where both molecular densities are in molecules per m^3.

    Raises:
        ValueError: The dtype is not float64, the coordinate, wavenumber or temperature is outside
            the supported domain, or interpolation yields negative or nonfinite values.
    """
    if grid.points.dtype != np.dtype(np.float64):
        raise ValueError("MT_CKD SI coefficients require a float64 grid and temperatures")
    require_same_float_dtype(grid.points, temperature_k)
    lo, hi = reference.temperature_range_k
    if temperature_k.ndim != 1 or not temperature_k.size:
        raise ValueError("continuum temperatures must be a nonempty layer vector")
    if not np.all((lo <= temperature_k) & (temperature_k <= hi)):
        raise ValueError("continuum temperatures must lie within declared support")
    stencil = _xint_operator(reference.wavenumbers_cm1, grid)
    tref = reference.reference_temperature_k
    inverse_density = BOLTZMANN_J_K * tref / reference.reference_pressure_pa
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        radiation = _radiation_factor(reference.wavenumbers_cm1, temperature_k)
        self_knots = reference.self_absco_ref * (tref / temperature_k[:, None]) ** (
            reference.self_temperature_exponent
        )
        scale = 1e-4 * inverse_density
        self_coeff = _interpolate(self_knots * radiation * scale, stencil)
        foreign_coeff = _interpolate(reference.foreign_absco_ref * radiation * scale, stencil)
    return self_coeff, foreign_coeff


def continuum_window(
    reference: WaterContinuumReference, interval_cm1: tuple[float, float]
) -> slice:
    """Locate all knots needed to evaluate a closed vacuum wavenumber interval.

    Args:
        reference: Native uniformly sampled ABSCO coefficients.
        interval_cm1: Inclusive positive lower and upper bounds in cm-1.

    Returns:
        A half-open native slice including four-knot interpolation padding.

    Raises:
        ValueError: Invalid interval or incomplete interpolation support.
    """
    lo, hi = interval_cm1
    knots = reference.wavenumbers_cm1
    if not (0 < lo <= hi and knots[1] <= lo and hi <= knots[-2]):
        raise ValueError("expected a positive interval with four-knot support")
    first, last = _left_nodes(knots, np.asarray(interval_cm1, dtype=np.float64))
    return slice(int(first) - 1, int(last) + 3)


def _left_nodes(knots: NDArray[np.float64], points: NDArray[np.float64]) -> NDArray[np.intp]:
    return np.minimum(np.searchsorted(knots, points, side="right") - 1, knots.size - 3)


def _xint_operator(knots: NDArray[np.float64], grid: SpectralGrid[np.float64]) -> csr_array:
    """Build the AER XINT interpolation operator on the reference knots.

    Returns:
        A sparse (spectral point, native knot) array with four signed weights per row.

    Raises:
        ValueError: The coordinate is not wavenumber or any stencil needs extrapolation.
    """
    points = grid.points
    if grid.coordinate is not SpectralCoordinate.WAVENUMBER_CM1:
        raise ValueError("continuum evaluation requires a vacuum wavenumber grid")
    if points[0] < knots[1] or points[-1] > knots[-2]:
        raise ValueError("continuum evaluation requires an in-range four-knot stencil")
    # Keep SciPy unloaded until a spectroscopy operation needs it.
    from scipy.sparse import csr_array

    left = _left_nodes(knots, points)
    p = (points - knots[left]) / (knots[left + 1] - knots[left])
    blend = p**2 * (3 - 2 * p)
    left_slope = 0.5 * p * (1 - p) ** 2
    right_slope = 0.5 * p**2 * (1 - p)
    weights = np.column_stack(
        (-left_slope, 1 - blend + right_slope, blend + left_slope, -right_slope)
    )
    indices = left[:, None] + np.arange(-1, 3, dtype=np.intp)
    offsets = np.arange(0, 4 * (points.size + 1), 4, dtype=np.intp)
    return csr_array((weights.ravel(), indices.ravel(), offsets), shape=(points.size, knots.size))


def _radiation_factor(
    knots: NDArray[np.float64], temperature_k: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply the three MT_CKD 4.3 radiation branches, including negative padding.

    Returns:
        Radiation factor in cm^-1 with axes (layer, native knot).
    """
    x = _MT_CKD_RADIATION_CM_K * knots / temperature_k[:, None]
    return knots * np.where(x <= 0.01, x / 2, np.where(x <= 10, np.tanh(x / 2), 1))


def _interpolate(values: NDArray[np.float64], stencil: csr_array) -> NDArray[np.float64]:
    """Evaluate the weighted stencil and require physical coefficients.

    Returns:
        Interpolated (layer, point) coefficients in the input units.

    Raises:
        ValueError: Interpolation produces negative or nonfinite coefficients.
    """
    result = (stencil @ np.ascontiguousarray(values.T)).T
    if not np.all(np.isfinite(result) & (result >= 0)):
        raise ValueError("continuum interpolation produced negative or nonfinite coefficients")
    return result
