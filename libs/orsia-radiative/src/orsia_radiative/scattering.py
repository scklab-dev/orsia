"""Evaluate prescribed molecular and aerosol optical properties on spectral grids."""

from math import isfinite, log
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.constants import NM_PER_CM
from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype

if TYPE_CHECKING:
    from orsia_foundations.grid import SpectralGrid

__all__ = (
    "rayleigh_optical_depth",
    "angstrom_optical_depth",
    "rayleigh_phase",
    "henyey_greenstein_phase",
)


def rayleigh_optical_depth[P: Float](
    grid: SpectralGrid[P],
    dry_air_molecules_m2: FloatArray[P],
    *,
    reference_cross_section_m2: float,
    reference_wavelength_nm: float,
) -> FloatArray[P]:
    """Evaluate approximate conservative Rayleigh optical depths by layer.

    Args:
        grid: Wavelength or wavenumber points at which to evaluate the law.
        dry_air_molecules_m2: Nonnegative vertical molecular amounts (layer,) in molecules/m².
        reference_cross_section_m2: Nonnegative reference cross section in m² per molecule.
        reference_wavelength_nm: Positive vacuum wavelength of the reference cross section, nm.

    Returns:
        New dimensionless (layer, point) depths in the grid dtype. The prescribed
        inverse-fourth-power law omits refractive-index and depolarization corrections.
        The law and molecular product use float64 intermediates so that a cross
        section below the float32 range can still contribute a representable depth.

    Raises:
        ValueError: An input or output has invalid values, shape or precision.
    """
    amounts = dry_air_molecules_m2
    require_same_float_dtype(grid.points, amounts)
    if amounts.ndim != 1 or not np.all(np.isfinite(amounts) & (amounts >= 0)):
        raise ValueError("dry-air amounts must be a finite nonnegative layer vector")
    sigma = _reference_power_law(grid, reference_cross_section_m2, reference_wavelength_nm, 4.0)
    return _cast_depth(grid, amounts[:, None].astype(np.float64, copy=False) * sigma)


def angstrom_optical_depth[P: Float](
    grid: SpectralGrid[P],
    *,
    reference_optical_depth: float,
    reference_wavelength_nm: float,
    angstrom_exponent: float,
) -> FloatArray[P]:
    """Evaluate a prescribed Ångström aerosol column extinction spectrum.

    Args:
        grid: Wavelength or wavenumber points at which to evaluate the law.
        reference_optical_depth: Nonnegative dimensionless extinction at the reference wavelength.
        reference_wavelength_nm: Positive vacuum reference wavelength in nm.
        angstrom_exponent: Finite exponent of the ratio of reference to sample wavelength.

    Returns:
        New dimensionless (point,) extinction depths in grid order and dtype.
        The log-domain power law uses float64 intermediates. Supply vertical
        allocation, albedo and phase separately.

    Raises:
        ValueError: A reference value is invalid or the optical depth is nonfinite.
    """
    return _cast_depth(
        grid,
        _reference_power_law(
            grid,
            reference_optical_depth,
            reference_wavelength_nm,
            angstrom_exponent,
        ),
    )


def rayleigh_phase[P: Float](scattering_cosine: FloatArray[P]) -> FloatArray[P]:
    """Evaluate the normalized scalar Rayleigh phase function.

    Args:
        scattering_cosine: Cosines between incoming and outgoing propagation, in [-1, 1].

    Returns:
        New samples of the same shape and dtype, with a phase mean of one over 4π.

    Raises:
        ValueError: A cosine or the array dtype is invalid.
    """
    _check_cosine(scattering_cosine)
    return 0.75 * (1 + scattering_cosine**2)


def henyey_greenstein_phase[P: Float](
    scattering_cosine: FloatArray[P], *, asymmetry: float
) -> FloatArray[P]:
    """Evaluate the normalized scalar Henyey-Greenstein phase function.

    Args:
        scattering_cosine: Cosines between incoming and outgoing propagation, in [-1, 1].
        asymmetry: Mean cosine of the phase, strictly between -1 and 1.

    Returns:
        New samples of the same shape and dtype, with a phase mean of one over 4π.
        The peak is evaluated in float64 before rounding, so a scalar asymmetry
        extremely close to ±1 is not rounded to the singular endpoint before use.

    Raises:
        ValueError: A cosine, asymmetry, dtype or output exceeds finite support.
    """
    _check_cosine(scattering_cosine)
    if not -1 < asymmetry < 1:
        raise ValueError("phase asymmetry must be in (-1, 1)")
    cosine = scattering_cosine.astype(np.float64, copy=False)
    g = abs(asymmetry)
    reduced = cosine if asymmetry >= 0 else -cosine
    # Avoid loss of the positive denominator at the forward and backward peaks.
    denominator = (1 - g) ** 2 + 2 * g * (1 - reduced)
    with np.errstate(over="ignore", under="ignore"):
        result = ((1 - g) * (1 + g) / denominator**1.5).astype(scattering_cosine.dtype)
    if not np.isfinite(result).all():
        raise ValueError("phase samples exceed finite support")
    return result


def _check_cosine(values: FloatArray[Float]) -> None:
    """Check supplied cosines before phase evaluation.

    Raises:
        ValueError: Cosines or precision are outside the supported range.
    """
    require_same_float_dtype(values)
    if not np.all(np.abs(values) <= 1):
        raise ValueError("scattering cosines must lie in [-1, 1]")


def _reference_power_law(
    grid: SpectralGrid[Float],
    reference: float,
    wavelength_nm: float,
    exponent: float,
) -> FloatArray[np.float64]:
    """Evaluate a reference-normalized wavelength law in the original point order.

    Returns:
        Values in float64 for intermediate calculations.

    Raises:
        ValueError: A reference or exponent is outside finite physical support.
    """
    if not (
        isfinite(reference) and reference >= 0 and isfinite(wavelength_nm) and wavelength_nm > 0
    ):
        raise ValueError("reference magnitude and wavelength must be finite and physical")
    if not isfinite(exponent):
        raise ValueError("power-law exponent must be finite")
    points = grid.points.astype(np.float64, copy=False)
    if not reference or not exponent:
        return np.full_like(points, reference)
    log_points = np.log(points)
    if grid.coordinate is SpectralCoordinate.WAVENUMBER_CM1:
        log_points = log(NM_PER_CM) - log_points
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(log(reference) + exponent * (log(wavelength_nm) - log_points))


def _cast_depth[P: Float](grid: SpectralGrid[P], values: FloatArray[np.float64]) -> FloatArray[P]:
    """Check evaluated depth after conversion to the grid precision.

    Returns:
        Depth in grid precision.

    Raises:
        ValueError: The depth exceeds finite support.
    """
    with np.errstate(over="ignore"):
        output = values.astype(grid.points.dtype, copy=False)
    if not np.isfinite(output).all():
        raise ValueError("prescribed optical depth exceeds finite support")
    return output
