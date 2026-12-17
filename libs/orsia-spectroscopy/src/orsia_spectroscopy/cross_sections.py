"""Evaluate isolated molecular lines or replay fixed layer cross sections."""

from dataclasses import dataclass
from math import isfinite, pi
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralGrid
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype
from orsia_spectroscopy.references import LineSpectroscopy, SpectralLineTable

_T_REF_K = 296.0
_P_REF_PA = 101_325.0
_MT_CKD_LOCAL_CUTOFF_CM1 = 25.0
_WATER = GasSpecies("H2O")


def evaluate_line_cross_sections(
    reference: LineSpectroscopy,
    grid: SpectralGrid[np.float64],
    *,
    pressure_pa: NDArray[np.float64],
    temperature_k: NDArray[np.float64],
    wing_cutoff_cm1: float,
    max_abs_pressure_shift_ref_cm1: float,
    self_fraction: float | NDArray[np.float64] = 0.0,
    profile: Literal["voigt", "doppler", "lorentz"] = "voigt",
    line_convention: Literal["truncated", "mt_ckd_local"] = "truncated",
) -> NDArray[np.float64]:
    """Sample HITRAN absorption at explicit states without layer geometry or I/O.

    Use isolated lines, natural isotopic abundances, and linear interpolation of
    the supplied partition sums. Apply the reference pressure shift to total
    pressure. Use the tabulated air temperature exponent for both broadening terms.

    Args:
        reference: Lines, partition sums and mass for one HITRAN isotopologue.
        grid: Increasing float64 vacuum wavenumbers in cm^-1, with any declared gaps.
        pressure_pa: Finite nonnegative total pressures, shape (layer,), in Pa.
            The Lorentz-only profile requires strictly positive pressures.
        temperature_k: Positive temperatures in K, in matching nonempty layer order.
            The states and the 296 K reference must lie within the partition knots.
        wing_cutoff_cm1: Positive finite distance from the shifted centre in cm^-1,
            inclusive. Truncation does not renormalize the profiles.
        max_abs_pressure_shift_ref_cm1: Finite nonnegative bound on the absolute shift
            at 101325 Pa, in cm^-1. The bound must apply to the source, including
            potentially contributing lines outside the loaded intervals. Each grid
            segment needs line-centre coverage padded by the wing cutoff plus this
            bound scaled by the largest requested pressure divided by 101325 Pa.
        self_fraction: Self partial pressure divided by total pressure, in [0, 1].
            Supply a scalar or one value per layer. The remainder is treated as air;
            zero assumes trace-gas broadening by air only.
        profile: Voigt convolution, Doppler-only Gaussian, or Lorentz-only profile.
        line_convention: ``truncated`` keeps the selected profile up to the cutoff.
            ``mt_ckd_local`` requires H2O, a 25 cm^-1 cutoff and a Voigt or Lorentz
            profile. It subtracts the layer Lorentz profile value at 25 cm^-1
            across the included window. The local Lorentz profile is nonnegative
            and exactly zero at either cutoff. Evaluate the continuum separately.

    Returns:
        New float64 point samples in (layer, spectral point) order, in m^2 per
        whole-species molecule. The tabulated isotopologue abundance is retained.
        Covered points with no contributing transitions have zero cross section.

    Raises:
        ValueError: The dtype, coordinate, profile, line convention, states, partition support,
            shift bound or line-centre coverage is invalid, or the result is nonfinite.
    """
    # Importing the spectroscopy API must not load SciPy before an operation needs it.
    from scipy.constants import Boltzmann, c, h
    from scipy.special import voigt_profile

    if grid.points.dtype != np.dtype(np.float64):
        raise ValueError("line evaluation currently requires a float64 grid and states")
    require_same_float_dtype(grid.points, pressure_pa, temperature_k)
    if grid.coordinate is not SpectralCoordinate.WAVENUMBER_CM1:
        raise ValueError("line evaluation requires a vacuum wavenumber grid")
    if profile not in ("voigt", "doppler", "lorentz"):
        raise ValueError("unsupported line profile")
    local = _uses_mt_ckd_pedestal(reference, wing_cutoff_cm1, profile, line_convention)
    fractions = _layer_fractions(pressure_pa, temperature_k, self_fraction)
    if profile == "lorentz" and np.any(pressure_pa == 0):
        raise ValueError("Lorentz requires positive layer pressures")
    pressure_ratio = pressure_pa / _P_REF_PA
    _require_line_coverage(
        reference,
        grid,
        wing_cutoff_cm1,
        max_abs_pressure_shift_ref_cm1,
        float(pressure_ratio.max()),
    )
    partition_ratio = _partition_ratio(reference, temperature_k)
    doppler_factor = np.sqrt(Boltzmann * temperature_k / reference.molecular_mass_kg) / c
    points = grid.points
    result = np.zeros((pressure_pa.size, points.size), dtype=np.float64)
    for database in reference.databases:
        for index, centre in enumerate(database.centre_cm1):
            centres = centre + database.pressure_shift_ref_cm1[index] * pressure_ratio
            lower, upper = centres - wing_cutoff_cm1, centres + wing_cutoff_cm1
            starts = np.searchsorted(points, lower, side="left")
            stops = np.searchsorted(points, upper, side="right")
            layers = np.flatnonzero(starts < stops)
            if layers.size == 0:
                continue
            strength = _line_strength(
                database, index, temperature_k, partition_ratio, 100.0 * h * c / Boltzmann
            )
            sigma = centre * doppler_factor if profile != "lorentz" else np.zeros_like(strength)
            gamma = (
                np.zeros_like(strength)
                if profile == "doppler"
                else _lorentz_width(database, index, pressure_ratio, temperature_k, fractions)
            )
            local_lorentz = local and profile == "lorentz"
            pedestal = _line_pedestal(gamma, local and not local_lorentz)
            for layer in layers:
                window = slice(starts[layer], stops[layer])
                samples = points[window]
                offset = samples - centres[layer]
                shape = voigt_profile(offset, sigma[layer], gamma[layer])
                if local_lorentz:
                    # Factor the difference of the two Lorentzians to avoid cancellation.
                    distance = np.minimum(np.abs(offset), wing_cutoff_cm1)
                    margin = wing_cutoff_cm1 - distance
                    margin[(samples == lower[layer]) | (samples == upper[layer])] = 0.0
                    shape *= (margin * (wing_cutoff_cm1 + distance)) / (
                        wing_cutoff_cm1**2 + gamma[layer] ** 2
                    )
                # Rounded search bounds can include a point beyond the shifted wing.
                profile_values = shape - pedestal[layer]
                profile_values[np.abs(offset) > wing_cutoff_cm1] = 0.0
                result[layer, window] += strength[layer] * profile_values
    if not np.isfinite(result).all():
        raise ValueError("line evaluation produced nonfinite cross sections")
    return result


@dataclass(frozen=True, eq=False)
class LayerCrossSections[P: Float]:
    """Preserve native conditions, layer geometry and fixed cross sections from an NPZ.

    Direct construction retains the supplied grid and arrays without copying or
    validating them. Use the Data ``read_cross_section_table`` reader to obtain validated data
    backed by independent arrays.

    Attributes:
        species: Whole-gas species identified by the caller.
        isotopologue: Optional isotope identifier, independent of species.
        kind: Cross sections or coefficients for continuum excluding lines.
        grid: Positive increasing wavenumbers in cm^-1.
        temperature_k: Native (layer,) temperatures in kelvins.
        pressure_pa: Native (layer,) pressures in pascals.
        cross_sections_m2_per_molecule: Values in (layer, spectral point) order.
        height_edges_m: Caller-supplied increasing layer interfaces in metres.
    """

    species: GasSpecies
    isotopologue: str | None
    kind: Literal["cross_section", "continuum_excluding_lines"]
    grid: SpectralGrid[P]
    temperature_k: FloatArray[P]
    pressure_pa: FloatArray[P]
    cross_sections_m2_per_molecule: FloatArray[P]
    height_edges_m: FloatArray[P]


def _uses_mt_ckd_pedestal(
    reference: LineSpectroscopy,
    cutoff_cm1: float,
    profile: str,
    line_convention: str,
) -> bool:
    """Restrict the continuum-compatible convention to local pressure-broadened water lines.

    Returns:
        Whether to subtract the MT_CKD Lorentz pedestal.

    Raises:
        ValueError: The convention is unknown or incompatible with the selected line model.
    """
    if line_convention == "truncated":
        return False
    if line_convention != "mt_ckd_local":
        raise ValueError("unsupported line convention")
    if (
        reference.species != _WATER
        or cutoff_cm1 != _MT_CKD_LOCAL_CUTOFF_CM1
        or profile == "doppler"
    ):
        raise ValueError("MT_CKD local lines require H2O, a 25 cm^-1 cutoff, and Voigt or Lorentz")
    return True


def _line_pedestal(gamma: NDArray[np.float64], local: bool) -> NDArray[np.float64]:
    """Determine the profile value to subtract at each point inside the line window.

    Returns:
        The Lorentz pedestal for each layer, or zero for the truncated convention.
    """
    if local:
        return gamma / (pi * (_MT_CKD_LOCAL_CUTOFF_CM1**2 + gamma**2))
    return np.zeros_like(gamma)


def _layer_fractions(
    pressure_pa: NDArray[np.float64],
    temperature_k: NDArray[np.float64],
    self_fraction: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    if pressure_pa.ndim != 1 or pressure_pa.size == 0 or temperature_k.shape != pressure_pa.shape:
        raise ValueError("pressure and temperature require matching nonempty layer vectors")
    if not np.all(np.isfinite(pressure_pa) & (pressure_pa >= 0)):
        raise ValueError("layer pressure must be finite and nonnegative")
    if not np.all(np.isfinite(temperature_k) & (temperature_k > 0)):
        raise ValueError("layer temperature must be positive and finite")
    if isinstance(self_fraction, np.ndarray):
        require_same_float_dtype(pressure_pa, self_fraction)
    fraction = np.asarray(self_fraction, dtype=np.float64)
    if fraction.ndim != 0 and fraction.shape != pressure_pa.shape:
        raise ValueError("self fraction must be scalar or match the layer shape")
    if not np.all((0 <= fraction) & (fraction <= 1)):
        raise ValueError("self fraction must lie in [0, 1]")
    return np.broadcast_to(fraction, pressure_pa.shape)


def _require_line_coverage(
    reference: LineSpectroscopy,
    grid: SpectralGrid[np.float64],
    wing_cutoff_cm1: float,
    max_abs_pressure_shift_ref_cm1: float,
    max_pressure_ratio: float,
) -> None:
    if not isfinite(wing_cutoff_cm1) or wing_cutoff_cm1 <= 0:
        raise ValueError("wing cutoff must be positive and finite")
    if not isfinite(max_abs_pressure_shift_ref_cm1) or max_abs_pressure_shift_ref_cm1 < 0:
        raise ValueError("reference pressure-shift bound must be finite and nonnegative")
    padding = wing_cutoff_cm1 + max_abs_pressure_shift_ref_cm1 * max_pressure_ratio
    for low, high in grid.intervals:
        required_low = max(0.0, low - padding)
        required_high = high + padding
        if not any(
            lo <= required_low and required_high <= hi
            for lo, hi in (database.coverage_cm1 for database in reference.databases)
        ):
            raise ValueError("incomplete line-centre coverage for pressure-shifted wings")
    if any(
        np.any(np.abs(database.pressure_shift_ref_cm1) > max_abs_pressure_shift_ref_cm1)
        for database in reference.databases
    ):
        raise ValueError("loaded transition exceeds the declared reference pressure-shift bound")


def _partition_ratio(
    reference: LineSpectroscopy, temperatures_k: NDArray[np.float64]
) -> NDArray[np.float64]:
    table = reference.partition_table
    knots = table.temperatures_k
    if knots[0] > min(_T_REF_K, temperatures_k.min()) or knots[-1] < max(
        _T_REF_K, temperatures_k.max()
    ):
        raise ValueError("partition sums must cover all temperatures and the 296 K reference")
    return np.interp(_T_REF_K, knots, table.partition_sums) / np.interp(
        temperatures_k, knots, table.partition_sums
    )


def _line_strength(
    database: SpectralLineTable,
    index: int,
    temperatures_k: NDArray[np.float64],
    partition_ratio: NDArray[np.float64],
    second_radiation_cm_k: float,
) -> NDArray[np.float64]:
    population = np.exp(
        second_radiation_cm_k
        * database.lower_energy_cm1[index]
        * (1 / _T_REF_K - 1 / temperatures_k)
    )
    transition_k = second_radiation_cm_k * database.centre_cm1[index]
    stimulated = np.expm1(-transition_k / temperatures_k) / np.expm1(-transition_k / _T_REF_K)
    # Convert cm^2 to m^2; the normalized profile supplies the other factor of cm.
    return (
        (1e-4 * database.strength_ref_cm_per_molecule[index])
        * partition_ratio
        * population
        * stimulated
    )


def _lorentz_width(
    database: SpectralLineTable,
    index: int,
    pressure_ratio: NDArray[np.float64],
    temperatures_k: NDArray[np.float64],
    self_fraction: NDArray[np.float64],
) -> NDArray[np.float64]:
    width_ref = (1 - self_fraction) * database.air_hwhm_ref_cm1[
        index
    ] + self_fraction * database.self_hwhm_ref_cm1[index]
    return (
        width_ref
        * pressure_ratio
        * (_T_REF_K / temperatures_k) ** database.temperature_exponent[index]
    )
