"""Build molecular layer columns from meteorological samples on pressure knots."""

from collections.abc import Mapping
from math import isfinite

import numpy as np

from orsia_atmosphere.column import LayerAtmosphere
from orsia_atmosphere.composition import GasFraction, PressureGasProfile, profiles_collocated
from orsia_atmosphere.profile import PressureProfile
from orsia_foundations.constants import (
    AVOGADRO_MOL1,
    GAS_CONSTANT_J_MOL_K,
    MOLAR_MASS_DRY_AIR_KG_MOL,
    MOLAR_MASS_WATER_KG_MOL,
)
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype
from orsia_foundations.species import GasSpecies

_WATER = GasSpecies("H2O")


def hydrostatic_atmosphere[P: Float](
    profile: PressureProfile[P],
    target_interfaces_pa: FloatArray[P],
    *,
    bottom_altitude_m: float,
    gravity_m_s2: float,
    composition: PressureGasProfile[P] | None = None,
) -> LayerAtmosphere[P]:
    """Construct pressure-targeted layers with molecular amounts and approximate heights.

    Args:
        profile: Thermodynamics at decreasing source pressures. A terminal zero
            is discarded, never used to bracket a target. Temperature is linear
            in pressure for its layer mean. Specific humidity supplies all H2O.
        target_interfaces_pa: At least two finite, positive interface pressures in Pa,
            strictly decreasing and bracketed by the sample pressure extent.
            The first interface is the selected bottom pressure.
        bottom_altitude_m: Finite altitude in m assigned to the first target interface.
        gravity_m_s2: Finite, positive constant gravity in m/s².
        composition: Optional non-water fractions on the same positive pressure
            knots, in the same dtype. Known sample points must be collocated.
            Unlisted constituents occupy the residual dry-air budget.

    Returns:
        Independent ``LayerAtmosphere`` in the common dtype of all input arrays,
        with arithmetic-mean interface pressures,
        pressure-mass mean temperatures, and molecular amounts per m². H2O is first,
        followed by gases in mapping iteration order. Amounts are constant per Pa within
        each source knot interval, using the mean of the converted endpoint amounts per Pa.
        Any partitions of the same pressure extent conserve dry-air and gas amounts up to
        rounding. Heights use a hypsometric step with the pressure-mass mean of the product
        of temperature and specific gas constant. The specific gas constant uses source
        interval mean humidity and fixed molar masses for dry air and water. Heights can
        change with the target partition.

    Raises:
        ValueError: The inputs violate the dtype, grid, physical-state or composition constraints,
            or the computed layer state or amounts are invalid.
    """
    require_same_float_dtype(profile.pressure_pa, target_interfaces_pa)
    stop = profile.pressure_pa.size - int(profile.pressure_pa[-1] == 0)
    knots = profile.pressure_pa[:stop]
    target = _pressure_grid(target_interfaces_pa)
    if knots.size < 2 or target[0] > knots[0] or target[-1] < knots[-1]:
        raise ValueError(
            "target interfaces must be bracketed by at least two positive pressure knots"
        )
    if not isfinite(bottom_altitude_m):
        raise ValueError("bottom_altitude_m must be finite")
    if not isfinite(gravity_m_s2) or gravity_m_s2 <= 0:
        raise ValueError("gravity_m_s2 must be finite and positive")

    temperature = profile.temperature_k[:stop]
    humidity = profile.specific_humidity_kg_kg[:stop]
    fractions = _aligned_fractions(profile, knots, composition)
    dry_moles = (1 - humidity) / MOLAR_MASS_DRY_AIR_KG_MOL
    water_moles = humidity / MOLAR_MASS_WATER_KG_MOL
    gases = _gas_moles_per_kg(fractions, humidity, dry_moles, water_moles)
    moles_per_kg = np.column_stack((dry_moles, water_moles, gases))
    interval_moles_per_kg = (moles_per_kg[:-1] + moles_per_kg[1:]) * 0.5
    molecules_per_pa = interval_moles_per_kg * (AVOGADRO_MOL1 / gravity_m_s2)
    interval_r = GAS_CONSTANT_J_MOL_K * interval_moles_per_kg[:, :2].sum(axis=1)
    amounts, layer_temperature, layer_rt = _integrate_overlaps(
        knots, target, temperature, molecules_per_pa, interval_r
    )
    bottom, top = target[:-1], target[1:]
    # Use log1p near coincident pressures and log differences for large pressure ratios.
    close = bottom - top < top
    log_ratio = np.log(bottom) - np.log(top)
    log_ratio[close] = np.log1p((bottom[close] - top[close]) / top[close])
    height = np.concatenate(
        (
            np.array([bottom_altitude_m], dtype=knots.dtype),
            bottom_altitude_m + np.cumsum(layer_rt / gravity_m_s2 * log_ratio),
        )
    )
    return LayerAtmosphere(
        height,
        bottom * 0.5 + top * 0.5,
        layer_temperature,
        (_WATER, *fractions),
        amounts[:, 0],
        amounts[:, 1:],
    )


def _pressure_grid[P: Float](values: FloatArray[P]) -> FloatArray[P]:
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("target_interfaces_pa must be a finite vector with at least two entries")
    if values[-1] <= 0 or np.any(values[:-1] <= values[1:]):
        raise ValueError("target interfaces must be positive and strictly decreasing")
    return values


def _aligned_fractions[P: Float](
    profile: PressureProfile[P],
    knots: FloatArray[P],
    composition: PressureGasProfile[P] | None,
) -> Mapping[GasSpecies, GasFraction[P]]:
    if composition is None:
        return {}
    require_same_float_dtype(knots, composition.pressure_pa)
    if not np.array_equal(knots, composition.pressure_pa):
        raise ValueError("composition pressure axis must match the positive weather knots")
    if (
        profile.valid_time is not None
        and composition.valid_time is not None
        and not profiles_collocated(profile, composition)
    ):
        raise ValueError("composition and weather must have the same valid time and point")
    return composition.gas_fractions


def _gas_moles_per_kg[P: Float](
    fractions: Mapping[GasSpecies, GasFraction[P]],
    humidity: FloatArray[P],
    dry_moles: FloatArray[P],
    water_moles: FloatArray[P],
) -> FloatArray[P]:
    """Convert declared gas fractions to mol per kg of total moist air at each knot.

    Returns:
        Moles per kg on the common knot axis and in mapping iteration order.
    Raises:
        ValueError: The species, convention, fraction, molar mass or budget is invalid.
    """
    gases = np.empty((humidity.size, len(fractions)), dtype=humidity.dtype)
    dry_mass = 1 - humidity
    dry_mass_used = np.zeros_like(dry_mass)
    for i, fraction in enumerate(fractions.values()):
        values = fraction.values
        convention = fraction.convention
        molar_mass = fraction.molar_mass_kg_mol
        if molar_mass is not None:
            mass = values * dry_mass if convention == "dry_air_mass" else values
            dry_mass_used += mass
            gases[:, i] = mass / molar_mass
        else:
            basis = dry_moles if convention == "dry_air_mole" else dry_moles + water_moles
            gases[:, i] = values * basis

    tolerance = 1 + 8 * float(np.finfo(humidity.dtype).eps)
    if np.any(dry_mass_used > dry_mass * tolerance):
        raise ValueError("mass fractions exceed the dry-air mass budget")
    if np.any(gases.sum(axis=1) > dry_moles * tolerance):
        raise ValueError("gas fractions exceed the dry-air molecular budget")
    return gases


def _integrate_overlaps[P: Float](
    knots: FloatArray[P],
    target: FloatArray[P],
    temperature: FloatArray[P],
    amounts_per_pa: FloatArray[P],
    specific_r: FloatArray[P],
) -> tuple[FloatArray[P], FloatArray[P], FloatArray[P]]:
    """Integrate fixed amount densities and pressure-mass weighted thermodynamic state.

    Returns:
        Target molecular amounts, mean temperature, and mean specific gas constant times
        temperature, in target layer order.
    """
    start = np.searchsorted(-knots, -target[:-1], side="right") - 1
    stop = np.searchsorted(-knots, -target[1:], side="left")
    n_layers = target.size - 1
    amounts = np.empty((n_layers, amounts_per_pa.shape[1]), dtype=knots.dtype)
    mean_temperature, mean_rt = np.empty((2, n_layers), dtype=knots.dtype)
    for i, (first, end) in enumerate(zip(start, stop, strict=True)):
        crossed = slice(first, end)
        following = slice(first + 1, end + 1)
        overlap_bottom = np.minimum(knots[crossed], target[i])
        overlap = overlap_bottom - np.maximum(knots[following], target[i + 1])
        midpoint_fraction = (knots[crossed] - overlap_bottom + overlap * 0.5) / (
            knots[crossed] - knots[following]
        )
        overlap_temperature = (1 - midpoint_fraction) * temperature[crossed] + (
            midpoint_fraction * temperature[following]
        )
        weights = overlap / (target[i] - target[i + 1])
        amounts[i] = overlap @ amounts_per_pa[crossed]
        mean_temperature[i] = weights @ overlap_temperature
        mean_rt[i] = weights @ (specific_r[crossed] * overlap_temperature)
    return amounts, mean_temperature, mean_rt
