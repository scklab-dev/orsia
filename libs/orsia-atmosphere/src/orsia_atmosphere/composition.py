"""Represent and align gas fractions on pressure levels without file readers."""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, replace
from datetime import datetime
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_atmosphere.profile import (
    PressureProfile,
    profile_time_utc,
    snapshot_pressure,
)
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype
from orsia_foundations.species import GasSpecies

if TYPE_CHECKING:
    from orsia_foundations import GeographicPoint


@dataclass(frozen=True, eq=False)
class GasFraction[P: Float]:
    """One fraction vector on an explicitly declared mass or mole basis.

    ``dry_air_*`` excludes water from the denominator; ``total_air_*`` includes
    water. Mass fractions require the species molar mass in kg/mol; mole fractions
    do not use it. Values are retained as a read-only snapshot in the input dtype.
    """

    values: FloatArray[P]
    convention: Literal["dry_air_mass", "total_air_mass", "dry_air_mole", "total_air_mole"]
    molar_mass_kg_mol: float | None = None
    __hash__ = None

    def __post_init__(self) -> None:
        """Validate the basis and preserve the validated values independently.

        Raises:
            ValueError: Invalid fraction vector, convention, or molar mass.
        """
        require_same_float_dtype(self.values)
        values = self.values.copy()
        if (
            values.ndim != 1
            or not values.size
            or np.any(~np.isfinite(values) | (values < 0) | (values > 1))
        ):
            raise ValueError("gas fractions must be a nonempty finite vector with values in [0, 1]")
        mass = self.molar_mass_kg_mol
        if self.convention in ("dry_air_mass", "total_air_mass"):
            if mass is None or not isfinite(mass) or mass <= 0:
                raise ValueError("mass fractions require a finite, positive molar mass")
        elif self.convention in ("dry_air_mole", "total_air_mole"):
            if mass is not None:
                raise ValueError("omit the molar mass for mole fractions")
        else:
            raise ValueError(f"unsupported gas fraction convention: {self.convention!r}")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, eq=False)
class PressureGasProfile[P: Float]:
    """Describe non-water gas fractions on one pressure grid at a sampled point.

    Attributes:
        pressure_pa: Positive pressures in Pa, strictly decreasing from bottom to top.
        gas_fractions: Nonempty mapping of gas identities to fractions aligned with
            ``pressure_pa``. Each fraction retains its own air basis and molar mass.
        valid_time: Timezone-aware sample time, stored in UTC.
        location: Horizontal position. Supply it with ``valid_time`` or omit both.

    The constructor snapshots the grid and mapping and shares the read-only
    fraction vectors in one float32 or float64 dtype. It raises ``ValueError``
    for an invalid grid, an empty mapping, H2O, or misaligned values. The
    hydrostatic constructor checks the combined composition against the dry-air budget.
    """

    pressure_pa: FloatArray[P]
    gas_fractions: Mapping[GasSpecies, GasFraction[P]]
    _: KW_ONLY
    valid_time: datetime | None = None
    location: GeographicPoint | None = None

    def __post_init__(self) -> None:
        """Validate and snapshot the common pressure grid and all aligned fractions.

        Raises:
            ValueError: Invalid grid or fractions, missing composition, or supplied H2O.
        """
        instant = profile_time_utc(self.valid_time, self.location)
        object.__setattr__(self, "valid_time", instant)
        pressure = snapshot_pressure(self.pressure_pa)
        if not self.gas_fractions or GasSpecies("H2O") in self.gas_fractions:
            raise ValueError("provide at least one non-water gas fraction and no H2O")
        fractions = dict(self.gas_fractions)
        for species, fraction in fractions.items():
            require_same_float_dtype(pressure, fraction.values)
            if fraction.values.shape != pressure.shape:
                raise ValueError(f"{species} fractions must be aligned with pressure_pa")
        object.__setattr__(self, "pressure_pa", pressure)
        object.__setattr__(self, "gas_fractions", MappingProxyType(fractions))


def profiles_collocated[P: Float](
    weather: PressureProfile[P], composition: PressureGasProfile[P]
) -> bool:
    """Return whether the weather and gas profiles share a known time and location.

    Args:
        weather: Pressure-level thermodynamics.
        composition: Pressure-level non-water gas fractions.

    Returns:
        True for equal UTC times and latitudes and matching longitudes modulo 360 degrees.
    """
    return (
        weather.valid_time == composition.valid_time
        and weather.location is not None
        and composition.location is not None
        and weather.location.is_collocated_with(composition.location)
    )


def collocate_gas_fractions[P: Float](
    composition: PressureGasProfile[P],
    weather: PressureProfile[P],
) -> PressureGasProfile[P]:
    """Interpolate gas fractions to the pressure knots of collocated weather.

    Args:
        composition: Native gas fractions on their sampled pressure grid.
        weather: Thermodynamic pressure profile, including any collocated surface knot.

    Returns:
        A composition profile with the weather point and axis, in source species order, for
        ``hydrostatic_atmosphere``. Values vary linearly in log pressure between source
        knots. Both profiles and the result share one dtype. Each gas retains its
        original convention and molar mass.

    Raises:
        ValueError: A point is unknown, the dtypes or sample points do not agree,
            or the weather grid extends beyond the composition's pressure support.
    """
    if not profiles_collocated(weather, composition):
        raise ValueError("composition and weather must have the same valid time and point")
    source = composition.pressure_pa
    target = weather.pressure_pa
    if target[0] > source[0] or target[-1] < source[-1]:
        raise ValueError("weather pressure knots exceed composition support; select the overlap")
    require_same_float_dtype(source, target)
    fractions = composition.gas_fractions
    if source.size > 1:
        knots = source[::-1]
        right = np.clip(np.searchsorted(knots, target, side="right"), 1, knots.size - 1)
        low, high = knots[right - 1], knots[right]
        # Form the small weight directly even when the opposite weight rounds to one.
        from_low = _log_pressure_distance(low, target)
        from_high = _log_pressure_distance(target, high)
        near_low = from_low <= from_high
        small = np.minimum(from_low, from_high) / (from_low + from_high)
        low_weight = np.where(near_low, 1 - small, small)
        high_weight = np.where(near_low, small, 1 - small)
        fractions = {
            species: replace(
                fraction,
                values=low_weight * fraction.values[::-1][right - 1]
                + high_weight * fraction.values[::-1][right],
            )
            for species, fraction in composition.gas_fractions.items()
        }
    return PressureGasProfile(
        target,
        fractions,
        valid_time=weather.valid_time,
        location=weather.location,
    )


def _log_pressure_distance[P: Float](low: FloatArray[P], high: FloatArray[P]) -> FloatArray[P]:
    """Evaluate log pressure distances between pairs of positive pressures.

    Returns:
        Logarithm of the high-to-low ratio, using the relative pressure difference
        for close knots to avoid subtracting nearly equal logarithms.
    """
    close = high - low < low
    distance = np.log(high) - np.log(low)
    distance[close] = np.log1p((high[close] - low[close]) / low[close])
    return distance
