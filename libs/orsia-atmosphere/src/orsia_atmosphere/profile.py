"""Represent pressure-level thermodynamics and prepare a terrain-supported profile."""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, datetime
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype
from orsia_foundations.species import GasSpecies

if TYPE_CHECKING:
    from orsia_foundations import GeographicPoint


@dataclass(frozen=True, eq=False)
class AltitudeReference[P: Float]:
    """Independent reference tabulations on one altitude axis, without a location or time.

    Attributes:
        altitude_m: Increasing native heights in m.
        pressure_pa: Decreasing positive pressures in Pa.
        temperature_k: Positive temperatures in K.
        mole_fractions: Independently tabulated mol/mol total air, including water
            when available. Their sum need not close the atmospheric budget.

    All vectors are read-only snapshots, shape (level,), with one common dtype.
    """

    altitude_m: FloatArray[P]
    pressure_pa: FloatArray[P]
    temperature_k: FloatArray[P]
    mole_fractions: Mapping[GasSpecies, FloatArray[P]]

    def __post_init__(self) -> None:
        """Preserve the validated tabulations independently.

        Raises:
            ValueError: Invalid, mixed-precision or misaligned samples.
        """
        pressure = snapshot_pressure(self.pressure_pa)
        altitude = self.altitude_m.copy()
        temperature = self.temperature_k.copy()
        gases = {gas: values.copy() for gas, values in self.mole_fractions.items()}
        require_same_float_dtype(pressure, altitude, temperature, *gases.values())
        for vector in (altitude, temperature, *gases.values()):
            if vector.shape != pressure.shape or not np.isfinite(vector).all():
                raise ValueError("reference samples must be finite and aligned with pressure")
            vector.setflags(write=False)
        if np.any(altitude[1:] <= altitude[:-1]):
            raise ValueError("reference altitudes must increase")
        validate_temperature(temperature)
        for gas, values in gases.items():
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f"reference mole fraction of {gas} must be in [0, 1]")
        object.__setattr__(self, "pressure_pa", pressure)
        object.__setattr__(self, "altitude_m", altitude)
        object.__setattr__(self, "temperature_k", temperature)
        object.__setattr__(self, "mole_fractions", MappingProxyType(gases))


@dataclass(frozen=True, eq=False)
class PressureProfile[P: Float]:
    """Describe one column of thermodynamic samples aligned on a common pressure grid.

    Attributes:
        pressure_pa: Pressures in Pa, strictly decreasing from bottom to top.
            A raw profile may end with a zero-pressure source knot.
        temperature_k: Positive temperatures in K at the corresponding pressures.
        specific_humidity_kg_kg: Water vapour mass per total moist-air mass in [0, 1).
        valid_time: Timezone-aware sample time, stored in UTC.
        location: Horizontal position. Supply it with ``valid_time`` or omit both.

    The constructor validates nonempty, finite vectors of equal length and stores
    independent read-only snapshots in one float32 or float64 dtype. Invalid
    inputs raise ``ValueError``.
    """

    pressure_pa: FloatArray[P]
    temperature_k: FloatArray[P]
    specific_humidity_kg_kg: FloatArray[P]
    _: KW_ONLY
    valid_time: datetime | None = None
    location: GeographicPoint | None = None

    def __post_init__(self) -> None:
        """Validate and snapshot the shared pressure grid and its two fields.

        Raises:
            ValueError: The vectors are misaligned or contain invalid thermodynamics.
        """
        require_same_float_dtype(self.pressure_pa, self.temperature_k, self.specific_humidity_kg_kg)
        instant = profile_time_utc(self.valid_time, self.location)
        object.__setattr__(self, "valid_time", instant)
        pressure = snapshot_pressure(self.pressure_pa, allow_terminal_zero=True)
        temperature = self.temperature_k.copy()
        humidity = self.specific_humidity_kg_kg.copy()
        if temperature.shape != pressure.shape or humidity.shape != pressure.shape:
            raise ValueError("temperature and specific humidity must align with pressure_pa")
        validate_temperature(temperature)
        validate_specific_humidity(humidity)
        object.__setattr__(self, "pressure_pa", pressure)
        for name, values in (
            ("temperature_k", temperature),
            ("specific_humidity_kg_kg", humidity),
        ):
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def ground_pressure_profile[P: Float](
    profile: PressureProfile[P],
    *,
    surface_pressure_pa: float | P,
    surface_temperature_k: float | P | None = None,
    surface_specific_humidity_kg_kg: float | P | None = None,
) -> PressureProfile[P]:
    """Prepare thermodynamic knots for a column that starts at the ground.

    Args:
        profile: Source thermodynamics at native pressure knots for the sampled point.
        surface_pressure_pa: Positive surface pressure in Pa at the same point and time.
        surface_temperature_k: Optional additional temperature in K at surface pressure.
            Supply it together with surface specific humidity, collocated with the profile.
        surface_specific_humidity_kg_kg: Optional water vapour mass per total moist-air
            mass at surface pressure. Supply it together with surface temperature.

    Returns:
        An independent profile with a surface knot followed by the original knots with
        lower pressure. Surface values are rounded to the profile dtype. Explicit
        surface data take precedence at an exact pressure tie.
        Without explicit data, an existing knot at exactly surface pressure is required.

    Raises:
        ValueError: Invalid surface data, an unsupported gap between surface and profile,
            or no source knot above the surface. No thermodynamic values are extrapolated.
    """
    if not isfinite(surface_pressure_pa) or surface_pressure_pa <= 0:
        raise ValueError("surface_pressure_pa must be finite and positive")
    if (surface_temperature_k is None) != (surface_specific_humidity_kg_kg is None):
        raise ValueError("provide both surface temperature and surface specific humidity")
    stop = profile.pressure_pa.size - int(profile.pressure_pa[-1] == 0)
    pressure = profile.pressure_pa[:stop]
    surface_pressure = pressure.dtype.type(surface_pressure_pa)
    if not np.isfinite(surface_pressure) or surface_pressure <= 0:
        raise ValueError("surface_pressure_pa is outside the profile dtype range")
    above = int(np.searchsorted(-pressure, -surface_pressure, side="right"))
    if above == pressure.size:
        raise ValueError("the pressure profile has no knot above the surface")
    if surface_temperature_k is None or surface_specific_humidity_kg_kg is None:
        if above == 0 or pressure[above - 1] != surface_pressure:
            raise ValueError(
                f"unsupported surface pressure gap: surface at {surface_pressure_pa:g} Pa, "
                f"first above-ground knot at {pressure[above]:g} Pa; "
                "provide collocated surface temperature and specific humidity"
            )
        return replace(
            profile,
            pressure_pa=pressure[above - 1 :],
            temperature_k=profile.temperature_k[above - 1 : stop],
            specific_humidity_kg_kg=profile.specific_humidity_kg_kg[above - 1 : stop],
        )
    return replace(
        profile,
        pressure_pa=np.concatenate(
            (np.array([surface_pressure], dtype=pressure.dtype), pressure[above:])
        ),
        temperature_k=np.concatenate(
            (
                np.array([surface_temperature_k], dtype=pressure.dtype),
                profile.temperature_k[above:stop],
            )
        ),
        specific_humidity_kg_kg=np.concatenate(
            (
                np.array([surface_specific_humidity_kg_kg], dtype=pressure.dtype),
                profile.specific_humidity_kg_kg[above:stop],
            )
        ),
    )


def sample_time_utc(valid_time: datetime) -> datetime:
    """Normalize a timezone-aware time to UTC.

    Args:
        valid_time: Timezone-aware sample time.

    Returns:
        The same instant in UTC.

    Raises:
        ValueError: The sample time is naive.
    """
    if valid_time.utcoffset() is None:
        raise ValueError("expected a timezone-aware instant")
    return valid_time.astimezone(UTC)


def profile_time_utc(
    valid_time: datetime | None, location: GeographicPoint | None
) -> datetime | None:
    """Check that a profile specifies both its time and location or neither.

    Args:
        valid_time: Timezone-aware sample time, if known.
        location: Horizontal position, if known.

    Returns:
        The UTC sample time, or None for an unlocated profile.

    Raises:
        ValueError: The time is naive or only one argument is present.
    """
    if (valid_time is None) != (location is None):
        raise ValueError("supply valid_time and location together")
    return None if valid_time is None else sample_time_utc(valid_time)


def validate_temperature[P: Float](temperature_k: FloatArray[P]) -> None:
    """Reject invalid temperatures before interpolation or profile construction.

    Args:
        temperature_k: Temperature samples in K of any shape.

    Raises:
        ValueError: At least one sample is nonfinite or nonpositive.
    """
    if np.any(~np.isfinite(temperature_k)) or np.any(temperature_k <= 0):
        raise ValueError("temperature (t) must be finite and positive")


def validate_specific_humidity[P: Float](
    specific_humidity_kg_kg: FloatArray[P],
) -> None:
    """Reject invalid specific humidities before interpolation or profile construction.

    Args:
        specific_humidity_kg_kg: Water vapour mass per total moist-air mass, of any shape.

    Raises:
        ValueError: At least one sample is nonfinite or outside [0, 1).
    """
    if np.any(~np.isfinite(specific_humidity_kg_kg)) or np.any(
        (specific_humidity_kg_kg < 0) | (specific_humidity_kg_kg >= 1)
    ):
        raise ValueError("specific humidity (q) must be finite and in [0, 1)")


def snapshot_pressure[P: Float](
    pressure_pa: FloatArray[P],
    *,
    allow_terminal_zero: bool = False,
) -> FloatArray[P]:
    """Own and validate a common vertical grid for pressure-level fields.

    Args:
        pressure_pa: Pressures in Pa, strictly decreasing from bottom to top.
        allow_terminal_zero: Allow a last node at zero, with positive support below it.

    Returns:
        An independent vector in the input dtype, marked read-only.

    Raises:
        ValueError: The pressure grid is empty, invalid or not one-dimensional.
    """
    require_same_float_dtype(pressure_pa)
    pressure = pressure_pa.copy()
    if pressure.ndim != 1 or not pressure.size or np.any(~np.isfinite(pressure)):
        raise ValueError("pressure_pa must be a nonempty finite vector")
    if np.any(pressure[:-1] <= pressure[1:]):
        raise ValueError("pressure_pa must be strictly decreasing")
    if pressure[-1] < 0 or (pressure[-1] == 0 and not (allow_terminal_zero and pressure.size > 1)):
        raise ValueError("pressure_pa must have positive support")
    pressure.setflags(write=False)
    return pressure
