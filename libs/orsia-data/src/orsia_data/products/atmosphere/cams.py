"""Read native CAMS EGG4 greenhouse gas fractions from local ADS NetCDF4 files."""

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, overload

import numpy as np

from orsia_atmosphere.composition import GasFraction, PressureGasProfile
from orsia_atmosphere.profile import sample_time_utc
from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere.cds_ads_netcdf import (
    MASS_FRACTION_UNITS,
    pressure_level_selection,
    sample_pressure_level_field,
)
from orsia_foundations.precision import Float, FloatArray, FloatDType, require_float_dtype
from orsia_foundations.species import GasSpecies

if TYPE_CHECKING:
    import h5netcdf

    from orsia_foundations import GeographicPoint

# ADS variable name, species identity, and molar mass in kg/mol.
_TRACERS = (("co2", GasSpecies("CO2"), 0.0440095), ("ch4", GasSpecies("CH4"), 0.0160425))


@overload
def sample_cams_egg4_gas_profile(
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    species: GasSpecies | None = None,
) -> PressureGasProfile[np.float64]: ...
@overload
def sample_cams_egg4_gas_profile[P: Float](
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    species: GasSpecies | None = None,
    dtype: FloatDType[P],
) -> PressureGasProfile[P]: ...
def sample_cams_egg4_gas_profile(
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    species: GasSpecies | None = None,
    dtype: FloatDType[Float] = np.float64,
) -> PressureGasProfile[Float]:
    """Sample locally supplied CAMS EGG4 pressure-level CO2 and/or CH4.

    Args:
        path: Local ADS NetCDF4 file supplying one or both tracer fields.
        valid_time: Timezone-aware time, converted to UTC.
        location: Requested geographic point.
        species: Read only this gas, or all supported gases if omitted.
        dtype: Native float32 or float64 for pressure, decoded fields and interpolation.
            The default is float64. Time and geographic support use native coordinates.

    Returns:
        Gas fractions at the requested point. Each tracer uses linear time and
        horizontal interpolation on the native EGG4 pressure knots without extrapolation.
        Fractions are in kg of tracer per kg of dry air and include the gas molar mass.

    Raises:
        MissingCapability: Requested quantity or interpolation support is absent.
        InconsistentProduct: Incompatible metadata or invalid samples.
        OSError: The local NetCDF4 file cannot be read.
        ValueError: The coordinates or supported field layout, units or samples are invalid.
    """
    import h5netcdf

    precision = np.dtype(dtype)
    require_float_dtype(precision)
    valid_time = sample_time_utc(valid_time)
    source = Path(path).absolute()
    try:
        with h5netcdf.File(source, "r", backend="h5py") as file:
            return _read_profile(file, valid_time, location, precision, species)
    except MissingCapability:
        raise
    except (ValueError, OverflowError) as exc:
        raise InconsistentProduct(f"CAMS EGG4 pressure-level file {source}: {exc}") from exc


def _read_profile[P: Float](
    file: h5netcdf.File,
    valid_time: datetime,
    location: GeographicPoint,
    dtype: np.dtype[P],
    requested: GasSpecies | None,
) -> PressureGasProfile[P]:
    pressure, level, brackets = pressure_level_selection(file, valid_time, location, dtype)
    order = slice(None, None, -1) if pressure[0] < pressure[-1] else slice(None)
    fractions = {
        species: GasFraction(
            sample_pressure_level_field(
                file, name, MASS_FRACTION_UNITS, _validate_tracer, level, brackets, dtype
            )[order],
            "dry_air_mass",
            molar_mass,
        )
        for name, species, molar_mass in _TRACERS
        if name in file.variables and (requested is None or species == requested)
    }
    if not fractions:
        if requested is not None:
            raise MissingCapability(f"no EGG4 profile for {requested}")
        raise MissingCapability("expected CAMS EGG4 co2 or ch4 pressure-level fields")
    return PressureGasProfile(
        pressure[order],
        fractions,
        valid_time=valid_time,
        location=location,
    )


def _validate_tracer(values: FloatArray[Float]) -> None:
    if np.any(~np.isfinite(values) | (values < 0)):
        raise ValueError("CAMS EGG4 tracer mass ratios must be finite and nonnegative")
