"""Read supported Climate Data Store ERA5 pressure-level and single-level NetCDF4 files offline."""

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from orsia_atmosphere.profile import (
    PressureProfile,
    sample_time_utc,
    validate_specific_humidity,
    validate_temperature,
)
from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere.cds_ads_netcdf import (
    MASS_FRACTION_UNITS,
    SURFACE_UNITS,
    point_selection,
    pressure_level_selection,
    sample_pressure_level_field,
    sample_surface_field,
)
from orsia_foundations.precision import Float, FloatArray, FloatDType, require_float_dtype

if TYPE_CHECKING:
    import h5netcdf

    from orsia_foundations import GeographicPoint


@overload
def sample_era5_thermodynamic_profile(
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
) -> PressureProfile[np.float64]: ...
@overload
def sample_era5_thermodynamic_profile[P: Float](
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    dtype: FloatDType[P],
) -> PressureProfile[P]: ...
def sample_era5_thermodynamic_profile(
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    dtype: FloatDType[Float] = np.float64,
) -> PressureProfile[Float]:
    """Sample thermodynamics from a local ERA5 pressure-level NetCDF4 file.

    Args:
        path: Local path to a file containing ``t`` and ``q`` on the same rectilinear
            time, pressure, latitude and longitude axes. The read neither writes the file
            nor contacts the provider.
        valid_time: Timezone-aware valid time, converted to UTC.
        location: Requested point. The reader accepts equivalent longitudes
            modulo 360 degrees without interpolating across a seam.
        dtype: Native float32 or float64 for pressure, decoded fields and interpolation.
            The default is float64. Time and geographic support use native coordinates.

    Returns:
        The pressure profile in Pa, K and kg/kg at the requested point.
        Sampling uses linear interpolation on latitude, longitude and time within the
        file's coverage. Each native pressure is retained, in decreasing order.

    Raises:
        MissingCapability: Requested quantity or interpolation support is absent.
        InconsistentProduct: Incompatible metadata or invalid samples.
        OSError: The local file cannot be opened as HDF5/NetCDF4 or read.
        ValueError: Invalid selection, unsupported schema or units, or missing or invalid
            values in the selected support. No missing samples are filled or extrapolated.
    """
    import h5netcdf

    precision = np.dtype(dtype)
    require_float_dtype(precision)
    valid_time = sample_time_utc(valid_time)
    source = Path(path).absolute()
    try:
        with h5netcdf.File(source, "r", backend="h5py") as file:
            return _sample_profile(file, valid_time, location, precision)
    except MissingCapability:
        raise
    except (ValueError, OverflowError) as exc:
        raise InconsistentProduct(f"ERA5 pressure-level file {source}: {exc}") from exc


@overload
def sample_era5_surface_fields(
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    fields: tuple[Literal["sp", "z"], ...] = ("sp",),
) -> dict[str, float]: ...
@overload
def sample_era5_surface_fields[P: Float](
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    fields: tuple[Literal["sp", "z"], ...] = ("sp",),
    dtype: FloatDType[P],
) -> dict[str, P]: ...
def sample_era5_surface_fields(
    path: str | Path,
    *,
    valid_time: datetime,
    location: GeographicPoint,
    fields: tuple[Literal["sp", "z"], ...] = ("sp",),
    dtype: FloatDType[Float] | None = None,
) -> dict[str, float] | dict[str, Float]:
    """Sample the ERA5 surface pressure and geopotential needed to anchor a column.

    Args:
        path: Local ERA5 single-level NetCDF4 file containing the selected variables.
        valid_time: Timezone-aware valid time, converted to UTC.
        location: Requested point. The reader does not interpolate across a seam.
        fields: Distinct requested native field names: ``sp`` for surface pressure (Pa)
            and ``z`` for surface geopotential (m²/s²). Defaults to pressure only.
        dtype: When supplied, native float32 or float64 for interpolation and output.
            The default uses float64 arithmetic and returns Python floats.

    Returns:
        Field values in SI units, keyed by native name.
        Geopotential remains in native physical units; the caller chooses any height
        conversion and supplies surface thermodynamics separately when needed.

    Raises:
        MissingCapability: Requested quantity or interpolation support is absent.
        InconsistentProduct: Incompatible metadata or invalid samples.
        OSError: The local NetCDF4 file cannot be opened or read.
        ValueError: Selection, layout, units, or selected samples are invalid.
    """
    import h5netcdf

    units = SURFACE_UNITS
    if not fields or len(set(fields)) != len(fields) or any(f not in units for f in fields):
        raise ValueError("select distinct ERA5 surface fields sp and/or z")
    valid_time = sample_time_utc(valid_time)
    source = Path(path).absolute()
    try:
        with h5netcdf.File(source, "r", backend="h5py") as file:
            brackets = point_selection(file, valid_time, location)
            precision = np.dtype(np.float64 if dtype is None else dtype)
            require_float_dtype(precision)
            values: dict[str, Float] = {
                name: sample_surface_field(
                    file,
                    name,
                    units[name],
                    _validate_pressure if name == "sp" else _noop,
                    brackets,
                    precision,
                )
                for name in fields
            }
    except MissingCapability:
        raise
    except (ValueError, OverflowError) as exc:
        raise InconsistentProduct(f"ERA5 single-level file {source}: {exc}") from exc
    if dtype is None:
        return {name: float(value) for name, value in values.items()}
    return values


def _validate_pressure(values: FloatArray[Float]) -> None:
    if np.any(values <= 0):
        raise ValueError("surface pressure must be positive")


def _noop(_values: FloatArray[Float]) -> None:
    # Geopotential is signed; the shared decoder already checks finiteness.
    pass


def _sample_profile[P: Float](
    file: h5netcdf.File,
    valid_time: datetime,
    location: GeographicPoint,
    dtype: np.dtype[P],
) -> PressureProfile[P]:
    pressures, level_name, brackets = pressure_level_selection(file, valid_time, location, dtype)
    temperature = sample_pressure_level_field(
        file, "t", {"k": 1}, validate_temperature, level_name, brackets, dtype
    )
    humidity = sample_pressure_level_field(
        file,
        "q",
        MASS_FRACTION_UNITS,
        validate_specific_humidity,
        level_name,
        brackets,
        dtype,
    )
    order = slice(None, None, -1) if pressures[0] < pressures[-1] else slice(None)
    return PressureProfile(
        pressures[order],
        temperature[order],
        humidity[order],
        valid_time=valid_time,
        location=location,
    )
