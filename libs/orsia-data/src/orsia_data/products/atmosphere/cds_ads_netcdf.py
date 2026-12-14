"""Sample local CDS and ADS NetCDF4 variables on rectilinear grids."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import ulp
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_foundations import GeographicPoint
from orsia_foundations.precision import Float, FloatArray

if TYPE_CHECKING:
    import h5netcdf


_SECONDS_PER_UNIT = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}
_PRESSURE_UNITS = {"pa": 1, "hpa": 100, "millibars": 100, "mbar": 100}
# NetCDF default fill values, used if the variable has no explicit _FillValue.
_DEFAULT_FILL = {
    "i1": -127,
    "i2": -32767,
    "i4": -2147483647,
    "i8": -9223372036854775806,
    "u1": 255,
    "u2": 65535,
    "u4": 4294967295,
    "u8": 18446744073709551614,
    "f4": 9.969209968386869e36,
    "f8": 9.969209968386869e36,
}


MASS_FRACTION_UNITS = {"kg kg**-1": 1, "kg kg-1": 1, "kg/kg": 1, "1": 1}


SURFACE_UNITS = {"sp": {"pa": 1}, "z": {"m**2 s**-2": 1, "m2 s-2": 1}}


@dataclass(frozen=True)
class ReanalysisInventory:
    """Supported variables on a common native grid, in file order.

    Attributes:
        available: Recognized variable names with compatible units and axes.
        missing: Supported names absent from the file.
        times: Native UTC validity times.
        latitude_deg: Degrees north.
        longitude_deg: Degrees east.
        pressure_pa: Pressure knots in Pa, empty for surface fields.
    """

    available: tuple[str, ...]
    missing: tuple[str, ...]
    times: tuple[datetime, ...]
    latitude_deg: tuple[float, ...]
    longitude_deg: tuple[float, ...]
    pressure_pa: tuple[float, ...]


def inspect_reanalysis(
    path: str | Path, fields: dict[str, dict[str, int]], *, surface: bool = False
) -> ReanalysisInventory:
    """Check the local axes and supported variables without reading data arrays.

    Args:
        path: Local NetCDF4 file.
        fields: Supported native names and unit factors.
        surface: Expect single-level fields without a pressure axis.

    Returns:
        Native grid, recognized fields and absent fields.

    Raises:
        ValueError: Invalid pressure levels.
        InconsistentProduct: Incompatible metadata.
        OSError: Unreadable file.
    """
    import h5netcdf

    try:
        with h5netcdf.File(path, "r", backend="h5py") as file:
            time, origin, seconds, times, lat, lon = _point_axes(file)
            dims: tuple[str, ...] = (time, "latitude", "longitude")
            pressure: tuple[float, ...] = ()
            if not surface:
                level = _axis_name(file, "pressure_level", "level")
                var = _variable(file, level)
                dims = (*dims, level)
                pressure = tuple(
                    float(x)
                    for x in _axis(var, level, np.dtype(np.float64))
                    * _unit_factor(var, _PRESSURE_UNITS)
                )
                if min(pressure) <= 0:
                    raise ValueError("expected positive pressure levels")
            available = tuple(name for name in fields if name in file.variables)
            for name in available:
                _field_metadata(file, name, dims, fields[name])
            return ReanalysisInventory(
                available,
                tuple(name for name in fields if name not in available),
                tuple(origin + timedelta(seconds=float(x) * seconds) for x in times),
                tuple(map(float, lat)),
                tuple(map(float, lon)),
                pressure,
            )
    except (ValueError, OverflowError) as exc:
        raise InconsistentProduct(f"{path}: {exc}") from exc


def pressure_level_selection[P: Float](
    file: h5netcdf.File,
    valid_time: datetime,
    location: GeographicPoint,
    dtype: np.dtype[P],
) -> tuple[
    FloatArray[P],
    str,
    dict[str, tuple[slice, NDArray[np.float64]]],
]:
    """Select support and native pressures for CDS/ADS point sampling.

    Args:
        file: Open local NetCDF4 product with time, level, latitude and longitude axes.
        valid_time: Requested UTC time.
        location: Requested geographic point.
        dtype: Precision for the physical pressure samples.

    Returns:
        Native pressures in Pa in file order, the pressure dimension name, interpolation
        slices and weights.

    Raises:
        ValueError: The coordinates are invalid or do not bracket the point.
    """
    level_name = _axis_name(file, "pressure_level", "level")
    levels = _variable(file, level_name)
    pressures = _axis(levels, level_name, dtype) * _unit_factor(levels, _PRESSURE_UNITS)
    return (pressures, level_name, point_selection(file, valid_time, location))


def point_selection(
    file: h5netcdf.File, valid_time: datetime, location: GeographicPoint
) -> dict[str, tuple[slice, NDArray[np.float64]]]:
    """Choose native time and horizontal support for rectilinear point sampling.

    Args:
        file: Open local product with time, latitude and longitude axes.
        valid_time: Requested UTC time.
        location: Requested geographic point.

    Returns:
        Interpolation slices and weights in time, latitude and longitude order.

    Raises:
        ValueError: Coordinates are invalid or do not bracket the point.
    """
    time_name, origin, seconds_per_unit, times, latitudes, longitudes = _point_axes(file)
    longitude_deg = _native_longitude(longitudes, location.longitude_deg)
    time_coordinate = (valid_time - origin).total_seconds() / seconds_per_unit
    return {
        time_name: _bracket(times, time_coordinate, time_name),
        "latitude": _bracket(latitudes, location.latitude_deg, "latitude"),
        "longitude": _bracket(longitudes, longitude_deg, "longitude"),
    }


def _point_axes(
    file: h5netcdf.File,
) -> tuple[str, datetime, int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    time_name = _axis_name(file, "valid_time", "time")
    time_var = _variable(file, time_name)
    origin, seconds_per_unit = _time_reference(time_var)
    times = _axis(time_var, time_name, np.dtype(np.float64))
    latitudes = _geographic_axis(file, "latitude", "degrees_north", -90, 90)
    longitudes = _geographic_axis(file, "longitude", "degrees_east", -180, 360)
    if abs(longitudes[-1] - longitudes[0]) > 360:
        raise ValueError("longitude axis spans more than 360 degrees")
    return time_name, origin, seconds_per_unit, times, latitudes, longitudes


def _variable(file: h5netcdf.File, name: str) -> h5netcdf.Variable:
    if name not in file.variables:
        raise MissingCapability(f"missing required variable {name!r}")
    return file.variables[name]


def _axis_name(file: h5netcdf.File, current: str, legacy: str) -> str:
    names = [name for name in (current, legacy) if name in file.variables]
    if len(names) != 1:
        raise ValueError(f"expected exactly one coordinate named {current!r} or {legacy!r}")
    return names[0]


def _axis[P: Float](var: h5netcdf.Variable, name: str, dtype: np.dtype[P]) -> FloatArray[P]:
    if var.dimensions != (name,) or not var.shape[0]:
        raise ValueError(f"{name} must be a nonempty, one-dimensional coordinate")
    values = _decoded(var, (slice(None),), dtype)
    steps = np.diff(values)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError(f"{name} must be strictly monotonic")
    return values


def _geographic_axis(
    file: h5netcdf.File, name: str, units: str, minimum: float, maximum: float
) -> NDArray[np.float64]:
    var = _variable(file, name)
    _unit_factor(var, {units: 1})
    values = _axis(var, name, np.dtype(np.float64))
    if np.any((values < minimum) | (values > maximum)):
        raise ValueError(f"{name} coordinate must be in [{minimum:g}, {maximum:g}] degrees")
    return values


def _time_reference(var: h5netcdf.Variable) -> tuple[datetime, int]:
    units = _text(var.attrs.get("units"))
    calendar = _text(var.attrs.get("calendar", "standard"))
    if calendar not in {"standard", "gregorian", "proleptic_gregorian"}:
        raise ValueError(f"unsupported calendar for {var.name}: {calendar!r}")
    unit, _, reference = units.partition(" since ")
    if unit not in _SECONDS_PER_UNIT or not reference:
        raise ValueError(f"unsupported units for {var.name}: {units!r}")
    try:
        origin = datetime.fromisoformat(reference)
    except ValueError as exc:
        raise ValueError(f"invalid reference time for {var.name}: {reference!r}") from exc
    if origin.tzinfo is None:
        origin = origin.replace(tzinfo=UTC)
    return origin.astimezone(UTC), _SECONDS_PER_UNIT[unit]


def _native_longitude(axis: NDArray[np.float64], point: float) -> float:
    ordered = axis if axis[0] <= axis[-1] else axis[::-1]
    if ordered[0] <= point <= ordered[-1]:
        return point
    for candidate in (point - 360, point + 360):
        # Changing convention can round an exact decimal knot away from its native value.
        right = int(np.searchsorted(ordered, candidate))
        neighbours = ordered[max(0, right - 1) : right + 1]
        knot = min(neighbours, key=lambda value: abs(candidate - value))
        if abs(candidate - knot) <= ulp(360.0):
            return float(knot)
        if ordered[0] <= candidate <= ordered[-1]:
            return candidate
    return point  # _bracket reports the coverage error with the original longitude.


def _bracket(
    axis: NDArray[np.float64], point: float, name: str
) -> tuple[slice, NDArray[np.float64]]:
    direction = -1 if axis[0] > axis[-1] else 1
    ordered = axis * direction
    location = point * direction
    if not ordered[0] <= location <= ordered[-1]:
        raise MissingCapability(f"{name} selection {point:g} is outside file coverage")
    right = int(np.searchsorted(ordered, location))
    if ordered[right] == location:
        return slice(right, right + 1), np.array([1.0], dtype=axis.dtype)
    left = right - 1
    ratio = (location - ordered[left]) / (ordered[right] - ordered[left])
    return slice(left, right + 1), np.array([1 - ratio, ratio], dtype=axis.dtype)


def sample_pressure_level_field[P: Float](
    file: h5netcdf.File,
    name: str,
    units: dict[str, int],
    validate: Callable[[FloatArray[P]], None],
    level_name: str,
    brackets: dict[str, tuple[slice, NDArray[np.float64]]],
    dtype: np.dtype[P],
) -> FloatArray[P]:
    """Decode and linearly sample a field at every native pressure in file order.

    Args:
        file: Open NetCDF4 product.
        name: Variable name in the file.
        units: Accepted case-insensitive units and their conversion factors.
        validate: Check physical values on the selected support before interpolation.
        level_name: Native pressure dimension name.
        brackets: Time and horizontal slices and weights in that axis order.
        dtype: Precision for decoded values, weights and accumulation.

    Returns:
        Sampled values at native pressures in file order.

    Raises:
        ValueError: The field layout, units, or selected samples are invalid.
    """
    ordered = _field_support(file, name, units, validate, brackets, (level_name,), dtype)
    wt, wy, wx = (weights.astype(dtype, copy=False) for _, weights in brackets.values())
    return np.einsum("i,j,k,ijkp->p", wt, wy, wx, ordered)


def sample_surface_field[P: Float](
    file: h5netcdf.File,
    name: str,
    units: dict[str, int],
    validate: Callable[[FloatArray[P]], None],
    brackets: dict[str, tuple[slice, NDArray[np.float64]]],
    dtype: np.dtype[P],
) -> P:
    """Decode and linearly sample one single-level field at a point.

    Args:
        file: Open NetCDF4 product.
        name: Variable name in the file.
        units: Accepted case-insensitive units and their conversion factors.
        validate: Check physical values on the selected support before interpolation.
        brackets: Time and horizontal slices and weights in that axis order.
        dtype: Precision for decoded values, weights and accumulation.

    Returns:
        Interpolated scalar in the units declared by the conversion factors.

    Raises:
        ValueError: Field layout, units or selected samples are invalid.
    """
    ordered = _field_support(file, name, units, validate, brackets, (), dtype)
    wt, wy, wx = (weights.astype(dtype, copy=False) for _, weights in brackets.values())
    return np.einsum("i,j,k,ijk->", wt, wy, wx, ordered)


def _field_metadata(
    file: h5netcdf.File, name: str, dimensions: tuple[str, ...], units: dict[str, int]
) -> tuple[h5netcdf.Variable, int]:
    var = _variable(file, name)
    if len(var.dimensions) != len(dimensions) or set(var.dimensions) != set(dimensions):
        raise ValueError(f"{name} must have exactly the dimensions {dimensions}")
    return var, _unit_factor(var, units)


def _field_support[P: Float](
    file: h5netcdf.File,
    name: str,
    units: dict[str, int],
    validate: Callable[[FloatArray[P]], None],
    brackets: dict[str, tuple[slice, NDArray[np.float64]]],
    trailing_dimensions: tuple[str, ...],
    dtype: np.dtype[P],
) -> FloatArray[P]:
    dimensions = (*brackets, *trailing_dimensions)
    var, factor = _field_metadata(file, name, dimensions, units)
    selection = tuple(brackets[d][0] if d in brackets else slice(None) for d in var.dimensions)
    values = _decoded(var, selection, dtype) * factor
    validate(values)
    return values.transpose(tuple(var.dimensions.index(d) for d in dimensions))


def _decoded[P: Float](
    var: h5netcdf.Variable, selection: tuple[slice, ...], dtype: np.dtype[P]
) -> FloatArray[P]:
    raw = np.asarray(var[selection])
    dtype_key = raw.dtype.kind + str(raw.dtype.itemsize)
    if dtype_key not in _DEFAULT_FILL or _text(var.attrs.get("_Unsigned")).lower() == "true":
        raise ValueError(f"{var.name} has unsupported numeric storage")
    fill = np.asarray(_DEFAULT_FILL[dtype_key], dtype=raw.dtype)
    if not np.all(np.isfinite(raw)) or np.any(np.isin(raw, var.attrs.get("_FillValue", fill))):
        raise ValueError(f"{var.name} has missing or nonfinite samples")
    if "missing_value" in var.attrs and np.any(np.isin(raw, var.attrs["missing_value"])):
        raise ValueError(f"{var.name} has missing samples")
    _check_valid_range(var, raw)
    scale = _packing_number(var, "scale_factor", 1.0)
    offset = _packing_number(var, "add_offset", 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        decoded = raw.astype(dtype)
        decoded *= scale
        decoded += offset
    if not np.all(np.isfinite(decoded)):
        raise ValueError(f"{var.name} has nonfinite decoded samples")
    return decoded


def _check_valid_range(
    var: h5netcdf.Variable, raw: np.ndarray[tuple[int, ...], np.dtype[np.generic]]
) -> None:
    for attr, count in (("valid_range", 2), ("valid_min", 1), ("valid_max", 1)):
        if attr not in var.attrs:
            continue
        bounds = np.asarray(var.attrs[attr]).ravel()
        if (
            bounds.size != count
            or bounds.dtype.kind not in "iuf"
            or not np.all(np.isfinite(bounds))
        ):
            raise ValueError(f"{var.name} has invalid {attr} metadata")
        if (attr != "valid_max" and np.any(raw < bounds[0])) or (
            attr != "valid_min" and np.any(raw > bounds[-1])
        ):
            raise ValueError(f"{var.name} has samples outside {attr}")


def _packing_number(var: h5netcdf.Variable, attr: str, default: float) -> float:
    if attr not in var.attrs:
        return default
    number = np.asarray(var.attrs[attr])
    if number.size != 1 or number.dtype.kind not in "iuf" or not np.all(np.isfinite(number)):
        raise ValueError(f"{var.name} has invalid {attr} metadata")
    return float(number.item())


def _unit_factor(var: h5netcdf.Variable, units: dict[str, int]) -> int:
    unit = _text(var.attrs.get("units"))
    key = unit.lower()
    if key not in units:
        raise ValueError(f"unsupported or missing units for {var.name}: {unit!r}")
    return units[key]


def _text(attribute: object) -> str:
    if isinstance(attribute, bytes):
        return attribute.decode("utf-8").strip()
    if isinstance(attribute, str):
        return attribute.strip()
    return ""
