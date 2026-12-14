"""Read temperature and humidity from local operational forecast GRIB2 messages."""

from datetime import UTC, datetime, timedelta
from math import floor, isclose, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, overload

import numpy as np

from orsia_atmosphere.profile import (
    PressureProfile,
    validate_specific_humidity,
    validate_temperature,
)
from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere.grib import (
    ECCODES_LOCK,
    ForecastField,
    grid_extent,
    inspect_grib,
)
from orsia_foundations.precision import Float, FloatDType, require_float_dtype

if TYPE_CHECKING:
    from orsia_foundations import GeographicPoint

_CENTRES = {"noaa-gfs": 7, "ecmwf-ifs-open-data": 98}
_IFS_MARS_KEYS = {"marsClass": "od", "marsType": "fc"}
_FIELDS: dict[tuple[int, int, int], Literal["t", "q"]] = {(0, 0, 0): "t", (0, 1, 0): "q"}
_STEP_SECONDS = {0: 60, 1: 3600, 2: 86400, 10: 10800, 11: 21600, 12: 43200, 13: 1}


@overload
def sample_forecast_thermodynamic_profile(
    path: str | Path,
    *,
    product: Literal["noaa-gfs", "ecmwf-ifs-open-data"],
    cycle_time: datetime,
    lead_time: timedelta,
    location: GeographicPoint,
) -> PressureProfile[np.float64]: ...
@overload
def sample_forecast_thermodynamic_profile[P: Float](
    path: str | Path,
    *,
    product: Literal["noaa-gfs", "ecmwf-ifs-open-data"],
    cycle_time: datetime,
    lead_time: timedelta,
    location: GeographicPoint,
    dtype: FloatDType[P],
) -> PressureProfile[P]: ...
def sample_forecast_thermodynamic_profile(
    path: str | Path,
    *,
    product: Literal["noaa-gfs", "ecmwf-ifs-open-data"],
    cycle_time: datetime,
    lead_time: timedelta,
    location: GeographicPoint,
    dtype: FloatDType[Float] = np.float64,
) -> PressureProfile[Float]:
    """Sample a deterministic NOAA GFS or ECMWF IFS Open Data forecast offline.

    Args:
        path: Local GRIB2 file or concatenation of complete native GRIB2 messages.
        product: ``noaa-gfs`` for GFS pgrb2.0p25 or ``ecmwf-ifs-open-data`` for IFS
            operational 0.25-degree forecasts. Supply a file from that product.
        cycle_time: Timezone-aware GRIB reference time, converted to UTC.
        lead_time: Exact nonnegative lead from the cycle, in whole seconds.
        location: Requested geographic point.
        dtype: Native float32 or float64 for physical samples and interpolation.
            ecCodes decodes GRIB samples before conversion. The default is float64.

    Returns:
        Temperature (K) and specific humidity (kg/kg moist air) on matching native
        decreasing pressure levels (Pa) at the requested point and valid time.
        The reader interpolates horizontally and retains both the forecast time and
        native vertical grid. It does not infer surface state or altitude.

    Raises:
        MissingCapability: Requested point or forecast is absent.
        AmbiguousSelection: Duplicate forecast fields.
        InconsistentProduct: Invalid fields or metadata.
        ModuleNotFoundError: The ``orsia-data[weather]`` Python binding is unavailable.
        RuntimeError: The native ecCodes library cannot be loaded.
        OSError: The local file cannot be read.
        ValueError: Invalid selection, invalid GRIB data, unsupported grid or fields,
            duplicate/unpaired pressure levels, or missing data in the selected support.
    """
    import eccodes

    if product not in _CENTRES:
        raise ValueError(f"unsupported forecast product {product!r}")
    if cycle_time.utcoffset() is None or cycle_time.microsecond:
        raise ValueError("forecast cycle_time must be timezone-aware with whole seconds")
    if lead_time < timedelta() or lead_time.microseconds:
        raise ValueError("forecast lead_time must be nonnegative with whole seconds")
    precision = np.dtype(dtype)
    require_float_dtype(precision)
    source = Path(path).absolute()
    cycle_utc = cycle_time.astimezone(UTC)
    try:
        with source.open("rb") as stream, ECCODES_LOCK:
            values = _read_slice(
                stream,
                _CENTRES[product],
                cycle_utc,
                lead_time,
                location,
                precision,
            )
        return _pressure_profile(values, precision, cycle_utc + lead_time, location)
    except MissingCapability, AmbiguousSelection:
        raise
    except (eccodes.CodesInternalError, ValueError, OverflowError) as exc:
        raise InconsistentProduct(f"{product} GRIB2 file {source}: {exc}") from exc


def inspect_forecast(
    path: str | Path, product: Literal["noaa-gfs", "ecmwf-ifs-open-data"]
) -> tuple[ForecastField, ...]:
    """List instantaneous temperature and humidity messages in a local forecast.

    Args:
        path: Local GRIB2 file.
        product: Deterministic product whose metadata must match.

    Returns:
        Available fields by cycle, validity, grid and pressure, in file order.

    Raises:
        ValueError: Unsupported forecast product.
        InconsistentProduct: Invalid message metadata.
        OSError: Unreadable file.
    """
    if product not in _CENTRES:
        raise ValueError(f"unsupported forecast product {product!r}")

    def identify(handle: int) -> ForecastField | None:
        field = _field(handle, _CENTRES[product])
        if field is None:
            return None
        cycle, lead = _forecast_time(handle)
        return ForecastField(
            field[0], cycle, cycle + lead, *grid_extent(handle), pressure_pa=field[1]
        )

    return inspect_grib(path, identify)


def _read_slice[P: Float](
    stream: BinaryIO,
    centre: int,
    cycle: datetime,
    lead: timedelta,
    location: GeographicPoint,
    dtype: np.dtype[P],
) -> dict[Literal["t", "q"], dict[float, P]]:
    import eccodes as ec

    values: dict[Literal["t", "q"], dict[float, P]] = {"t": {}, "q": {}}
    grid = None
    lat: tuple[tuple[int, float], ...] = ()
    lon: tuple[tuple[int, float], ...] = ()
    ni = 0
    while (handle := ec.codes_grib_new_from_file(stream)) is not None:
        try:
            field = _field(handle, centre)
            if field is None or _forecast_time(handle) != (cycle, lead):
                continue
            signature = ec.codes_get_string(handle, "md5GridSection")
            if grid is None:
                ni, lat, lon = _horizontal_support(handle, location)
                grid = signature
            elif grid != signature:
                raise ValueError("selected forecast fields have different GRIB grids")
            key, pressure_pa = field
            if pressure_pa in values[key]:
                raise AmbiguousSelection(f"duplicate {key} at {pressure_pa:g} Pa")
            values[key][pressure_pa] = _sample(handle, key, ni, lat, lon, dtype)
        finally:
            ec.codes_release(handle)
    return values


def _field(handle: int, centre: int) -> tuple[Literal["t", "q"], float] | None:
    import eccodes as ec

    if ec.codes_get_long(handle, "edition") != 2 or ec.codes_get_long(handle, "centre") != centre:
        return None
    identity = (
        ec.codes_get_long(handle, "discipline"),
        ec.codes_get_long(handle, "parameterCategory"),
        ec.codes_get_long(handle, "parameterNumber"),
    )
    field = _FIELDS.get(identity)
    if field is None or ec.codes_get_long(handle, "typeOfFirstFixedSurface") != 100:
        return None
    if (
        ec.codes_get_long(handle, "productDefinitionTemplateNumber") != 0
        or ec.codes_get_long(handle, "typeOfSecondFixedSurface") != 255
    ):
        return None
    if centre == _CENTRES["ecmwf-ifs-open-data"] and not all(
        ec.codes_is_defined(handle, key) and ec.codes_get_string(handle, key) == value
        for key, value in _IFS_MARS_KEYS.items()
    ):
        return None
    if ec.codes_get_string(handle, "units") != ("K" if field == "t" else "kg kg**-1"):
        raise ValueError(f"unsupported units for forecast field {field}")
    scale = ec.codes_get_long(handle, "scaleFactorOfFirstFixedSurface")
    value = ec.codes_get_long(handle, "scaledValueOfFirstFixedSurface")
    if not -127 <= scale <= 127 or not 0 < value < 2**32 - 1:
        raise ValueError("invalid GRIB isobaric level")
    return field, value * 10.0**-scale


def _forecast_time(handle: int) -> tuple[datetime, timedelta]:
    import eccodes as ec

    date = ec.codes_get_long(handle, "dataDate")
    time = ec.codes_get_long(handle, "dataTime")
    cycle = datetime(
        date // 10000,
        date // 100 % 100,
        date % 100,
        time // 100,
        time % 100,
        ec.codes_get_long(handle, "second"),
        tzinfo=UTC,
    )
    seconds = _STEP_SECONDS.get(ec.codes_get_long(handle, "indicatorOfUnitOfTimeRange"))
    if seconds is None:
        raise ValueError("unsupported GRIB forecast time unit")
    lead = timedelta(seconds=seconds * ec.codes_get_long(handle, "forecastTime"))
    if lead < timedelta():
        raise ValueError("negative forecast lead")
    return cycle, lead


def _horizontal_support(
    handle: int, location: GeographicPoint
) -> tuple[int, tuple[tuple[int, float], ...], tuple[tuple[int, float], ...]]:
    import eccodes as ec

    if ec.codes_get_string(handle, "gridType") != "regular_ll":
        raise ValueError("forecast requires a regular latitude-longitude grid")
    scanning = ec.codes_get_long(handle, "scanningMode")
    if scanning & 63:
        raise ValueError("unsupported forecast scan mode; expected contiguous rows in i")
    ni, nj = (ec.codes_get_long(handle, key) for key in ("Ni", "Nj"))
    if ni < 1 or nj < 1 or ni * nj != ec.codes_get_long(handle, "numberOfDataPoints"):
        raise ValueError("invalid forecast grid dimensions")
    lat0, lon0, di, dj = (
        ec.codes_get_double(handle, key)
        for key in (
            "latitudeOfFirstGridPointInDegrees",
            "longitudeOfFirstGridPointInDegrees",
            "iDirectionIncrementInDegrees",
            "jDirectionIncrementInDegrees",
        )
    )
    lat = _regular_axis(location.latitude_deg, lat0, dj if scanning & 64 else -dj, nj, "latitude")
    lon = _regular_axis(
        location.longitude_deg, lon0, -di if scanning & 128 else di, ni, "longitude"
    )
    return ni, lat, lon


def _regular_axis(
    point: float, first: float, step: float, count: int, axis: str
) -> tuple[tuple[int, float], ...]:
    # Support entries contain the native index and weight.
    if not isfinite(first) or not isfinite(step) or (count > 1 and step == 0):
        raise ValueError(f"invalid forecast {axis} grid")
    if axis == "longitude":
        sign = -1 if step < 0 else 1
        point = first + sign * ((point - first) * sign % 360)
    if count == 1:
        if point != first:
            raise MissingCapability(f"forecast {axis} selection is outside file coverage")
        return ((0, 1.0),)
    periodic = axis == "longitude" and isclose(abs(step) * count, 360, abs_tol=1e-8)
    fractional = (point - first) / step
    nearest = round(fractional)
    # Absorb floating-point roundoff when a decimal coordinate equals a native point.
    if isclose(point, first + nearest * step, rel_tol=0, abs_tol=1e-10):
        if periodic:
            nearest %= count
        if 0 <= nearest < count:
            return ((nearest, 1.0),)
    if not periodic and not 0 <= fractional <= count - 1:
        raise MissingCapability(f"forecast {axis} selection is outside file coverage")
    left = floor(fractional)
    weight = fractional - left
    right = (left + 1) % count
    return ((left, 1 - weight), (right, weight))


def _sample[P: Float](
    handle: int,
    field: Literal["t", "q"],
    ni: int,
    lat: tuple[tuple[int, float], ...],
    lon: tuple[tuple[int, float], ...],
    dtype: np.dtype[P],
) -> P:
    import eccodes as ec

    indices = [j * ni + i for j, _ in lat for i, _ in lon]
    raw = np.asarray(ec.codes_get_double_elements(handle, "values", indices), dtype=np.float64)
    if np.any(raw == ec.codes_get_double(handle, "missingValue")):
        raise ValueError(f"{field} contains a missing sample in the selected support")
    with np.errstate(over="ignore"):
        values = raw.astype(dtype)
    (validate_temperature if field == "t" else validate_specific_humidity)(values)
    wy = np.array([weight for _, weight in lat], dtype=dtype)
    wx = np.array([weight for _, weight in lon], dtype=dtype)
    return values @ (wy[:, None] * wx[None, :]).ravel()


def _pressure_profile[P: Float](
    values: dict[Literal["t", "q"], dict[float, P]],
    dtype: np.dtype[P],
    valid_time: datetime,
    location: GeographicPoint,
) -> PressureProfile[P]:
    t, q = values["t"], values["q"]
    if not t and not q:
        raise MissingCapability(
            "no paired temperature and specific humidity for the requested forecast"
        )
    if t.keys() != q.keys():
        missing_t = sorted(q.keys() - t.keys(), reverse=True)
        missing_q = sorted(t.keys() - q.keys(), reverse=True)
        raise ValueError(
            "unpaired pressure levels in Pa: "
            f"missing temperature at {missing_t}, specific humidity at {missing_q}"
        )
    pressures = sorted(t, reverse=True)
    return PressureProfile(
        np.array(pressures, dtype=dtype),
        np.array([t[p] for p in pressures], dtype=dtype),
        np.array([q[p] for p in pressures], dtype=dtype),
        valid_time=valid_time,
        location=location,
    )
