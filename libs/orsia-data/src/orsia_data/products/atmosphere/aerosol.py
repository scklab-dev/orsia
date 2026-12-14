"""Read collocated aerosol optical properties from local CAMS forecast GRIB1."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import numpy as np

from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere.grib import (
    ECCODES_LOCK,
    ForecastField,
    grid_extent,
    inspect_grib,
)
from orsia_data.sources.atmosphere import ForecastGrid

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, MaskRC

# GRIB parameter ID, dimensionless ecCodes units and physical bounds.
_PROPERTIES = {
    "aod550": (210207, "~", 0, np.inf),
    "ssa550": (215140, "(0 - 1)", 0, 1),
    "asymmetry550": (215158, "~", -1, 1),
}


@dataclass(frozen=True, eq=False)
class AerosolOpticsField:
    """Dimensionless column optics for one forecast and wavelength.

    All fields and masks are independent writable (latitude, longitude) arrays.
    Physical values use float64 with NaN for absent samples.

    Attributes:
        optical_depth: Total aerosol optical depth of the column.
        single_scattering_albedo: Fraction of extinction due to scattering.
        asymmetry_factor: Mean cosine of the scattering angle.
        valid_time: Instant of validity in UTC.
        wavelength_nm: Common wavelength in nanometres.
        grid: Native row and column coordinates.
        valid: Boolean masks keyed by GRIB short name: aod550, ssa550, asymmetry550.
    """

    optical_depth: FloatDenseMatrix[np.float64]
    single_scattering_albedo: FloatDenseMatrix[np.float64]
    asymmetry_factor: FloatDenseMatrix[np.float64]
    valid_time: datetime
    wavelength_nm: float
    grid: ForecastGrid
    valid: dict[str, MaskRC]


def read_cams_aerosol_optics(
    path: str | Path,
    *,
    valid_time: datetime,
    wavelength_nm: float,
    cycle_time: datetime | None = None,
) -> AerosolOpticsField:
    """Read a CAMS global composition forecast without interpolation.

    Args:
        path: Local file of single-level CAMS GRIB1 forecast messages.
        valid_time: Timezone-aware instant, matched exactly in UTC.
        wavelength_nm: Requested wavelength in nanometres. Only 550 is supported.
        cycle_time: Timezone-aware initialisation, required for overlapping cycles.

    Returns:
        All three fields and their separate validity masks from the same forecast.

    Raises:
        ModuleNotFoundError: The optional grib binding is unavailable.
        RuntimeError: The native ecCodes library cannot be loaded.
        OSError: The local file cannot be opened.
        ValueError: Invalid or ambiguous selection, missing or duplicate fields,
            incompatible grids, unsupported encoding or invalid samples.
    """
    valid, grid, values, masks = read_cams_fields(
        path, valid_time, wavelength_nm, cycle_time, tuple(_PROPERTIES)
    )
    return AerosolOpticsField(
        values["aod550"],
        values["ssa550"],
        values["asymmetry550"],
        valid,
        550,
        grid,
        masks,
    )


def inspect_cams_optics(path: str | Path) -> tuple[ForecastField, ...]:
    """List available column properties in a local CAMS file.

    Args:
        path: Local GRIB1 file.

    Returns:
        Supported optical fields, cycles and grids in message order.

    Raises:
        InconsistentProduct: Invalid message metadata.
        OSError: Unreadable file.
    """
    import eccodes as ec

    def identify(handle: int) -> ForecastField | None:
        name = ec.codes_get_string(handle, "shortName")
        if name not in _PROPERTIES or not _is_forecast(handle):
            return None
        cycle, lead = _forecast_time(handle)
        _check_parameter(handle, name)
        if ec.codes_get_long(handle, "scanningMode") != 0:
            raise ValueError("CAMS requires eastward rows scanned north to south")
        return ForecastField(name, cycle, cycle + lead, *grid_extent(handle), wavelength_nm=550)

    return inspect_grib(path, identify)


def read_cams_fields(
    path: str | Path,
    valid_time: datetime,
    wavelength_nm: float,
    cycle_time: datetime | None,
    names: tuple[str, ...],
) -> tuple[datetime, ForecastGrid, dict[str, FloatDenseMatrix[np.float64]], dict[str, MaskRC]]:
    """Select only the requested CAMS fields on one native grid.

    Args:
        path: Local GRIB1 file.
        valid_time: Exact timezone-aware forecast validity.
        wavelength_nm: Supported wavelength in nm.
        cycle_time: Optional exact timezone-aware cycle.
        names: Required native short names.

    Returns:
        Validity, native grid, selected values and masks.

    Raises:
        ValueError: A time is naive.
        MissingCapability: Requested property, time or wavelength is absent.
        AmbiguousSelection: Duplicate messages or matching cycles.
        InconsistentProduct: Invalid fields or metadata.
        OSError: Unreadable file.
    """
    import eccodes as ec

    if wavelength_nm != 550:
        raise MissingCapability("CAMS aerosol optics supports only 550 nm")
    if valid_time.utcoffset() is None or (
        cycle_time is not None and cycle_time.utcoffset() is None
    ):
        raise ValueError("forecast times must be timezone-aware")
    valid = valid_time.astimezone(UTC)
    selected = cycle_time.astimezone(UTC) if cycle_time is not None else None
    try:
        with Path(path).open("rb") as stream, ECCODES_LOCK:
            return _read_fields(stream, valid, selected, names)
    except MissingCapability, AmbiguousSelection:
        raise
    except (ec.CodesInternalError, OverflowError, ValueError) as exc:
        raise InconsistentProduct(f"invalid CAMS GRIB1 data: {exc}") from exc


def _read_fields(
    stream: BinaryIO, valid: datetime, selected: datetime | None, names: tuple[str, ...]
) -> tuple[datetime, ForecastGrid, dict[str, FloatDenseMatrix[np.float64]], dict[str, MaskRC]]:
    import eccodes as ec

    values: dict[str, FloatDenseMatrix[np.float64]] = {}
    masks: dict[str, MaskRC] = {}
    grid = None
    cycle = None
    signature = None
    while (handle := ec.codes_grib_new_from_file(stream)) is not None:
        try:
            name = ec.codes_get_string(handle, "shortName")
            if name not in names or not _is_forecast(handle):
                continue
            start, lead = _forecast_time(handle)
            if start + lead != valid or (selected is not None and start != selected):
                continue
            if cycle is not None and cycle != start:
                raise AmbiguousSelection("ambiguous CAMS forecast: specify cycle_time")
            cycle = start
            if name in values:
                raise AmbiguousSelection(f"duplicate CAMS field {name}")
            grid_id = ec.codes_get_string(handle, "md5GridSection")
            if grid is None:
                grid = _forecast_grid(handle)
                signature = grid_id
            elif signature != grid_id:
                raise ValueError("CAMS fields have different grids")
            shape = (grid.latitude_deg.size, grid.longitude_deg.size)
            values[name], masks[name] = _decode(handle, name, shape)
        finally:
            ec.codes_release(handle)
    if grid is None or cycle is None:
        raise MissingCapability("no CAMS forecast for requested valid_time and cycle_time")
    if missing := set(names) - values.keys():
        raise MissingCapability(f"missing CAMS field(s) in selected cycle: {sorted(missing)}")
    return valid, grid, values, masks


def _is_forecast(handle: int) -> bool:
    import eccodes as ec

    required = {
        "centre": "ecmf",
        "marsClass": "mc",
        "marsType": "fc",
        "stepType": "instant",
        "typeOfLevel": "surface",
    }
    return ec.codes_get_long(handle, "edition") == 1 and all(
        ec.codes_is_defined(handle, key) and ec.codes_get_string(handle, key) == value
        for key, value in required.items()
    )


def _forecast_time(handle: int) -> tuple[datetime, timedelta]:
    import eccodes as ec

    date = ec.codes_get_string(handle, "dataDate")
    hour = ec.codes_get_long(handle, "dataTime")
    if hour not in (0, 1200) or ec.codes_get_long(handle, "indicatorOfUnitOfTimeRange") != 1:
        raise ValueError("expected a CAMS 00 or 12 UTC cycle and hourly step units")
    cycle = datetime.strptime(date, "%Y%m%d").replace(hour=hour // 100, tzinfo=UTC)
    hours = ec.codes_get_long(handle, "endStep")
    if not 0 <= hours <= 120:
        raise ValueError("invalid CAMS forecast lead time")
    return cycle, timedelta(hours=hours)


def _forecast_grid(handle: int) -> ForecastGrid:
    import eccodes as ec

    if (
        ec.codes_get_string(handle, "gridType") != "regular_ll"
        or ec.codes_get_long(handle, "scanningMode") != 0
    ):
        raise ValueError("CAMS requires eastward rows scanned north to south")
    rows = ec.codes_get_long(handle, "Nj")
    cols = ec.codes_get_long(handle, "Ni")
    if min(rows, cols) < 1 or rows * cols != ec.codes_get_long(handle, "numberOfDataPoints"):
        raise ValueError("invalid CAMS grid dimensions")
    # Preserve scan order across longitude zero rather than sorting distinct coordinates.
    lat = np.asarray(ec.codes_get_array(handle, "latitudes"), dtype=np.float64)[::cols].copy()
    lon = np.asarray(ec.codes_get_array(handle, "longitudes"), dtype=np.float64)[:cols].copy()
    if (
        lat.size != rows
        or lon.size != cols
        or not np.all(np.abs(lat) <= 90)
        or not np.isfinite(lon).all()
    ):
        raise ValueError("invalid CAMS geographic axes")
    return ForecastGrid(lat, lon)


def _check_parameter(handle: int, name: str) -> None:
    import eccodes as ec

    parameter, units, _, _ = _PROPERTIES[name]
    if (
        ec.codes_get_long(handle, "paramId") != parameter
        or ec.codes_get_string(handle, "units") != units
    ):
        raise ValueError(f"unexpected CAMS parameter or units for {name}")


def _decode(
    handle: int, name: str, shape: tuple[int, int]
) -> tuple[FloatDenseMatrix[np.float64], MaskRC]:
    import eccodes as ec

    _check_parameter(handle, name)
    _, _, lower, upper = _PROPERTIES[name]
    values = np.asarray(ec.codes_get_values(handle), dtype=np.float64).reshape(shape)
    if ec.codes_get_long(handle, "bitmapPresent"):
        valid = np.asarray(ec.codes_get_array(handle, "bitmap"), dtype=np.bool_).reshape(shape)
        values[~valid] = np.nan
    else:
        valid = np.ones(shape, dtype=np.bool_)
    if np.any(valid & (~np.isfinite(values) | (values < lower) | (values > upper))):
        raise ValueError(f"invalid physical values in {name}")
    return values, valid
