"""Inspect native GRIB slices and serialize access to ecCodes."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock

from orsia_data.errors import InconsistentProduct

ECCODES_LOCK = Lock()


@dataclass(frozen=True)
class ForecastField:
    """One supported native message, before decoding its samples.

    Attributes:
        name: Temperature (t), specific humidity (q) or CAMS optical short name.
        cycle_time: UTC forecast origin.
        valid_time: UTC forecast validity.
        latitude_deg: First and last row in degrees north, in scan order.
        longitude_deg: First and last column in degrees east, in scan order.
        grid_id: Native grid section digest for testing collocation.
        pressure_pa: Isobaric level in Pa, absent for column properties.
        wavelength_nm: Optical wavelength in nm, absent for pressure levels.
    """

    name: str
    cycle_time: datetime
    valid_time: datetime
    latitude_deg: tuple[float, float]
    longitude_deg: tuple[float, float]
    grid_id: str
    pressure_pa: float | None = None
    wavelength_nm: float | None = None


def inspect_grib(
    path: str | Path, identify: Callable[[int], ForecastField | None]
) -> tuple[ForecastField, ...]:
    """Inspect a local file without unpacking the forecast values.

    Args:
        path: Local GRIB file.
        identify: Product-specific metadata decoder for a borrowed ecCodes handle.

    Returns:
        Supported fields in message order, including duplicates.

    Raises:
        InconsistentProduct: A supported message has invalid metadata.
        OSError: The local file cannot be opened.
    """
    import eccodes as ec

    fields = []
    try:
        with Path(path).open("rb") as stream, ECCODES_LOCK:
            while (handle := ec.codes_grib_new_from_file(stream)) is not None:
                try:
                    if (field := identify(handle)) is not None:
                        fields.append(field)
                finally:
                    ec.codes_release(handle)
    except (ec.CodesInternalError, ValueError, OverflowError) as exc:
        raise InconsistentProduct(f"{path}: {exc}") from exc
    return tuple(fields)


def grid_extent(handle: int) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Identify a regular grid from a borrowed ecCodes handle.

    Args:
        handle: Message on a regular geographic grid.

    Returns:
        Latitude and longitude endpoints in degrees and grid section digest.

    Raises:
        ValueError: Grid layout or dimensions are unsupported.
    """
    import eccodes as ec

    if (
        ec.codes_get_string(handle, "gridType") != "regular_ll"
        or ec.codes_get_long(handle, "scanningMode") & 63
    ):
        raise ValueError("expected regular latitude-longitude grid in contiguous rows")
    ni, nj = (ec.codes_get_long(handle, key) for key in ("Ni", "Nj"))
    if min(ni, nj) < 1 or ni * nj != ec.codes_get_long(handle, "numberOfDataPoints"):
        raise ValueError("invalid forecast grid dimensions")
    return (
        (
            ec.codes_get_double(handle, "latitudeOfFirstGridPointInDegrees"),
            ec.codes_get_double(handle, "latitudeOfLastGridPointInDegrees"),
        ),
        (
            ec.codes_get_double(handle, "longitudeOfFirstGridPointInDegrees"),
            ec.codes_get_double(handle, "longitudeOfLastGridPointInDegrees"),
        ),
        ec.codes_get_string(handle, "md5GridSection"),
    )
