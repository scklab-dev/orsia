"""Select native solar spectral irradiance samples from a local LISIRD CSV."""

from __future__ import annotations

import csv
from math import isfinite
from pathlib import Path
from typing import overload

import numpy as np

from orsia_data.errors import InconsistentProduct
from orsia_data.sources.solar import SolarSamples
from orsia_foundations.precision import Float, FloatDType, require_float_dtype
from orsia_radiative.irradiance import SolarIrradianceSpectrum

_WAVELENGTH = "wavelength (nm)"
_IRRADIANCE = "irradiance (W/m^2/nm)"
_UNCERTAINTY = "uncertainty (W/m^2/nm)"
_BANDWIDTH = "bandwidth (nm)"


def open_lisird(
    path: Path, *, reference_distance_au: float | None = None
) -> SolarSamples[np.float64]:
    """Inspect a local LISIRD CSV and retain its float64 samples.

    Args:
        path: Local CSV in the schema of ``read_lisird_solar_irradiance_spectrum``.
        reference_distance_au: Distance confirmed externally, absent from the CSV schema.

    Returns:
        A source exposing its full support and missing optional information.

    Raises:
        OSError: Local read failed.
        InconsistentProduct: Invalid CSV or spectral samples.
        ValueError: Invalid reference distance.
    """
    path = path.resolve()
    return SolarSamples(read_lisird_solar_irradiance_spectrum(path), reference_distance_au)


@overload
def read_lisird_solar_irradiance_spectrum(path: Path) -> SolarIrradianceSpectrum[np.float64]: ...
@overload
def read_lisird_solar_irradiance_spectrum[P: Float](
    path: Path, *, dtype: FloatDType[P]
) -> SolarIrradianceSpectrum[P]: ...
def read_lisird_solar_irradiance_spectrum(
    path: Path,
    *,
    dtype: FloatDType[Float] = np.float64,
) -> SolarIrradianceSpectrum[Float]:
    """Read a local CSV; never download or infer missing values.

    The supported schemas are exactly the native two-column table, that table
    plus uncertainty, or that table plus uncertainty and bandwidth. Comment
    lines beginning with ``#`` and empty rows are ignored.

    Args:
        path: Local UTF-8 CSV with wavelength in nm and irradiance in W/m2/nm,
            optionally followed by uncertainty and bandwidth columns.
        dtype: Native float32 or float64 for all returned columns. The default
            is float64. Spectral ordering is checked in the requested precision.

    Returns:
        Spectrum of ordered physical wavelength and irradiance samples with
        optional uncertainty in W/m2/nm and bandwidth in nm. The result owns
        writable copies of all arrays.

    Raises:
        ValueError: Invalid dtype.
        InconsistentProduct: Invalid schema, numerical samples or spectral ordering.
        OSError: The local CSV cannot be opened or read.
    """
    precision = np.dtype(dtype)
    require_float_dtype(precision)
    try:
        return _read_csv(path, precision)
    except ValueError as error:
        raise InconsistentProduct(f"{path}: {error}") from error


def _read_csv[P: Float](path: Path, precision: np.dtype[P]) -> SolarIrradianceSpectrum[P]:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = [
                row
                for row in csv.reader(stream, strict=True)
                if row and any(cell.strip() for cell in row) and not row[0].lstrip().startswith("#")
            ]
    except (UnicodeError, csv.Error) as error:
        raise ValueError("could not read solar irradiance CSV") from error
    if not rows:
        raise ValueError("solar irradiance CSV is empty")
    header = tuple(cell.strip() for cell in rows[0])
    allowed = {
        (_WAVELENGTH, _IRRADIANCE),
        (_WAVELENGTH, _IRRADIANCE, _UNCERTAINTY),
        (_WAVELENGTH, _IRRADIANCE, _UNCERTAINTY, _BANDWIDTH),
    }
    if header not in allowed:
        raise ValueError("unsupported solar irradiance CSV columns")
    if len(rows) == 1:
        raise ValueError("solar irradiance CSV contains no data rows")
    if any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("solar irradiance CSV rows do not match the header")
    columns = [[_number(cell, header[index]) for index, cell in enumerate(row)] for row in rows[1:]]
    with np.errstate(over="ignore"):
        values = np.asarray(columns, dtype=precision).T
    return SolarIrradianceSpectrum(
        values[0],
        values[1],
        values[2] if len(header) >= 3 else None,
        values[3] if len(header) == 4 else None,
    )


def _number(value: str, name: str) -> float:
    try:
        parsed = float(value.strip())
    except ValueError as error:
        raise ValueError(f"solar irradiance {name} must contain numbers") from error
    if not isfinite(parsed):
        raise ValueError(f"solar irradiance {name} must contain finite numbers")
    return parsed
