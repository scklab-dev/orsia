"""Select local line lists, molecular tables and native water continuum coefficients."""

import csv
from array import array
from collections.abc import Iterable, Iterator
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.sources.spectroscopy import LineCatalogue, LineRequest, WaterContinuum
from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralGrid
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype
from orsia_spectroscopy.cross_sections import LayerCrossSections
from orsia_spectroscopy.references import (
    PartitionFunctionTable,
    SpectralLineTable,
    WaterContinuumReference,
    validate_line_selection,
)


def open_hitran(
    path: Path,
    *,
    declared: LineRequest,
    require_matching_records: bool = False,
) -> LineCatalogue:
    """Inspect a local HITRAN2004+ table once, independently of later selections.

    Args:
        path: Local fixed-width file.
        declared: Identity and complete source interval, never inferred from line centres.
        require_matching_records: Reject foreign records instead of selecting a subset.

    Returns:
        A catalogue of transitions with the declared identity and coverage.

    Raises:
        InconsistentProduct: Records violate the format or strict subset declaration.
        OSError: Local read failed.
    """
    path = path.resolve()
    table = read_hitran_lines(
        path,
        molecule_id=declared.molecule_id,
        isotopologue_id=declared.isotopologue_id,
        interval_cm1=declared.interval_cm1,
        require_matching_records=require_matching_records,
    )
    return LineCatalogue(table)


def open_mt_ckd(path: Path, *, temperature_range_k: tuple[float, float]) -> WaterContinuum:
    """Inspect a classic-NetCDF native water continuum table.

    Args:
        path: Local MT_CKD ABSCO file.
        temperature_range_k: Inclusive caller-declared valid temperatures in K.

    Returns:
        Validated native support and reference conditions.

    Raises:
        InconsistentProduct: Unsupported format or invalid reference.
        OSError: Local read failed.
    """
    path = path.resolve()
    reference = read_mt_ckd_water_continuum(path, temperature_range_k=temperature_range_k)
    return WaterContinuum(reference)


def read_hitran_lines(
    path: Path,
    *,
    molecule_id: int,
    isotopologue_id: int,
    interval_cm1: tuple[float, float],
    require_matching_records: bool = False,
) -> SpectralLineTable:
    """Select HITRAN2004+ 160-character records into a declared covered database.

    Interval [cm-1] is caller-declared completeness, not inferred from line centres.
    Intensities [cm/molecule] already include isotope abundance. No downloads.

    Args:
        path: Local HITRAN2004+ fixed-width text file.
        molecule_id: Selected positive HITRAN molecule identifier.
        isotopologue_id: Selected local HITRAN isotopologue identifier.
        interval_cm1: Inclusive line-centre coverage interval in cm^-1.
        require_matching_records: Reject foreign identities or centres outside the range,
            for example when checking a provider subset. By default select from a larger file.

    Returns:
        Line database sorted by centre, with the declared identity and coverage;
        an empty covered selection remains a valid database.

    Raises:
        ValueError: Invalid identity or coverage.
        InconsistentProduct: Invalid records or conflict with a strict declaration.
    """
    validate_line_selection(molecule_id, isotopologue_id, interval_cm1)
    try:
        with path.open(encoding="ascii") as stream:
            return _read_lines(
                stream,
                molecule_id,
                isotopologue_id,
                interval_cm1,
                "hitran160",
                "reject",
                strict_interval=interval_cm1 if require_matching_records else None,
            )
    except ValueError as error:
        raise InconsistentProduct(f"{path}: {error}") from error


def read_aer_lines(
    path: Path,
    *,
    molecule_id: int,
    isotopologue_id: int,
    interval_cm1: tuple[float, float],
    coupling: Literal["reject", "ignore"] = "reject",
) -> SpectralLineTable:
    """Select AER/LNFL lines, consuming mandatory negative-IFLAG coefficient rows.

    Default reject disallows selected coupled lines; explicit ignore means an
    independent-line approximation, not full line mixing. UTF-8 '>' headers and
    exact '%%%%%%%%' separators are skipped. Empty covered selections are valid.
    Caller declares interval completeness and retains any processing lineage.

    Args:
        path: Local AER/LNFL line text file.
        molecule_id: Selected positive HITRAN molecule identifier.
        isotopologue_id: Selected local isotopologue identifier.
        interval_cm1: Inclusive caller-declared line-centre coverage in cm^-1.
        coupling: Reject selected coupled lines or explicitly ignore their coupling.

    Returns:
        Line database sorted by centre, including an empty covered selection.

    Raises:
        ValueError: Invalid identity or coverage.
        InconsistentProduct: Invalid records or incompatible coupling policy.
    """
    validate_line_selection(molecule_id, isotopologue_id, interval_cm1)
    try:
        with path.open(encoding="utf-8") as stream:
            return _read_lines(stream, molecule_id, isotopologue_id, interval_cm1, "aer", coupling)
    except ValueError as error:
        raise InconsistentProduct(f"{path}: {error}") from error


def read_mt_ckd_water_continuum(
    path: Path, *, temperature_range_k: tuple[float, float]
) -> WaterContinuumReference:
    """Read AER MT_CKD ABSCO classic NetCDF (CDF-1/CDF-2), with mbar -> Pa.

    Required variables: wavenumbers,self_absco_ref,for_absco_ref,self_texp,
    ref_press,ref_temp. Optional HDF5/NetCDF4 backends are NOT imported; convert
    such files explicitly outside this reader and identify the transformed
    file separately. This reader does not load other MT_CKD continua.

    Args:
        path: Local classic-NetCDF reference file to read.
        temperature_range_k: Inclusive caller-declared valid temperatures in K.

    Returns:
        Water self/foreign ABSCO coefficients and reference conditions with
        independent arrays; reference pressure is converted to pascals.

    Raises:
        InconsistentProduct: Unsupported NetCDF or invalid reference variables.
    """
    try:
        return _read_mt_ckd(path, temperature_range_k)
    except (ValueError, KeyError, TypeError, IndexError, EOFError) as error:
        raise InconsistentProduct(f"{path}: {error}") from error


def _read_mt_ckd(path: Path, temperature_range_k: tuple[float, float]) -> WaterContinuumReference:
    with path.open("rb") as stream:
        if stream.read(4) not in (b"CDF\x01", b"CDF\x02"):
            raise ValueError("MT_CKD reader supports classic NetCDF only, not HDF5/NetCDF4")

    # Importing the reader module must not load SciPy.
    from scipy.io import netcdf_file

    with netcdf_file(path, "r", mmap=False) as dataset:
        try:
            arrays = [
                np.array(dataset.variables[name].data, dtype=np.float64, copy=True)
                for name in ("wavenumbers", "self_absco_ref", "for_absco_ref", "self_texp")
            ]
            pressure = float(np.asarray(dataset.variables["ref_press"].data).item()) * 100
            temperature = float(np.asarray(dataset.variables["ref_temp"].data).item())
        except (KeyError, ValueError) as error:
            raise ValueError("invalid MT_CKD reference variables") from error
    return WaterContinuumReference(
        arrays[0],
        arrays[1],
        arrays[2],
        arrays[3],
        pressure,
        temperature,
        temperature_range_k,
    )


def read_cross_section_table[P: Float](
    path: Path,
    *,
    species: str,
    isotopologue: str | None,
    kind: Literal["cross_section", "continuum_excluding_lines"],
    height_edges_m: FloatArray[P],
) -> LayerCrossSections[P]:
    """Read a normalized, pickle-free NPZ of fixed layer cross sections.

    Required keys carry explicit units: wavenumbers_cm1,temperature_k,
    pressure_pa,cross_sections_m2_per_molecule, with axes (layer, point).
    The caller supplies physical layer interfaces because the preserved NPZ schema
    contains no geometry. File values retain their declared T/p; this reader performs
    no condition interpolation or continuum evaluation. Source and normalization
    records remain caller-owned. The returned record owns the arrays.

    Args:
        path: Local normalized NPZ file containing the declared grids and fields.
        species: Gas identity attached to the returned cross-section field.
        isotopologue: Optional isotopologue identity attached to the field.
        kind: Cross-section or line-excluding continuum classification.
        height_edges_m: Increasing physical interfaces (layer+1,), metres, supplied
            in the same layer order as the file. Their float32 or float64 dtype
            determines the dtype of the returned arrays and grid.

    Returns:
        Layer-specific cross-section field with wavenumbers in cm^-1 and values
        in m^2 per molecule, retaining the supplied geometry.

    Raises:
        ValueError: The supplied dtype, identity or height interfaces are invalid.
        InconsistentProduct: Required arrays or physical field support are invalid.
    """
    require_same_float_dtype(height_edges_m)
    try:
        with np.load(path, allow_pickle=False) as dataset, np.errstate(over="ignore"):
            arrays = [
                np.asarray(dataset[name], dtype=height_edges_m.dtype)
                for name in (
                    "wavenumbers_cm1",
                    "temperature_k",
                    "pressure_pa",
                    "cross_sections_m2_per_molecule",
                )
            ]
        points, temperatures, pressures, cross_sections = arrays
        grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, points)
    except (KeyError, ValueError, TypeError, EOFError) as error:
        raise InconsistentProduct(f"{path}: invalid normalized cross-section arrays") from error
    heights = height_edges_m.copy()
    if (
        heights.ndim != 1
        or heights.size < 2
        or not np.isfinite(heights).all()
        or np.any(np.diff(heights) <= 0)
    ):
        raise ValueError("increasing layer interfaces are required")
    layers = heights.size - 1
    for values, shape, minimum in (
        (temperatures, (layers,), 0),
        (pressures, (layers,), 0),
        (cross_sections, (layers, points.size), 0),
    ):
        if values.shape != shape or not np.isfinite(values).all() or np.any(values < minimum):
            raise InconsistentProduct("invalid cross-section conditions or shape")
    if np.any(temperatures == 0) or np.any(pressures == 0):
        raise InconsistentProduct("zero cross-section temperature or pressure")
    if kind not in ("cross_section", "continuum_excluding_lines") or isotopologue == "":
        raise ValueError("invalid cross-section identity")
    return LayerCrossSections(
        GasSpecies(species),
        isotopologue,
        kind,
        grid,
        temperatures,
        pressures,
        cross_sections,
        heights,
    )


def read_partition_function_table(
    path: Path,
    *,
    molecule_id: int,
    isotopologue_id: int,
) -> PartitionFunctionTable:
    """Read dimensionless Q and temperature knots [K] for one local isotope.

    Columns: molecule_id,isotopologue_id,temperature_k,partition_sum.
    Return independent writable float64 arrays; no interpolation or extrapolation.

    Args:
        path: Existing local partition-function CSV with the declared columns.
        molecule_id: Numeric molecule identifier for rows to select.
        isotopologue_id: Numeric isotope identifier for rows to select.

    Returns:
        Partition table with increasing temperatures in K and dimensionless
        partition sums for the selected molecule/isotopologue.

    Raises:
        MissingCapability: The selected isotope is absent.
        InconsistentProduct: Unsupported header, malformed records or invalid table.
        OSError: The local CSV cannot be read.
    """
    rows: list[tuple[float, float]] = []
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != [
                "molecule_id",
                "isotopologue_id",
                "temperature_k",
                "partition_sum",
            ]:
                raise InconsistentProduct("unsupported partition CSV columns")
            for row in reader:
                if not row:
                    continue
                molecule, isotope, temperature, value = row
                if int(molecule) == molecule_id and int(isotope) == isotopologue_id:
                    rows.append((float(temperature), float(value)))
        if rows:
            knots, sums = np.asarray(rows, dtype=np.float64).T
            return PartitionFunctionTable(molecule_id, isotopologue_id, knots, sums)
    except (ValueError, csv.Error) as error:
        raise InconsistentProduct(f"{path}: {error}") from error
    raise MissingCapability("partition table lacks the requested isotope")


def sample_tips(
    *,
    molecule_id: int,
    isotopologue_id: int,
    temperatures_k: NDArray[np.float64],
    version: int,
) -> tuple[PartitionFunctionTable, float]:
    """Sample an explicit packaged TIPS version and obtain the isotope mass offline.

    Args:
        molecule_id: HITRAN molecule identifier.
        isotopologue_id: Molecule-local HITRAN isotopologue identifier.
        temperatures_k: Positive increasing knots in K, bracketing 296 K.
        version: HAPI TIPS version, for example 2025.

    Returns:
        Dimensionless Q(T) table and isotope mass in kg per molecule. The application
        tracks the selected TIPS and installed HAPI versions.

    Raises:
        ImportError: The optional ``orsia-data[tips]`` extra is unavailable.
        ValueError: The identity, knots, TIPS version or its temperature support is invalid.
    """
    # Importing this module must not load the optional HAPI backend or SciPy.
    import hapi  # type: ignore[import-not-found]
    from scipy.constants import atomic_mass

    table = PartitionFunctionTable(
        molecule_id, isotopologue_id, temperatures_k, np.ones_like(temperatures_k)
    )
    knots = table.temperatures_k
    if not knots[0] <= 296 <= knots[-1]:
        raise ValueError("partition knots must bracket the 296 K reference temperature")
    try:
        mass = float(hapi.molecularMass(molecule_id, isotopologue_id)) * atomic_mass
        sums = np.array(
            [
                hapi.partitionSum(molecule_id, isotopologue_id, float(t), version=version)
                for t in knots
            ],
            dtype=np.float64,
        )
    except Exception as error:
        raise ValueError("unsupported TIPS isotope, version or temperature") from error
    return PartitionFunctionTable(molecule_id, isotopologue_id, knots, sums), mass


def _read_lines(
    stream: Iterable[str],
    molecule_id: int,
    isotopologue_id: int,
    interval_cm1: tuple[float, float],
    format: Literal["hitran160", "aer"],
    coupling: Literal["reject", "ignore"],
    *,
    strict_interval: tuple[float, float] | None = None,
) -> SpectralLineTable:
    if coupling not in ("reject", "ignore"):
        raise ValueError("unsupported line coupling policy")
    columns = tuple(array("d") for _ in range(7))
    records = enumerate(stream, 1)
    for number, raw in records:
        record = raw.rstrip("\r\n")
        if not record.strip():
            continue
        if format == "aer" and (record.startswith(">") or record.strip() == "%%%%%%%%"):
            continue
        if len(record) < (160 if format == "hitran160" else 67):
            raise ValueError(f"truncated line record at row {number}")
        try:
            molecule, isotope, centre, flag = _line_identity(record, records, format)
            same_isotope = (molecule, isotope) == (molecule_id, isotopologue_id)
            if strict_interval is not None and (
                not same_isotope or not _contains_centre(strict_interval, centre)
            ):
                raise ValueError("record is outside the acquired identity or interval")
            if not same_isotope:
                continue
            parameters = _line_parameters(record)
            if not _contains_centre(interval_cm1, centre):
                continue
            if flag and coupling == "reject":
                raise ValueError("AER line coupling requires explicit ignore or another evaluator")
            for column, value in zip(columns, (centre, *parameters), strict=True):
                column.append(value)
        except ValueError as error:
            raise ValueError(f"invalid line record at row {number}: {error}") from error
    order = np.argsort(np.asarray(columns[0]), kind="stable")
    return SpectralLineTable(
        molecule_id, isotopologue_id, interval_cm1, *(np.asarray(c)[order] for c in columns)
    )


def _contains_centre(interval_cm1: tuple[float, float], centre: float) -> bool:
    return interval_cm1[0] <= centre <= interval_cm1[1]


def _line_parameters(record: str) -> tuple[float, float, float, float, float, float]:
    strength = _number(record[15:25])
    energy = _number(record[45:55])
    air, own = _number(record[35:40]), _number(record[40:45])
    if strength < 0 or energy < 0 or air <= 0 or own <= 0:
        raise ValueError("invalid strength, lower energy or Lorentz half-width")
    return strength, energy, air, own, _number(record[55:59]), _number(record[59:67])


def _line_identity(
    record: str, following: Iterator[tuple[int, str]], format: Literal["hitran160", "aer"]
) -> tuple[int, int, float, int]:
    molecule = int(record[:2])
    isotope = _isotope_id(record[2])
    centre = _number(record[3:15])
    if molecule <= 0 or centre <= 0:
        raise ValueError("line molecule identity and centre must be positive")
    flag = int(record[98:100].strip() or "0") if format == "aer" and len(record) >= 100 else 0
    if flag < 0:
        _, coupled_row = next(following, (0, ""))
        if not coupled_row.strip() or coupled_row.startswith(">"):
            raise ValueError("AER coupled line is missing its coefficient row")
        _validate_coupling_record(coupled_row.rstrip("\r\n"))
    return molecule, isotope, centre, flag


def _number(token: str) -> float:
    value = float(token.replace("D", "E").replace("d", "e"))
    if not isfinite(value):
        raise ValueError("line record numbers must be finite")
    return value


def _validate_coupling_record(record: str) -> None:
    if len(record) < 100:
        raise ValueError("truncated AER line-coupling coefficient row")
    int(record[:2])
    int(record[98:100])
    for lo, hi in ((2, 15), (15, 26), (26, 39), (39, 50), (50, 63), (63, 74), (74, 87), (87, 98)):
        _number(record[lo:hi])


def _isotope_id(token: str) -> int:
    if token == "0":
        return 10
    if token in "123456789":
        return int(token)
    if "A" <= token <= "Z":
        return ord(token) - ord("A") + 11
    raise ValueError("unsupported local isotope token")
