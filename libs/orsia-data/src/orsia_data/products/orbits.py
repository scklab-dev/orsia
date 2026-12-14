"""Select Earth-centred SGP4 mean elements from local GP OMM JSON or TLE records."""

import json
import math
from calendar import isleap
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from orsia_data.errors import InconsistentProduct
from orsia_data.sources.orbits import OrbitCatalogue
from orsia_geometry.orbit.elements import SGP4MeanElements


def open_orbits(
    path: Path, *, format: Literal["omm", "tle"], max_bytes: int = 16 * 1024 * 1024
) -> OrbitCatalogue:
    """Inspect a local file and retain its validated records for repeated selection.

    Args:
        path: Local file to decode once.
        format: GP OMM JSON or numeric-catalogue TLE.
        max_bytes: Positive file size limit in bytes.

    Returns:
        A catalogue of available SGP4 sets, without propagation auxiliaries.

    Raises:
        ValueError: Invalid format or byte limit, or file too large.
        InconsistentProduct: Invalid records or incompatible conventions.
        OSError: Local read failed.
    """
    path = path.resolve()
    records = read_orbital_elements(path, format=format, max_bytes=max_bytes)
    return OrbitCatalogue(tuple(records))


def read_orbital_elements(
    path: Path, *, format: Literal["omm", "tle"], max_bytes: int = 16 * 1024 * 1024
) -> list[SGP4MeanElements]:
    """Read a bounded local UTF-8 GP OMM JSON or numeric-catalogue TLE file.

    Args:
        path: Existing local element file, unchanged while read.
        format: Explicit 'omm' for GP JSON objects/arrays or 'tle' for 2/3-line sets.
        max_bytes: Positive bound on file bytes.

    Returns:
        A fresh list of immutable scalar records in file order.
        Values use radians, SI seconds and timezone-aware UTC epochs. Source
        extensions remain in the original payload.
        Reading never authenticates, downloads or loads propagation auxiliaries.

    Raises:
        ValueError: Size, encoding, records or supported conventions are invalid.
        OSError: The local file cannot be read.
    """
    if max_bytes <= 0:
        raise ValueError("positive byte bound required")
    with path.open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("SGP4 element file exceeds byte bound")
    return parse_orbital_elements(payload, format=format)


def parse_orbital_elements(
    payload: bytes, *, format: Literal["omm", "tle"]
) -> list[SGP4MeanElements]:
    """Parse GP OMM JSON or TLE bytes into backend-independent SGP4 mean elements.

    Args:
        payload: Borrowed UTF-8 bytes; caller enforces acquisition size bounds.
        format: Explicit GP OMM JSON or numeric-catalogue TLE format.

    Returns:
        A fresh list of immutable scalar records in payload order. Native fixed fields and GP JSON
        supply the source values. GP defaults are Earth/TEME/UTC/SGP4;
        supplied conflicting conventions fail. TLE checksums are mandatory.
        XML/KVN OMM, Alpha-5 TLE and SGP4-XP are unsupported. Input is unchanged.

    Raises:
        ValueError: Unsupported format.
        InconsistentProduct: Payload is empty, malformed or outside supported conventions.
    """
    if format not in ("omm", "tle"):
        raise ValueError("format must be omm or tle")

    try:
        text = payload.decode("utf-8")
        if format == "omm":
            value = json.loads(text)
            records = value if isinstance(value, list) else [value]
            if not records or any(not isinstance(r, dict) for r in records):
                raise ValueError("nonempty GP OMM objects required")
            return [_parse_omm(record) for record in records]
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        return _parse_tle_records(lines)
    except (ValueError, KeyError, TypeError, OverflowError, RuntimeError) as error:
        raise InconsistentProduct(
            f"invalid or unsupported SGP4 element payload: {error}"
        ) from error


def _parse_omm(record: dict[str, Any]) -> SGP4MeanElements:
    _validate_omm(record)
    epoch = datetime.fromisoformat(record["EPOCH"])
    name = record.get("OBJECT_NAME") or None
    if name is not None and not isinstance(name, str):
        raise ValueError("invalid object name")
    return SGP4MeanElements(
        norad_id=int(record["NORAD_CAT_ID"]),
        epoch=epoch.replace(tzinfo=UTC),
        eccentricity=float(record["ECCENTRICITY"]),
        inclination_rad=math.radians(float(record["INCLINATION"])),
        raan_rad=math.radians(float(record["RA_OF_ASC_NODE"])),
        argument_of_perigee_rad=math.radians(float(record["ARG_OF_PERICENTER"])),
        mean_anomaly_rad=math.radians(float(record["MEAN_ANOMALY"])),
        mean_motion_rad_s=float(record["MEAN_MOTION"]) * (math.tau / 86400),
        bstar_per_earth_radius=float(record["BSTAR"]),
        mean_motion_dot_rad_s2=float(record["MEAN_MOTION_DOT"]) * (2 * math.tau / 86400**2),
        mean_motion_ddot_rad_s3=float(record["MEAN_MOTION_DDOT"]) * (6 * math.tau / 86400**3),
        object_name=name,
    )


def _tle_epoch(field: str) -> datetime:
    if len(field) != 14 or not (field[:5] + field[6:]).isdigit() or field[5] != ".":
        raise ValueError("invalid TLE epoch layout")
    year = int(field[:2])
    year += 1900 if year >= 57 else 2000
    days = Decimal(field[2:])
    if not 1 <= days < (367 if isleap(year) else 366):
        raise ValueError("TLE day outside epoch year")
    micros = round((days - 1) * 86_400_000_000)
    return datetime(year, 1, 1, tzinfo=UTC) + timedelta(microseconds=micros)


def _tle_exponent(field: str) -> float:
    if field == " " * 8:
        return 0.0
    if (
        field[0] not in " +-"
        or not field[1:6].isdigit()
        or field[6] not in "+-"
        or not field[7].isdigit()
    ):
        raise ValueError("invalid TLE implied decimal")
    sign = "-" if field[0] == "-" else ""
    return float(f"{sign}0.{field[1:6]}e{field[6:]}")


def _parse_tle(first: str, second: str, name: str | None) -> SGP4MeanElements:
    if first[62] == "4" or not second[26:33].isdigit():
        raise ValueError("invalid eccentricity or unsupported SGP4-XP")
    return SGP4MeanElements(
        norad_id=int(first[2:7]),
        epoch=_tle_epoch(first[18:32]),
        eccentricity=float("0." + second[26:33]),
        inclination_rad=math.radians(float(second[8:16])),
        raan_rad=math.radians(float(second[17:25])),
        argument_of_perigee_rad=math.radians(float(second[34:42])),
        mean_anomaly_rad=math.radians(float(second[43:51])),
        mean_motion_rad_s=float(second[52:63]) * (math.tau / 86400),
        bstar_per_earth_radius=_tle_exponent(first[53:61]),
        mean_motion_dot_rad_s2=float(first[33:43]) * (2 * math.tau / 86400**2),
        mean_motion_ddot_rad_s3=_tle_exponent(first[44:52]) * (6 * math.tau / 86400**3),
        object_name=name,
    )


def _validate_omm(record: dict[str, Any]) -> None:
    """Enforce the narrower GP conventions before the permissive native parser.

    Raises:
        ValueError: Identity, epoch, conventions or required numbers are unsupported.
    """
    raw_id = record["NORAD_CAT_ID"]
    identifier = int(raw_id)
    exact = (
        raw_id.strip().lstrip("+").isascii() and raw_id.strip().lstrip("+").isdigit()
        if isinstance(raw_id, str)
        else not isinstance(raw_id, bool) and raw_id == identifier
    )
    if not exact or not 0 < identifier <= 2147483647:
        raise ValueError("object identity must be an exact positive integer")
    value = record["EPOCH"]
    if not isinstance(value, str):
        raise ValueError("element epoch must be a UTC string")
    epoch = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if epoch.tzinfo is not None and epoch.utcoffset() != timedelta(0):
        raise ValueError("element epoch must be UTC")
    if _is_sgp4_xp(record.get("EPHEMERIS_TYPE")):
        raise ValueError("unsupported SGP4-XP")
    for field, convention in (
        ("TIME_SYSTEM", "UTC"),
        ("REF_FRAME", "TEME"),
        ("CENTER_NAME", "EARTH"),
        ("MEAN_ELEMENT_THEORY", "SGP4"),
    ):
        if record.get(field, convention) != convention:
            raise ValueError("unsupported OMM convention")
    for field in (
        "MEAN_MOTION",
        "ECCENTRICITY",
        "INCLINATION",
        "RA_OF_ASC_NODE",
        "ARG_OF_PERICENTER",
        "MEAN_ANOMALY",
        "BSTAR",
        "MEAN_MOTION_DOT",
        "MEAN_MOTION_DDOT",
    ):
        if not math.isfinite(float(record[field])):
            raise ValueError("nonfinite mean element")


def _is_sgp4_xp(ephemeris_type: object) -> bool:
    if isinstance(ephemeris_type, str):
        try:
            return Decimal(ephemeris_type) == 4
        except InvalidOperation:
            return False
    return ephemeris_type == 4


def _parse_tle_records(lines: list[str]) -> list[SGP4MeanElements]:
    if not lines:
        raise ValueError("empty TLE selection")
    elements = []
    index = 0
    while index < len(lines):
        name = None
        if not lines[index].startswith("1 "):
            name = lines[index].removeprefix("0 ")
            index += 1
        if index + 1 >= len(lines):
            raise ValueError("incomplete TLE")
        first, second = lines[index : index + 2]
        _validate_tle_line(first, "1 ")
        _validate_tle_line(second, "2 ")
        if first[2:7] != second[2:7]:
            raise ValueError("TLE object mismatch")
        elements.append(_parse_tle(first, second, name))
        index += 2
    return elements


def _validate_tle_line(line: str, prefix: str) -> None:
    if (
        not line.isascii()
        or len(line) != 69
        or not line.startswith(prefix)
        or not line[2:7].strip().isdigit()
        or not line[-1].isdigit()
    ):
        raise ValueError("unsupported numeric-catalogue TLE line")
    checksum = sum(int(c) if c.isdigit() else int(c == "-") for c in line[:-1]) % 10
    if checksum != int(line[-1]):
        raise ValueError("invalid TLE checksum")
