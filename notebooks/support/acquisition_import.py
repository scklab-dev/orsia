"""Application-only import of retained single-isotope HITRAN and Space-Track receipts."""

import json
from datetime import datetime, timedelta
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np

from orsia_data.products.orbits import parse_orbital_elements
from orsia_data.products.spectroscopy import read_hitran_lines
from orsia_foundations import GasSpecies
from orsia_geometry.orbit.elements import SGP4MeanElements
from orsia_spectroscopy.references import SpectralLineTable


def record_hitran_acquisition(
    path: Path,
    *,
    global_isotopologue_id: int,
    interval_cm1: tuple[float, float],
    acquired_utc: datetime,
    edition: Literal["current"] = "current",
) -> Path:
    """Record the completed native transfer and query, without inferring an edition.

    Returns:
        Path of the new receipt beside the stable local payload.
    Raises:
        ValueError: Invalid isotope, spectral interval or UTC stamp.
        OSError: A file cannot be read or published, or the receipt already exists.
    """
    if type(global_isotopologue_id) is not int or global_isotopologue_id <= 0:
        raise ValueError("a positive global isotope identifier is required")
    interval = _line_interval(interval_cm1)
    return _record(
        path,
        path.with_suffix(".provenance.json"),
        acquired_utc,
        {
            "provider": "HITRAN",
            "edition": edition,
            "global_isotopologue_id": global_isotopologue_id,
            "interval_cm1": interval,
        },
    )


def record_space_track_acquisition(
    path: Path,
    *,
    object_ids: tuple[int, ...],
    format: Literal["omm", "tle"],
    acquired_utc: datetime,
    history_utc: tuple[datetime, datetime] | None = None,
) -> Path:
    """Record the requested GP selection after the native transfer has completed.

    Returns:
        Path of the new receipt beside the stable local payload.
    Raises:
        ValueError: Invalid selection, format or UTC stamp.
        OSError: A file cannot be read or published, or the receipt already exists.
    """
    if (format != "omm" and format != "tle") or not _valid_ids(list(object_ids)):
        raise ValueError("invalid Space-Track format or object identifiers")
    history = None if history_utc is None else [bound.isoformat() for bound in history_utc]
    if history is not None:
        _history_bounds(history)
    return _record(
        path,
        path.with_name(path.name + ".provenance.json"),
        acquired_utc,
        {
            "provider": "Space-Track",
            "schema": "orsia-space-track-1",
            "format": format,
            "requested_object_ids": sorted(object_ids),
            "requested_history_utc": history,
        },
    )


def _record(path: Path, receipt: Path, acquired_utc: datetime, fields: dict[str, object]) -> Path:
    if acquired_utc.utcoffset() != timedelta(0):
        raise ValueError("acquisition time must specify UTC")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    metadata = {**fields, "acquired_utc": acquired_utc.isoformat(), "payload_sha256": digest}
    with TemporaryDirectory(dir=receipt.parent) as temporary:
        staged = Path(temporary) / "receipt.json"
        staged.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        receipt.hardlink_to(staged)
    return receipt


def _receipt(path: Path, provider: str) -> dict[str, object]:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("provider") != provider:
        raise ValueError(f"unsupported {provider} receipt")
    return metadata


def _line_interval(interval: object) -> tuple[float, float]:
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError("a HITRAN interval must contain two numeric bounds in cm-1")
    lo, hi = interval
    if not all(type(bound) in (float, int) for bound in (lo, hi)) or not (
        0 < lo <= hi and isfinite(hi)
    ):
        raise ValueError("HITRAN interval bounds must be finite, positive and ordered")
    return lo, hi


def read_hitran_subset(
    path: Path,
    *,
    species: GasSpecies,
    molecule_id: int,
    isotopologue_id: int,
    receipt: Path | None = None,
    interval_cm1: tuple[float, float] | None = None,
) -> SpectralLineTable:
    """Verify a trusted single-isotope HITRAN receipt and select inclusive line centres.

    Args:
        path: Native HITRAN2004+ payload, possibly empty.
        species: Expected species.
        molecule_id: Expected HITRAN molecule identifier.
        isotopologue_id: Expected molecule-local isotope number.
        receipt: Trusted local JSON receipt; defaults to replacing the payload suffix
            with '.provenance.json'. The local HAPI catalogue supplies global-to-local IDs.
        interval_cm1: Wanted inclusive centre coverage in cm-1, defaulting to the full query.

    Returns:
        Selected line table. All records must match the acquired identity and full interval,
        including records outside the wanted interval. A verified empty query retains coverage.

    Raises:
        ImportError: The optional HAPI catalogue is unavailable.
        OSError: A local file cannot be read or a temporary payload snapshot cannot be created.
        ValueError: The receipt, digest, coverage, identities or native records disagree.
    """
    metadata = _receipt(
        receipt if receipt is not None else path.with_suffix(".provenance.json"), "HITRAN"
    )
    acquired = _line_interval(metadata.get("interval_cm1"))
    selected = acquired if interval_cm1 is None else _line_interval(interval_cm1)
    if not acquired[0] <= selected[0] <= selected[1] <= acquired[1]:
        raise ValueError("requested line coverage exceeds the acquired interval")
    if _hitran_identity(metadata.get("global_isotopologue_id")) != (
        species,
        molecule_id,
        isotopologue_id,
    ):
        raise ValueError("HITRAN global and expected species/local isotope identities disagree")
    # Hash and decode the same private snapshot; do not reopen the original after verification.
    with TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / "lines.data"
        copyfile(path, snapshot)
        with snapshot.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != metadata.get("payload_sha256"):
            raise ValueError("HITRAN payload SHA-256 does not match the acquisition record")
        table = read_hitran_lines(
            snapshot,
            molecule_id=molecule_id,
            isotopologue_id=isotopologue_id,
            interval_cm1=acquired,
            require_matching_records=True,
        )
    return table if selected == acquired else _narrow_lines(table, selected)


def _narrow_lines(table: SpectralLineTable, interval: tuple[float, float]) -> SpectralLineTable:
    part = slice(
        int(np.searchsorted(table.centre_cm1, interval[0], side="left")),
        int(np.searchsorted(table.centre_cm1, interval[1], side="right")),
    )
    return SpectralLineTable(
        table.molecule_id,
        table.isotopologue_id,
        interval,
        table.centre_cm1[part],
        table.strength_ref_cm_per_molecule[part],
        table.lower_energy_cm1[part],
        table.air_hwhm_ref_cm1[part],
        table.self_hwhm_ref_cm1[part],
        table.temperature_exponent[part],
        table.pressure_shift_ref_cm1[part],
    )


def _hitran_identity(global_id: object) -> tuple[GasSpecies, int, int]:
    # HAPI is optional and is never imported by numerical evaluators or native decoders.
    import hapi  # type: ignore[import-not-found]

    if type(global_id) is not int or global_id not in hapi.ISO_ID:
        raise ValueError("unknown global HITRAN isotope identifier")
    metadata = hapi.ISO_ID[global_id]
    index = hapi.ISO_ID_INDEX
    species = metadata[index["mol_name"]]
    if not isinstance(species, str):
        raise ValueError("invalid HITRAN catalogue species")
    return GasSpecies(species), int(metadata[index["M"]]), int(metadata[index["I"]])


def read_space_track_orbital_elements(
    path: Path, *, receipt: Path | None = None, max_bytes: int = 16 * 1024 * 1024
) -> list[SGP4MeanElements]:
    """Check local payload bytes and validate received identifiers and epochs offline.

    Args:
        path: Existing native GP OMM JSON or TLE response.
        receipt: Trusted acquisition receipt; defaults to appending '.provenance.json' to path.
        max_bytes: Positive bound on the payload size.

    Returns:
        Decoded elements in source order. Every requested identifier is present, no other
        identifiers occur, and history epochs lie within the requested closed UTC range.
        For a newest-elements query the receipt has no requested epoch interval; epochs
        are decoded and validated by the format reader, without imposing a freshness policy.

    Raises:
        ValueError: Receipt, digest, payload format, identifiers or epoch range is invalid.
        OSError: The local payload or receipt cannot be read.
    """
    receipt_path = (
        receipt if receipt is not None else path.with_name(path.name + ".provenance.json")
    )
    metadata = _receipt(receipt_path, "Space-Track")
    if metadata.get("schema") != "orsia-space-track-1":
        raise ValueError("unsupported Space-Track receipt")
    form = metadata.get("format")
    if (form != "omm" and form != "tle") or max_bytes <= 0:
        raise ValueError("invalid Space-Track format or byte bound")
    with path.open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes or sha256(payload).hexdigest() != metadata.get("payload_sha256"):
        raise ValueError("Space-Track payload exceeds byte bound or disagrees with receipt digest")
    records = parse_orbital_elements(payload, format=form)
    _validate_identifiers(records, metadata.get("requested_object_ids"))
    if "requested_history_utc" not in metadata:
        raise ValueError("Space-Track receipt lacks the history selection")
    if (interval := metadata["requested_history_utc"]) is not None:
        start, end = _history_bounds(interval)
        if any(not start <= record.epoch <= end for record in records):
            raise ValueError("received epoch is outside the Space-Track history interval")
    return records


def _history_bounds(interval: object) -> tuple[datetime, datetime]:
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("Space-Track history bounds must contain two UTC timestamps")
    try:
        start, end = map(datetime.fromisoformat, interval)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid Space-Track history timestamps") from error
    if start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0) or start > end:
        raise ValueError("Space-Track history bounds must be ordered in UTC")
    return start, end


def _validate_identifiers(records: list[SGP4MeanElements], requested: object) -> None:
    if (
        not isinstance(requested, list)
        or not _valid_ids(requested)
        or ({record.norad_id for record in records} != set(requested))
    ):
        raise ValueError("received object identifiers disagree with the Space-Track selection")


def _valid_ids(ids: list[object]) -> bool:
    return bool(ids) and all(type(i) is int and i > 0 for i in ids) and len(set(ids)) == len(ids)
