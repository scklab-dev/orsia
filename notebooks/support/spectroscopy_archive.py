"""Application-only replay of retained v1 line-only spectroscopy archives."""

import json
import re
from collections.abc import Mapping
from hashlib import file_digest
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from orsia_foundations import GasSpecies
from orsia_spectroscopy.references import (
    LineSpectroscopy,
    PartitionFunctionTable,
    SpectralLineTable,
)


def read_line_spectroscopy_collection(
    directory: Path,
) -> Mapping[tuple[GasSpecies, int], LineSpectroscopy]:
    """Read one local line collection, verifying all file hashes and identities.

    Reading is offline and has no writes or provider imports. Hashes establish
    integrity relative to the local manifest, which remains a caller-trusted
    provenance declaration. They do not authenticate the original provider.

    Args:
        directory: Existing collection directory containing manifest.json.
            Files must stay unchanged during replay.

    Returns:
        Read-only (species, local-isotope)-keyed numerical references.

    Raises:
        OSError: Manifest or a declared file cannot be read.
        ValueError: The collection contains non-line references, or its schema,
            hashes, file identities or scientific values are invalid.
    """
    hashes, line_entries = _read_manifest(directory / "manifest.json")
    for name, digest in hashes.items():
        if _file_sha256(directory / name) != digest:
            raise ValueError(f"spectroscopy file hash/path mismatch: {name}")
    lines = tuple(_read_line_reference(directory / entry["file"], entry) for entry in line_entries)
    _unique_keys(lines)
    return MappingProxyType({(r.species, r.partition_table.isotopologue_id): r for r in lines})


def _read_manifest(path: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != "orsia-spectroscopy-1":
        raise ValueError("unsupported spectroscopy collection schema")
    if manifest.get("measurements") != []:
        raise ValueError("only line-reference collections are supported")
    expected_units = dict(
        line_centres="cm-1",
        line_strength="cm/molecule",
        mass="kg/molecule",
        temperature="K",
        pressure="Pa",
        wavelength="vacuum_nm",
        cross_section="m2/molecule",
    )
    if manifest.get("units") != expected_units:
        raise ValueError("unsupported spectroscopy collection units")
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError("spectroscopy manifest requires a hash mapping")
    for name, digest in hashes.items():
        if (
            not name
            or name == ".."
            or "\0" in name
            or Path(name).name != name
            or not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError(f"spectroscopy file hash/path mismatch: {name}")
    lines, originals = manifest.get("lines"), manifest.get("source_files")
    if not isinstance(lines, list) or not isinstance(originals, list):
        raise ValueError("spectroscopy manifest requires lines and source_files lists")
    for entry in [*lines, *originals]:
        filename = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(filename, str) or filename not in hashes:
            raise ValueError("every collection file requires a hash")
    for entry in lines:
        _validate_line_entry(entry)
    return hashes, lines


def _validate_line_entry(entry: dict[str, Any]) -> None:
    if (
        not isinstance(entry.get("species"), str)
        or not isinstance(entry.get("molecule_id"), int)
        or not isinstance(entry.get("isotopologue_id"), int)
        or not isinstance(entry.get("molecular_mass_kg"), (int, float))
        or not isinstance(entry.get("intensity_convention"), str)
    ):
        raise ValueError("invalid spectroscopy manifest line identity or convention")
    intervals = entry.get("intervals_cm1")
    if not isinstance(intervals, list) or any(
        not isinstance(interval, list)
        or len(interval) != 2
        or any(not isinstance(bound, (int, float)) for bound in interval)
        for interval in intervals
    ):
        raise ValueError("invalid spectroscopy manifest line intervals")


def _read_line_reference(path: Path, entry: dict[str, Any]) -> LineSpectroscopy:
    with np.load(path, allow_pickle=False) as arrays:
        try:
            for key in ("species", "molecule_id", "isotopologue_id", "molecular_mass_kg"):
                if arrays[key].item() != entry[key]:
                    raise ValueError(f"line reference identity mismatch: {key}")
            molecule, isotope = entry["molecule_id"], entry["isotopologue_id"]
            databases = tuple(
                _read_transitions(
                    arrays[f"transitions_{index}"], molecule, isotope, tuple(interval)
                )
                for index, interval in enumerate(entry["intervals_cm1"])
            )
            return LineSpectroscopy(
                GasSpecies(entry["species"]),
                databases,
                PartitionFunctionTable(
                    molecule, isotope, arrays["temperatures_k"], arrays["partition_sums"]
                ),
                entry["molecular_mass_kg"],
                entry["intensity_convention"],
            )
        except (KeyError, OverflowError) as exc:
            raise ValueError(f"invalid line reference for manifest entry: {path.name}") from exc


def _read_transitions(
    transitions: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    molecule: int,
    isotope: int,
    interval: tuple[float, float],
) -> SpectralLineTable:
    if transitions.ndim != 2 or transitions.shape[1] != 7:
        raise ValueError("archived transitions must have shape (transition, 7)")
    return SpectralLineTable(molecule, isotope, interval, *transitions.T)


def _unique_keys(lines: tuple[LineSpectroscopy, ...]) -> None:
    line_keys = [(r.species, r.partition_table.isotopologue_id) for r in lines]
    if len(set(line_keys)) != len(line_keys):
        raise ValueError("duplicate species/isotope identity in spectroscopy collection")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
