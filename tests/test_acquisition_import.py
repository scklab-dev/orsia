"""Replay retained acquisition formats at the application boundary without provider requests."""

import json
import sys
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, cast

import numpy as np
import pytest

from notebooks.support.acquisition_import import (
    read_hitran_subset,
    read_space_track_orbital_elements,
    record_hitran_acquisition,
    record_space_track_acquisition,
)
from notebooks.support.spectroscopy_archive import read_line_spectroscopy_collection
from orsia_foundations import GasSpecies

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 2, tzinfo=UTC)
OMM = {
    "NORAD_CAT_ID": "2147483647",
    "EPOCH": EPOCH.isoformat(),
    "MEAN_MOTION": 15.5,
    "ECCENTRICITY": 0.001,
    "INCLINATION": 51.6,
    "RA_OF_ASC_NODE": 10.0,
    "ARG_OF_PERICENTER": 20.0,
    "MEAN_ANOMALY": 30.0,
    "BSTAR": 0.0001,
    "MEAN_MOTION_DOT": 0.00001,
    "MEAN_MOTION_DDOT": 0.0,
}
TLE = (
    b"0 synthetic\n"
    b"1 25544U 98067A   26001.00000000  .00000000  00000-0  00000-0 0  9999\n"
    b"2 25544  51.6000  10.0000 0001000  20.0000  30.0000 15.50000000123457\n"
)


def test_application_records_a_transfer_without_overwriting_a_receipt(tmp_path):
    path = tmp_path / "elements.json"
    path.write_text(json.dumps(OMM), encoding="utf-8")
    receipt = record_space_track_acquisition(
        path, object_ids=(2147483647,), format="omm", acquired_utc=EPOCH, history_utc=(EPOCH, END)
    )
    expected = receipt.read_bytes()
    assert read_space_track_orbital_elements(path)[0].norad_id == 2147483647
    with pytest.raises(FileExistsError):
        record_space_track_acquisition(
            path, object_ids=(2147483647,), format="omm", acquired_utc=EPOCH
        )
    assert receipt.read_bytes() == expected

    lines = tmp_path / "lines.data"
    lines.write_bytes(b"")
    hitran = record_hitran_acquisition(
        lines, global_isotopologue_id=7, interval_cm1=(900, 1000), acquired_utc=EPOCH
    )
    meta = json.loads(hitran.read_text())
    assert meta["interval_cm1"] == [900, 1000]
    assert meta["payload_sha256"] == sha256(b"").hexdigest()
    assert not {"url", "credentials"} & set(meta)


@pytest.mark.parametrize("kind", ["omm", "tle"])
def test_space_track_receipt_offline(tmp_path, kind):
    path = tmp_path / "native"
    receipt = tmp_path / "native.provenance.json"
    identifier = 2147483647 if kind == "omm" else 25544
    payload = json.dumps([OMM]).encode() if kind == "omm" else TLE
    path.write_bytes(payload)
    metadata: dict[str, Any] = dict(
        schema="orsia-space-track-1",
        provider="Space-Track",
        format=kind,
        payload_sha256=sha256(payload).hexdigest(),
        requested_object_ids=[identifier],
        requested_history_utc=[EPOCH.isoformat(), END.isoformat()],
    )
    receipt.write_text(json.dumps(metadata))
    records = read_space_track_orbital_elements(path)
    assert [(r.norad_id, r.epoch) for r in records] == [(identifier, EPOCH)]
    for fields, error in (
        ({"requested_object_ids": [identifier, 999]}, "object identifiers"),
        ({"requested_object_ids": [identifier, identifier]}, "object identifiers"),
        ({"requested_object_ids": [999]}, "object identifiers"),
        ({"requested_history_utc": [END.isoformat()] * 2}, "outside"),
        ({"requested_history_utc": ["not UTC", "not UTC"]}, "timestamps"),
        ({"requested_history_utc": [END.isoformat(), EPOCH.isoformat()]}, "ordered"),
        ({"requested_history_utc": [END.isoformat()]}, "two UTC"),
        ({"format": "xml"}, "format"),
        ({"schema": "v2"}, "receipt"),
        ({"payload_sha256": "0" * 64}, "digest"),
    ):
        receipt.write_text(json.dumps(metadata | fields))
        with pytest.raises(ValueError, match=error):
            read_space_track_orbital_elements(path, receipt=receipt)
    del metadata["requested_history_utc"]
    receipt.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="lacks"):
        read_space_track_orbital_elements(path)
    metadata["requested_history_utc"] = None
    receipt.write_text(json.dumps(metadata))
    assert read_space_track_orbital_elements(path) == records
    with pytest.raises(ValueError, match="byte bound"):
        read_space_track_orbital_elements(path, max_bytes=1)


def record(molecule=2, centre=950.0, isotope="1", strength=1e-25):
    return (
        f"{molecule:2d}{isotope}{centre:12.6f}{strength:10.3E}{1.0:10.3E}"
        f"{0.1:5.3f}{0.2:5.3f}{0.0:10.3f}{0.7:4.2f}{0.0:8.5f}"
    ).ljust(160) + "\n"


def hitran_receipt(path, payload, global_id):
    path.write_bytes(payload)
    receipt = path.with_suffix(".provenance.json")
    receipt.write_text(
        json.dumps(
            {
                "provider": "HITRAN",
                "edition": "current",
                "global_isotopologue_id": global_id,
                "interval_cm1": [900, 1000],
                "payload_sha256": sha256(payload).hexdigest(),
            }
        )
    )
    return receipt


@pytest.mark.parametrize(("native", "local", "global_id"), [("0", 10, 15), ("A", 11, 120)])
def test_hitran_receipt_resolves_ids_and_preserves_aligned_columns(
    tmp_path, native, local, global_id
):
    path = tmp_path / "lines.data"
    raw = (
        record(centre=955, isotope=native, strength=3e-25)
        + record(centre=950, isotope=native, strength=1e-25)
        + record(centre=950, isotope=native, strength=2e-25)
        + record(centre=930, isotope=native)
    ).encode("ascii")
    receipt = hitran_receipt(path, raw, global_id)
    identity = dict(species=GasSpecies("CO2"), molecule_id=2, isotopologue_id=local)
    table = read_hitran_subset(path, receipt=receipt, interval_cm1=(950, 955), **identity)
    assert table.coverage_cm1 == (950, 955)
    np.testing.assert_array_equal(table.centre_cm1, [950, 950, 955])
    np.testing.assert_array_equal(table.strength_ref_cm_per_molecule, [1e-25, 2e-25, 3e-25])
    with pytest.raises(ValueError, match="exceeds"):
        read_hitran_subset(path, interval_cm1=(899, 950), **identity)
    path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        read_hitran_subset(path, **identity)
    for wrong in (record(centre=990), record(centre=1050, isotope=native)):
        hitran_receipt(path, raw + wrong.encode("ascii"), global_id)
        with pytest.raises(ValueError, match="outside the acquired"):
            read_hitran_subset(path, interval_cm1=(950, 955), **identity)


def test_hitran_empty_receipt_still_checks_identities(tmp_path):
    path = tmp_path / "lines.data"
    hitran_receipt(path, b"", 7)
    identity = dict(species=GasSpecies("CO2"), molecule_id=2, isotopologue_id=1)
    table = read_hitran_subset(path, **identity)
    assert table.coverage_cm1 == (900, 1000) and table.centre_cm1.size == 0
    for species, molecule, local in (("H2O", 2, 1), ("CO2", 1, 1), ("CO2", 2, 2)):
        with pytest.raises(ValueError, match="identities disagree"):
            read_hitran_subset(
                path, species=GasSpecies(species), molecule_id=molecule, isotopologue_id=local
            )
    hitran_receipt(path, b"", -1)
    with pytest.raises(ValueError, match="unknown global"):
        read_hitran_subset(path, **identity)


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "other"},
        {"interval_cm1": [None, 1000]},
        {"interval_cm1": [1000, 900]},
        {"interval_cm1": [900, float("inf")]},
        {"global_isotopologue_id": True},
        {"payload_sha256": None},
    ],
)
def test_hitran_invalid_receipt(tmp_path, changes):
    path = tmp_path / "lines.data"
    receipt = hitran_receipt(path, b"", 7)
    receipt.write_text(json.dumps(json.loads(receipt.read_text()) | changes))
    with pytest.raises(ValueError):
        read_hitran_subset(path, species=GasSpecies("CO2"), molecule_id=2, isotopologue_id=1)


def store(tmp_path):
    # Construct the retained v1 disk format directly, not via a production archive writer.
    destination = tmp_path / "collection"
    destination.mkdir()
    native = destination / "source-0.txt"
    native.write_text("synthetic source file")
    lines = destination / "lines-0.npz"
    np.savez(
        lines,
        molecule_id=2,
        isotopologue_id=1,
        species="CO2",
        molecular_mass_kg=np.array(7.3e-26, dtype=np.float64),
        temperatures_k=np.array([200, 296, 350], dtype=np.float64),
        partition_sums=np.array([100, 148, 175], dtype=np.float64),
        transitions_0=np.array([[1000, 1e-23, 100, 0.07, 0.1, 0.7, 0]], dtype=np.float64),
        transitions_1=np.empty((0, 7), dtype=np.float64),
    )
    manifest = {
        "schema": "orsia-spectroscopy-1",
        "units": {
            "line_centres": "cm-1",
            "line_strength": "cm/molecule",
            "mass": "kg/molecule",
            "temperature": "K",
            "pressure": "Pa",
            "wavelength": "vacuum_nm",
            "cross_section": "m2/molecule",
        },
        "lines": [
            {
                "file": lines.name,
                "species": "CO2",
                "molecule_id": 2,
                "isotopologue_id": 1,
                "molecular_mass_kg": 7.3e-26,
                "intervals_cm1": [[970, 1030], [1970, 2030]],
                "intensity_convention": "hitran_natural_abundance",
            }
        ],
        "measurements": [],
        "source_files": [{"file": native.name, "original_name": "original.txt"}],
        "sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in (lines, native)},
    }
    path = destination / "manifest.json"
    path.write_text(json.dumps(manifest))
    return destination, path


def test_collection_replay_is_offline_and_retains_identity(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "hapi", None)
    destination, _ = store(tmp_path)
    before = {file.name: file.read_bytes() for file in destination.iterdir()}
    collection = read_line_spectroscopy_collection(destination)
    ref = collection[(GasSpecies("CO2"), 1)]
    assert tuple(d.coverage_cm1 for d in ref.databases) == ((970, 1030), (1970, 2030))
    assert len(ref.databases[1].centre_cm1) == 0
    np.testing.assert_array_equal(ref.databases[0].centre_cm1, [1000])
    np.testing.assert_array_equal(ref.databases[0].strength_ref_cm_per_molecule, [1e-23])
    np.testing.assert_array_equal(ref.partition_table.partition_sums, [100, 148, 175])
    assert ref.partition_table.partition_sums.flags.writeable is False
    assert read_line_spectroscopy_collection(destination)[
        (GasSpecies("CO2"), 1)
    ].species == GasSpecies("CO2")
    with pytest.raises(TypeError):
        cast(Any, collection)[(GasSpecies("CO2"), 1)] = ref
    assert {file.name: file.read_bytes() for file in destination.iterdir()} == before


@pytest.mark.parametrize(
    "mutation",
    [
        "schema",
        "units",
        "hash",
        "path",
        "missing_hash",
        "identity",
        "duplicate",
        "convention",
    ],
)
def test_collection_corruption(tmp_path, mutation):
    destination, path = store(tmp_path)
    manifest = json.loads(path.read_text())
    if mutation == "schema":
        manifest["schema"] = "future"
    elif mutation == "units":
        manifest["units"]["mass"] = "u"
    elif mutation == "hash":
        (destination / "lines-0.npz").write_bytes(b"corrupt")
    elif mutation == "path":
        manifest["sha256"]["../original.txt"] = "fake"
    elif mutation == "missing_hash":
        del manifest["sha256"]["lines-0.npz"]
    elif mutation == "identity":
        manifest["lines"][0]["molecule_id"] = 1
    elif mutation == "duplicate":
        manifest["lines"].append(manifest["lines"][0])
    else:
        manifest["lines"][0]["intensity_convention"] = "unweighted"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_line_spectroscopy_collection(destination)


def test_collection_rejects_non_line_references(tmp_path):
    destination, path = store(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["measurements"] = [{"file": "unsupported.npz"}]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="only line-reference collections are supported"):
        read_line_spectroscopy_collection(destination)


@pytest.mark.parametrize("manifest", [None, [], {}, {"schema": "orsia-spectroscopy-1"}])
def test_collection_rejects_incomplete_manifest(tmp_path, manifest):
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_line_spectroscopy_collection(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [("sha256", []), ("lines", None), ("source_files", [{}]), ("lines", [{"file": "lines-0.npz"}])],
)
def test_collection_rejects_malformed_manifest_members(tmp_path, key, value):
    destination, path = store(tmp_path)
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_line_spectroscopy_collection(destination)


def test_collection_rejects_manifest_interval_without_corresponding_array(tmp_path):
    destination, path = store(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["lines"][0]["intervals_cm1"].append([2970, 3030])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="line reference for manifest entry"):
        read_line_spectroscopy_collection(destination)


def test_collection_preserves_missing_file_error(tmp_path):
    destination, _ = store(tmp_path)
    (destination / "lines-0.npz").unlink()
    with pytest.raises(FileNotFoundError):
        read_line_spectroscopy_collection(destination)
