"""Offline orbital-element reading and parsing with synthetic GP fixtures."""

import json
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta
from math import tau
from typing import Any, cast

import pytest

from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.products.orbits import open_orbits, parse_orbital_elements, read_orbital_elements
from orsia_geometry.orbit.elements import SGP4MeanElements

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
OMM = {
    "NORAD_CAT_ID": "25544",
    "OBJECT_ID": "1998-067A",
    "OBJECT_NAME": "synthetic",
    "EPOCH": "2026-01-01T00:00:00",
    "MEAN_MOTION": 15.5,
    "ECCENTRICITY": 0.001,
    "INCLINATION": 51.6,
    "RA_OF_ASC_NODE": 10.0,
    "ARG_OF_PERICENTER": 20.0,
    "MEAN_ANOMALY": 30.0,
    "BSTAR": 0.0001,
    "MEAN_MOTION_DOT": 0.00001,
    "MEAN_MOTION_DDOT": 0.0,
    "NATIVE_EXTENSION": {"edition": "synthetic"},
}


def tle_payload():
    # Synthetic fields based on the publicly specified fixed-column TLE layout.
    first = "1 25544U 98067A   26001.00000000  .00000000  00000-0  00000-0 0  999"
    second = "2 25544  51.6000  10.0000 0001000  20.0000  30.0000 15.5000000012345"

    def checksum(line):
        assert len(line) == 68
        return str(sum(int(c) if c.isdigit() else int(c == "-") for c in line) % 10)

    return (
        "0 synthetic\n" + first + checksum(first) + "\n" + second + checksum(second) + "\n"
    ).encode()


def test_read_omm_returns_immutable_scalars_and_fresh_lists(tmp_path):
    path = tmp_path / "native.json"
    path.write_text(json.dumps([OMM]))
    records = read_orbital_elements(path, format="omm")
    record = records[0]
    assert isinstance(record, SGP4MeanElements)
    assert record.norad_id == 25544 and record.epoch == EPOCH
    assert record.object_name == "synthetic"
    assert record.mean_motion_rad_s == pytest.approx(15.5 * tau / 86400)
    assert record.mean_motion_dot_rad_s2 == pytest.approx(0.00001 * 2 * tau / 86400**2)
    assert record.inclination_rad == pytest.approx(51.6 * tau / 360)
    assert record.bstar_per_earth_radius == 0.0001
    with pytest.raises(FrozenInstanceError):
        cast(Any, record).object_name = "changed"
    records.clear()
    assert read_orbital_elements(path, format="omm") == [record]
    assert parse_orbital_elements(json.dumps(OMM).encode(), format="omm") == [record]
    strings = {k: str(v) if isinstance(v, float) else v for k, v in OMM.items()}
    assert parse_orbital_elements(json.dumps(strings).encode(), format="omm") == [record]


def test_tle_checksums_name_and_epoch(tmp_path):
    payload = tle_payload()
    path = tmp_path / "native.tle"
    path.write_bytes(payload)
    (record,) = read_orbital_elements(path, format="tle")
    assert record.object_name == "synthetic" and record.norad_id == 25544
    assert record.epoch == EPOCH
    unnamed = b"\n".join(payload.splitlines()[1:])
    assert parse_orbital_elements(unnamed, format="tle")[0].object_name is None
    for bad in (b"", b"name\n", payload.replace(b"26001.", b"26000."), payload[:-2] + b"9\n"):
        with pytest.raises(InconsistentProduct, match="payload"):
            parse_orbital_elements(bad, format="tle")


@pytest.mark.parametrize(
    "change",
    [
        {"REF_FRAME": "GCRS"},
        {"TIME_SYSTEM": "TAI"},
        {"CENTER_NAME": "MARS"},
        {"MEAN_ELEMENT_THEORY": "KEPLER"},
        {"MEAN_MOTION": 0},
        {"ECCENTRICITY": 1},
        {"INCLINATION": -1},
        {"BSTAR": float("nan")},
        {"NORAD_CAT_ID": "-1"},
        {"EPOCH": "not-a-date"},
        {"EPOCH": "2026-01-01T00:00:00+01:00"},
    ],
)
def test_invalid_omm_fields(change):
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(json.dumps(dict(OMM, **change)).encode(), format="omm")


@pytest.mark.parametrize("encoded_type", [4, 4.0, "4", " 4.00 ", "+04", "4e0"])
def test_omm_rejects_equivalent_sgp4_xp_ephemeris_types(encoded_type):
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(
            json.dumps(dict(OMM, EPHEMERIS_TYPE=encoded_type)).encode(), format="omm"
        )


def test_omm_retains_other_ephemeris_type_metadata():
    records = parse_orbital_elements(
        json.dumps(dict(OMM, EPHEMERIS_TYPE="0")).encode(), format="omm"
    )
    assert records[0].norad_id == 25544


@pytest.mark.parametrize("payload", [b"[]", b"null", b"{", b"[1]", b"{}", b"\xff"])
def test_invalid_payloads(payload):
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(payload, format="omm")


@pytest.mark.parametrize("epoch", [None, 0])
def test_malformed_epoch_is_value_error(epoch):
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(json.dumps(dict(OMM, EPOCH=epoch)).encode(), format="omm")


def test_fractional_object_identity_is_rejected():
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(json.dumps(dict(OMM, NORAD_CAT_ID=25544.5)).encode(), format="omm")


@pytest.mark.parametrize("field", ["999.0000", "bad-data"])
def test_invalid_tle_orbital_number_is_rejected(field):
    lines = tle_payload().decode().splitlines()
    line = lines[2][:8] + field + lines[2][16:68]
    checksum = sum(int(c) if c.isdigit() else int(c == "-") for c in line) % 10
    lines[2] = line + str(checksum)
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(("\n".join(lines) + "\n").encode(), format="tle")


def test_format_and_size_failures(tmp_path):
    path = tmp_path / "native.json"
    path.write_text(json.dumps(OMM))
    for limit in (0, 1):
        with pytest.raises(ValueError, match="byte"):
            read_orbital_elements(path, format="omm", max_bytes=limit)
    with pytest.raises(ValueError, match="format"):
        parse_orbital_elements(b"", format=cast(Any, "xml"))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("format", ["omm", "tle"])
def test_native_derivative_conversion(sign, format):
    dot, ddot = sign * 0.12345678, sign * 0.000012345
    if format == "omm":
        payload = json.dumps(dict(OMM, MEAN_MOTION_DOT=dot, MEAN_MOTION_DDOT=ddot)).encode()
    else:
        lines = tle_payload().decode().splitlines()
        sign_field = "-" if sign < 0 else " "
        first = lines[1][:33] + sign_field + ".12345678 " + sign_field + "12345-4" + lines[1][52:68]
        checksum = sum(int(c) if c.isdigit() else int(c == "-") for c in first) % 10
        lines[1] = first + str(checksum)
        payload = "\n".join(lines).encode()
    (elements,) = parse_orbital_elements(payload, format=format)
    assert elements.mean_motion_dot_rad_s2 == pytest.approx(dot * 2 * tau / 86400**2)
    assert elements.mean_motion_ddot_rad_s3 == pytest.approx(ddot * 6 * tau / 86400**3)


def test_numeric_catalogue_domain_and_alpha5_constraint():
    for identifier in (99999, 100000, 2147483647):
        records = parse_orbital_elements(
            json.dumps(dict(OMM, NORAD_CAT_ID=identifier)).encode(), format="omm"
        )
        assert records[0].norad_id == identifier
    for identifier in (True, 2147483648):
        with pytest.raises(InconsistentProduct, match="payload"):
            parse_orbital_elements(
                json.dumps(dict(OMM, NORAD_CAT_ID=identifier)).encode(), format="omm"
            )
    # The Orsia reader deliberately retains its numeric-catalogue TLE scope.
    with pytest.raises(InconsistentProduct, match="payload"):
        parse_orbital_elements(tle_payload().replace(b"25544", b"A5544"), format="tle")


def test_select_same_object_and_epoch_without_format_or_age_preference(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(tle_payload())
    tle = open_orbits(path, format="tle")
    path.write_text(
        json.dumps([dict(OMM, NORAD_CAT_ID=2), OMM, dict(OMM, EPOCH="2026-01-02T00:00:00")])
    )
    omm = open_orbits(path, format="omm")
    assert len(omm.records) == 3
    for catalogue in (tle, omm):
        result = catalogue.orbital_elements(25544, (EPOCH, EPOCH))
        assert isinstance(result, SGP4MeanElements)
        assert result.norad_id == 25544 and result.epoch == EPOCH
    tomorrow = EPOCH + timedelta(days=1)
    with pytest.raises(AmbiguousSelection, match="2 sets"):
        omm.orbital_elements(25544, (EPOCH, tomorrow))
    with pytest.raises(MissingCapability):
        tle.orbital_elements(25544, (tomorrow, tomorrow))
    with pytest.raises(ValueError, match="UTC window"):
        tle.orbital_elements(25544, (tomorrow, EPOCH))
