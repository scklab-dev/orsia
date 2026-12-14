"""Check exact cycle selection and masks on locally encoded CAMS GRIB1 subsets."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import eccodes as ec
import numpy as np
import pytest

from orsia_data.errors import MissingCapability
from orsia_data.products.atmosphere import CAMSOpticsSource, read_cams_aerosol_optics
from orsia_data.sources.atmosphere import ColumnProperty, FixedColumnOpticsSource

VALID = datetime(2025, 6, 1, 15, tzinfo=UTC)
NOON = VALID - timedelta(hours=3)
MISSING = 9999
FIELDS = {
    210207: [MISSING, 0, 0.125, 1.5],
    215140: [0.5, 1, MISSING, 0.25],
    215158: [-0.5, MISSING, 0, 0.75],
}


def _message(param: int, hour: int, values: list[float], **changes: int) -> bytes:
    handle = ec.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        ec.codes_set_key_vals(
            handle,
            {
                "marsClass": "mc",
                "marsType": "fc",
                "paramId": param,
                "dataDate": 20250601,
                "dataTime": hour * 100,
                "step": 15 - hour,
                "Ni": 2,
                "Nj": 2,
                "latitudeOfFirstGridPointInDegrees": 51,
                "longitudeOfFirstGridPointInDegrees": 10,
                "latitudeOfLastGridPointInDegrees": 50,
                "longitudeOfLastGridPointInDegrees": 11,
                "iDirectionIncrementInDegrees": 1,
                "jDirectionIncrementInDegrees": 1,
                "bitmapPresent": int(MISSING in values),
                **changes,
            },
        )
        ec.codes_set_values(handle, values)
        return ec.codes_get_message(handle)
    finally:
        ec.codes_release(handle)


def test_overlapping_cycles(tmp_path: Path) -> None:
    path = tmp_path / "forecast.grib"
    midnight = b"".join(_message(p, 0, [0.25] * 4) for p in FIELDS)
    noon = b"".join(_message(p, 12, v) for p, v in FIELDS.items())
    path.write_bytes(midnight + noon)
    with pytest.raises(ValueError, match="ambiguous.*cycle_time"):
        read_cams_aerosol_optics(path, valid_time=VALID, wavelength_nm=550)
    result = read_cams_aerosol_optics(
        path,
        valid_time=VALID.astimezone(timezone(timedelta(hours=3))),
        wavelength_nm=550,
        cycle_time=NOON,
    )
    assert result.valid_time == VALID and result.valid_time.tzinfo is UTC
    assert result.wavelength_nm == 550
    np.testing.assert_array_equal(result.grid.latitude_deg, [51, 50])
    np.testing.assert_array_equal(result.grid.longitude_deg, [10, 11])
    np.testing.assert_array_equal(result.optical_depth, [[np.nan, 0], [0.125, 1.5]])
    np.testing.assert_array_equal(result.single_scattering_albedo, [[0.5, 1], [np.nan, 0.25]])
    np.testing.assert_array_equal(result.asymmetry_factor, [[-0.5, np.nan], [0, 0.75]])
    np.testing.assert_array_equal(result.valid["aod550"], [[False, True], [True, True]])
    np.testing.assert_array_equal(result.valid["ssa550"], [[True, True], [False, True]])
    np.testing.assert_array_equal(result.valid["asymmetry550"], [[True, False], [True, True]])


def test_no_cross_cycle_or_cross_lead_fill(tmp_path: Path) -> None:
    path = tmp_path / "partial.grib"
    path.write_bytes(
        b"".join(_message(p, 0, v) for p, v in FIELDS.items())
        + _message(210207, 12, FIELDS[210207])
        + _message(215140, 12, FIELDS[215140])
        + _message(215158, 12, FIELDS[215158], step=6)
    )
    with pytest.raises(ValueError, match="missing.*asymmetry550"):
        read_cams_aerosol_optics(path, valid_time=VALID, cycle_time=NOON, wavelength_nm=550)


def test_exact_unique_selection(tmp_path: Path) -> None:
    path = tmp_path / "single.grib"
    path.write_bytes(b"".join(_message(p, 0, [0.5] * 4) for p in FIELDS))
    field = read_cams_aerosol_optics(path, valid_time=VALID, wavelength_nm=550)
    assert field.valid_time == VALID and field.valid["ssa550"].all()
    with pytest.raises(ValueError, match="timezone-aware"):
        read_cams_aerosol_optics(path, valid_time=VALID.replace(tzinfo=None), wavelength_nm=550)
    with pytest.raises(ValueError, match="550"):
        read_cams_aerosol_optics(path, valid_time=VALID, wavelength_nm=500)
    with pytest.raises(ValueError, match="no CAMS forecast"):
        read_cams_aerosol_optics(path, valid_time=NOON, wavelength_nm=550)


@pytest.mark.parametrize(
    "problem", ["duplicate", "different grids", "invalid physical", "eastward"]
)
def test_incompatible_fields(tmp_path: Path, problem: str) -> None:
    path = tmp_path / "bad.grib"
    extra = {"scanningMode": 128} if problem == "eastward" else {}
    fields = _message(210207, 0, FIELDS[210207], **extra)
    fields += {
        "duplicate": fields,
        "different grids": _message(
            215140, 0, FIELDS[215140], latitudeOfFirstGridPointInDegrees=52
        ),
        "invalid physical": _message(215140, 0, [1.5] * 4),
        "eastward": b"",
    }[problem]
    path.write_bytes(fields)
    with pytest.raises(ValueError, match=problem):
        read_cams_aerosol_optics(path, valid_time=VALID, wavelength_nm=550)


def test_single_property_subset_mask_and_replay(tmp_path: Path) -> None:
    path = tmp_path / "aod.grib"
    path.write_bytes(_message(210207, 12, FIELDS[210207]))
    source = CAMSOpticsSource(path)
    (field,) = source.inspect()
    assert (field.name, field.cycle_time, field.valid_time, field.wavelength_nm) == (
        "aod550",
        NOON,
        VALID,
        550,
    )
    aod = ColumnProperty.OPTICAL_DEPTH
    sample = source.column_optics(quantity=aod, valid_time=VALID, wavelength_nm=550)
    assert sample.valid_time == VALID and sample.quantity == ColumnProperty.OPTICAL_DEPTH
    assert not sample.valid[0, 0] and np.isnan(sample.values[0, 0])
    assert sample.valid[0, 1] and sample.values[0, 1] == 0
    assert not sample.valid.flags.writeable and not sample.values.flags.writeable
    assert (
        FixedColumnOpticsSource(sample).column_optics(
            quantity=aod, valid_time=VALID, wavelength_nm=550
        )
        is sample
    )
    with pytest.raises(MissingCapability):
        source.column_optics(
            quantity=ColumnProperty.SINGLE_SCATTERING_ALBEDO, valid_time=VALID, wavelength_nm=550
        )
    for reader in (source, FixedColumnOpticsSource(sample)):
        with pytest.raises(MissingCapability):
            reader.column_optics(quantity=aod, valid_time=VALID, wavelength_nm=555)
