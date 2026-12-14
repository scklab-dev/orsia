"""Exercise both provider profiles with locally encoded GRIB2 messages."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import eccodes as ec
import numpy as np
import pytest

from orsia_atmosphere import ground_pressure_profile, hydrostatic_atmosphere
from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere import ForecastSource, sample_forecast_thermodynamic_profile
from orsia_data.sources.atmosphere import (
    FixedPressureSource,
    PressureProfileSource,
)
from orsia_foundations import GeographicPoint

CYCLE = datetime(2025, 6, 1, tzinfo=UTC)
LEAD = timedelta(hours=3)


def message(
    centre: int, parameter: str, level: int, values: list[float], **overrides: Any
) -> bytes:
    handle = ec.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        ec.codes_set_key_vals(
            handle,
            {
                "centre": centre,
                "shortName": parameter,
                "level": level,
                "dataDate": 20250601,
                "dataTime": 0,
                "forecastTime": 3,
                "Ni": 2,
                "Nj": 2,
                "latitudeOfFirstGridPointInDegrees": 51,
                "longitudeOfFirstGridPointInDegrees": 10,
                "latitudeOfLastGridPointInDegrees": 50,
                "longitudeOfLastGridPointInDegrees": 11,
                "iDirectionIncrementInDegrees": 1,
                "jDirectionIncrementInDegrees": 1,
                **overrides,
            },
        )
        ec.codes_set_values(handle, values)
        if centre == 98:
            ec.codes_set_key_vals(
                handle,
                {
                    "setLocalDefinition": 1,
                    "localDefinitionNumber": 1,
                    "marsClass": "od",
                    "marsStream": "oper",
                    "marsType": "fc",
                },
            )
        return ec.codes_get_message(handle)
    finally:
        ec.codes_release(handle)


def read(path: Path, **kwargs: Any):
    selection: dict[str, Any] = {
        "product": "noaa-gfs",
        "cycle_time": CYCLE,
        "lead_time": LEAD,
        "location": GeographicPoint(50.5, 10.25),
        **kwargs,
    }
    return sample_forecast_thermodynamic_profile(path, **selection)


@pytest.mark.parametrize("product,centre", [("noaa-gfs", 7), ("ecmwf-ifs-open-data", 98)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pressure_pairing_interpolation_and_ground_column(
    tmp_path: Path, product: Literal["noaa-gfs", "ecmwf-ifs-open-data"], centre: int, dtype
) -> None:
    path = tmp_path / "fields.grib2"
    contents = b"".join(
        [
            message(centre, "t", 850, [1] * 4, forecastTime=6),
            message(centre, "t", 500, [1] * 4, dataTime=600),
            message(centre, "u", 700, [1] * 4),
            message(centre, "2t", 2, [1] * 4),
            message(centre, "q", 1000, [0.01, 0.02, 0.03, 0.04]),
            message(centre, "t", 850, [240, 250, 260, 270]),
            message(centre, "t", 1000, [280, 290, 300, 310]),
            message(centre, "q", 850, [0.002] * 4),
        ]
    )
    path.write_bytes(contents)
    profile = read(
        path,
        product=product,
        cycle_time=CYCLE.astimezone(timezone(timedelta(hours=-4))),
        dtype=dtype,
    )
    assert profile.valid_time == CYCLE + LEAD
    assert profile.location == GeographicPoint(50.5, 10.25)
    assert profile.pressure_pa.dtype == profile.temperature_k.dtype == dtype
    assert profile.specific_humidity_kg_kg.dtype == dtype
    np.testing.assert_array_equal(profile.pressure_pa, [100000, 85000])
    np.testing.assert_allclose(profile.temperature_k, [292.5, 252.5])
    np.testing.assert_allclose(profile.specific_humidity_kg_kg, [0.0225, 0.002], atol=1e-8)
    ground = ground_pressure_profile(
        profile,
        surface_pressure_pa=90000,
        surface_temperature_k=277,
        surface_specific_humidity_kg_kg=0.01,
    )
    assert ground.valid_time == profile.valid_time
    assert ground.location == profile.location
    column = hydrostatic_atmosphere(
        ground,
        ground.pressure_pa,
        bottom_altitude_m=42,
        gravity_m_s2=9.81,
    )
    assert column.altitude_boundaries_m[0] == 42
    assert column.gas_molecules_m2.dtype == dtype
    assert column.dry_air_molecules_m2[0] > 0
    assert path.read_bytes() == contents


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"product": "other"}, "product"),
        ({"product": "ecmwf-ifs-open-data"}, "paired"),
        ({"cycle_time": CYCLE.replace(tzinfo=None)}, "timezone-aware"),
        ({"cycle_time": CYCLE.replace(second=1)}, "paired"),
        ({"cycle_time": CYCLE.replace(microsecond=1)}, "whole seconds"),
        ({"cycle_time": datetime.max.replace(tzinfo=UTC, microsecond=0)}, "date value"),
        ({"lead_time": -LEAD}, "nonnegative"),
        ({"lead_time": timedelta(microseconds=1)}, "whole seconds"),
        ({"lead_time": timedelta()}, "paired"),
        ({"location": GeographicPoint(49, 10.25)}, "latitude.*coverage"),
        ({"location": GeographicPoint(50.5, 9)}, "longitude.*coverage"),
    ],
)
def test_reject_selection(tmp_path: Path, overrides: dict[str, Any], match: str) -> None:
    path = tmp_path / "fields.grib2"
    path.write_bytes(message(7, "t", 500, [270] * 4) + message(7, "q", 500, [0.01] * 4))
    with pytest.raises(ValueError, match=match):
        read(path, **overrides)


@pytest.mark.parametrize(
    "kind,match",
    [
        ("unpaired", "paired"),
        ("duplicate", "duplicate"),
        ("different", "different GRIB grids"),
        ("missing", "missing sample"),
        ("temperature", "positive"),
        ("humidity", "humidity"),
        ("scan", "scan mode"),
    ],
)
def test_reject_fields(tmp_path: Path, kind: str, match: str) -> None:
    path = tmp_path / "fields.grib2"
    t = message(7, "t", 500, [270] * 4)
    q = message(7, "q", 500, [0.001] * 4)
    match kind:
        case "unpaired":
            q = message(7, "q", 850, [0.001] * 4)
        case "duplicate":
            q += q
        case "different":
            q = message(7, "q", 500, [0.001] * 4, iDirectionIncrementInDegrees=2)
        case "missing":
            q = message(7, "q", 500, [0.001, 9999, 0.002, 0.003], bitmapPresent=1)
        case "temperature":
            t = message(7, "t", 500, [270, -1, 280, 290])
        case "humidity":
            q = message(7, "q", 500, [0.001, -0.001, 0.002, 0.003])
        case "scan":
            t = message(7, "t", 500, [270] * 4, jPointsAreConsecutive=1)
    path.write_bytes(t + q)
    with pytest.raises(ValueError, match=match):
        read(path)


def test_seam_and_native_read_concurrency(tmp_path: Path) -> None:
    path = tmp_path / "fields.grib2"
    grid = {
        "Ni": 4,
        "longitudeOfFirstGridPointInDegrees": 0,
        "longitudeOfLastGridPointInDegrees": 270,
        "iDirectionIncrementInDegrees": 90,
    }
    path.write_bytes(
        message(7, "t", 500, [280, 300, 300, 260] * 2, **grid)
        + message(7, "q", 500, [0.001] * 8, **grid)
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        east = pool.submit(read, path, location=GeographicPoint(50, -45))
        west = pool.submit(read, path, location=GeographicPoint(51, 0))
        for future, temp, location in [
            (east, 270, GeographicPoint(50, -45)),
            (west, 280, GeographicPoint(51, 0)),
        ]:
            profile = future.result()
            assert profile.temperature_k[0] == temp and profile.location == location


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "absent.grib2")


def test_exact_decimal_point_excludes_missing_neighbour(tmp_path: Path) -> None:
    path = tmp_path / "fields.grib2"
    grid = {
        "longitudeOfLastGridPointInDegrees": 10.1,
        "iDirectionIncrementInDegrees": 0.1,
        "latitudeOfLastGridPointInDegrees": 50.9,
        "jDirectionIncrementInDegrees": 0.1,
        "bitmapPresent": 1,
    }
    path.write_bytes(
        message(7, "t", 500, [9999, 9999, 9999, 280], **grid)
        + message(7, "q", 500, [9999, 9999, 9999, 0.001], **grid)
    )
    p = read(path, location=GeographicPoint(50.9, 10.1))
    assert p.temperature_k[0] == 280
    assert p.location == GeographicPoint(50.9, 10.1)


def test_substitutable_gfs_ifs_and_memory(tmp_path: Path) -> None:
    valid_time = CYCLE + LEAD

    def evaluate(source: PressureProfileSource):
        sample = source.pressure_profile(
            valid_time=valid_time, location=GeographicPoint(50.5, 10.25)
        )
        assert sample.valid_time == valid_time
        assert sample.location == GeographicPoint(50.5, 10.25)
        assert sample.pressure_pa.tolist() == [100000, 85000]
        assert sample.temperature_k.dtype == np.float32
        column = hydrostatic_atmosphere(
            sample, sample.pressure_pa, bottom_altitude_m=0, gravity_m_s2=9.81
        )
        assert column.dry_air_molecules_m2[0] > 0
        return sample

    cases: tuple[tuple[int, Literal["noaa-gfs", "ecmwf-ifs-open-data"], int], ...] = (
        (7, "noaa-gfs", 282),
        (98, "ecmwf-ifs-open-data", 285),
    )
    for centre, product, base in cases:
        path = tmp_path / product
        path.write_bytes(
            b"".join(
                message(centre, name, level, [value] * 4)
                for level in (850, 1000)
                for name, value in [("t", base), ("q", 0.001)]
            )
        )
        source = ForecastSource(path, product, dtype=np.float32)
        fields = source.inspect()
        assert [f.name for f in fields] == ["t", "q", "t", "q"]
        assert fields[0].latitude_deg == (51, 50) and fields[0].pressure_pa == 85000
        result = evaluate(source)
        assert result.temperature_k.tolist() == [base, base]
        assert fields[0].cycle_time == CYCLE
        with pytest.raises(ValueError, match="point"):
            FixedPressureSource(replace(result, valid_time=None, location=None))
        path.unlink()
        assert evaluate(FixedPressureSource(result)) is result
        with pytest.raises(MissingCapability):
            FixedPressureSource(result).pressure_profile(
                valid_time=CYCLE, location=GeographicPoint(50.5, 10.25)
            )


def test_exact_cycle_or_ambiguity_and_inconsistent_levels(tmp_path: Path) -> None:
    path = tmp_path / "cycles.grib2"
    valid_time = CYCLE + 2 * LEAD
    source = ForecastSource(path, "noaa-gfs")
    path.write_bytes(
        b"".join(
            message(7, name, 850, [value] * 4, dataTime=hour * 100, forecastTime=6 - hour)
            for hour in (0, 6)
            for name, value in [("t", 270 + hour), ("q", 0.002)]
        )
    )
    with pytest.raises(AmbiguousSelection, match="cycles"):
        source.pressure_profile(valid_time=valid_time, location=GeographicPoint(51, 10))
    with pytest.raises(MissingCapability):
        source.pressure_profile(valid_time=CYCLE, location=GeographicPoint(51, 10))
    result = ForecastSource(path, "noaa-gfs", cycle_time=CYCLE).pressure_profile(
        valid_time=valid_time, location=GeographicPoint(51, 10)
    )
    assert result.temperature_k[0] == 270
    path.write_bytes(
        message(7, "t", 850, [270] * 4, forecastTime=6)
        + message(7, "q", 700, [0.001] * 4, forecastTime=6)
    )
    with pytest.raises(InconsistentProduct, match="unpaired"):
        source.pressure_profile(valid_time=valid_time, location=GeographicPoint(51, 10))
