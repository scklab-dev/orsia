from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import h5netcdf
import h5py
import numpy as np
import pytest

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere import (
    ERA5PressureSource,
    ERA5SurfaceSource,
    sample_era5_surface_fields,
    sample_era5_thermodynamic_profile,
)
from orsia_data.sources.atmosphere import (
    FixedPressureSource,
    FixedSurfaceSource,
    PressureProfileSource,
    SurfaceQuantity,
)
from orsia_foundations import GeographicPoint

EPOCH = datetime(2024, 1, 1, tzinfo=UTC)


@pytest.fixture
def era5_file(tmp_path: Path) -> Path:
    path = tmp_path / "era5.nc"
    axes = {
        "valid_time": ("seconds since 2024-01-01", [3600, 0]),
        "pressure_level": ("hPa", [500, 800, 1000]),
        "latitude": ("degrees_north", [60, 56]),
        "longitude": ("degrees_east", [350, 354]),
    }
    with h5netcdf.File(path, "w", backend="h5py") as file:
        file.dimensions = {name: len(values) for name, (_, values) in axes.items()}
        for name, (unit, values) in axes.items():
            var = file.create_variable(name, (name,), dtype="i8", data=values)
            var.attrs["units"] = unit
        file.variables["valid_time"].attrs["calendar"] = "proleptic_gregorian"
        t = np.array([240, 270, 290], dtype=np.float64)[None, :, None, None]
        t = t + np.array([4, 0])[:, None, None, None]
        t = t + np.array([8, 0])[None, None, :, None] + np.array([0, 16])[None, None, None, :]
        temp = file.create_variable("t", tuple(axes), dtype="f4", fillvalue=np.nan, data=t)
        temp.attrs["units"] = "K"
        # Packed q has a different dimension order from t.
        q = ((t - 200) * 2).astype(np.int16).transpose(3, 2, 0, 1)
        humid = file.create_variable(
            "q",
            ("longitude", "latitude", "valid_time", "pressure_level"),
            dtype="i2",
            fillvalue=-32767,
            data=q,
        )
        humid.attrs.update(
            units="kg kg**-1",
            scale_factor=0.00005,
            add_offset=0.001,
            valid_range=np.array([0, 1000], dtype=np.int16),
        )
        versions = file.create_variable("expver", ("valid_time",), dtype=h5py.string_dtype())
        versions[:] = ["0005", "0001"]
    return path


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interpolates_only_nonpressure_axes_and_preserves_support(era5_file: Path, dtype):
    requested = datetime(2024, 1, 1, 2, 15, tzinfo=timezone(timedelta(hours=2)))
    profile = sample_era5_thermodynamic_profile(
        era5_file,
        valid_time=requested,
        location=GeographicPoint(57, -7),
        dtype=dtype,
    )
    assert profile.pressure_pa.dtype == profile.temperature_k.dtype == dtype
    assert profile.specific_humidity_kg_kg.dtype == dtype
    np.testing.assert_array_equal(profile.pressure_pa, [100000, 80000, 50000])
    np.testing.assert_allclose(profile.temperature_k, [305, 285, 255], rtol=0, atol=1e-12)
    np.testing.assert_allclose(profile.specific_humidity_kg_kg, [0.0115, 0.0095, 0.0065], rtol=2e-7)
    assert profile.valid_time == EPOCH + timedelta(minutes=15)
    assert profile.location == GeographicPoint(57, -7)


def test_exact_sample_does_not_read_invalid_neighbours(era5_file: Path):
    with h5netcdf.File(era5_file, "a", backend="h5py") as file:
        file.variables["t"][0, :, :, :] = np.nan
    profile = sample_era5_thermodynamic_profile(
        era5_file,
        valid_time=EPOCH,
        location=GeographicPoint(60, 354),
    )
    np.testing.assert_array_equal(profile.temperature_k, [314, 294, 264])


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ({"location": GeographicPoint(55, 350)}, "latitude.*outside"),
        ({"location": GeographicPoint(60, -5)}, "longitude.*outside"),
        ({"valid_time": EPOCH + timedelta(hours=2)}, "valid_time.*outside"),
        ({"valid_time": EPOCH.replace(tzinfo=None)}, "timezone-aware"),
    ],
)
def test_rejects_unsupported_selection(era5_file: Path, query: dict, message: str):
    kwargs = {"valid_time": EPOCH, "location": GeographicPoint(60, 350)}
    kwargs.update(query)
    with pytest.raises(ValueError, match=message):
        sample_era5_thermodynamic_profile(era5_file, **kwargs)


@pytest.mark.parametrize(
    ("var", "attr", "value", "message"),
    [
        ("t", "units", "degrees_C", "units for /t"),
        ("q", "units", "g/kg", "units for /q"),
        ("q", "missing_value", -100, "/q.*missing"),  # Decodes to an admissible q.
        ("q", "valid_max", 100, "/q.*valid_max"),
        ("q", "valid_range", [0], "/q.*invalid valid_range"),
        ("q", "_Unsigned", "true", "/q.*storage"),
        ("q", "scale_factor", [0.01, 0.02], "/q.*scale_factor"),
        ("q", "add_offset", 1e308, "/q.*specific humidity|specific humidity"),
        ("q", "scale_factor", 1e308, "/q.*nonfinite decoded"),
        ("valid_time", "calendar", "360_day", "unsupported calendar"),
        ("valid_time", "units", "months since 2024-01-01", "unsupported units"),
        ("valid_time", "units", "hours since arbitrary", "invalid reference time"),
        ("pressure_level", "units", "m", "pressure_level"),
        ("latitude", "units", "degrees_east", "latitude"),
    ],
)
def test_rejects_invalid_metadata_or_packed_samples(
    era5_file: Path, var: str, attr: str, value: object, message: str
):
    with h5netcdf.File(era5_file, "a", backend="h5py") as file:
        file.variables[var].attrs[attr] = value
        if attr == "missing_value":
            file.variables["q"][0, 0, 1, 0] = value
            del file.variables["q"].attrs["valid_range"]
    with pytest.raises(ValueError, match=message) as raised:
        sample_era5_thermodynamic_profile(
            era5_file, valid_time=EPOCH, location=GeographicPoint(60, 350)
        )
    assert str(era5_file) in str(raised.value)


@pytest.mark.parametrize(
    ("var", "index", "value", "message"),
    [
        ("q", (0, 0, 0, 0), -32767, "/q.*missing"),
        ("q", (0, 0, 0, 0), -30, "specific humidity"),
        ("t", (0, 0, 0, 0), -1, "temperature"),
        ("latitude", 0, 91, "latitude coordinate"),
        ("longitude", 0, 354, "longitude must be strictly monotonic"),
        ("longitude", 0, -20, "spans more than 360 degrees"),
    ],
)
def test_rejects_invalid_support_even_when_averaging_could_hide_it(
    era5_file: Path,
    var: str,
    index: int | tuple[int, ...],
    value: int,
    message: str,
):
    with h5netcdf.File(era5_file, "a", backend="h5py") as file:
        file.variables[var][index] = value
        if message == "specific humidity":
            del file.variables["q"].attrs["valid_range"]
    with pytest.raises(ValueError, match=message):
        sample_era5_thermodynamic_profile(
            era5_file,
            valid_time=EPOCH + timedelta(minutes=30),
            location=GeographicPoint(58, 352),
        )


@pytest.mark.parametrize("layout", ["modern", "legacy", "missing_q", "bad_q_dims"])
def test_single_cell_layouts(tmp_path: Path, layout: str):
    path = tmp_path / "single_cell.nc"
    time, level = ("time", "level") if layout == "legacy" else ("valid_time", "pressure_level")
    with h5netcdf.File(path, "w", backend="h5py") as file:
        file.dimensions = {time: 1, level: 2, "latitude": 1, "longitude": 1}
        for name, unit, values in (
            (time, "hours since 1900-01-01 00:00:00.0", [1]),
            (level, "Pa", [100000, 90000]),
            ("latitude", "degrees_north", [3]),
            ("longitude", "degrees_east", [4]),
        ):
            file.create_variable(name, (name,), dtype="i4", data=values).attrs["units"] = unit
        dims = (time, level, "latitude", "longitude")
        file.create_variable("t", dims, data=np.full((1, 2, 1, 1), 280.0, dtype=np.float64)).attrs[
            "units"
        ] = "K"
        if layout == "bad_q_dims":
            file.create_variable("q", (level,), data=[0.0, 0.0]).attrs["units"] = "1"
        elif layout != "missing_q":
            file.create_variable("q", dims, data=np.zeros((1, 2, 1, 1), dtype=np.float64)).attrs[
                "units"
            ] = "1"
    requested = datetime(1900, 1, 1, 1, tzinfo=UTC)
    if layout in {"missing_q", "bad_q_dims"}:
        with pytest.raises(
            ValueError, match="missing required variable 'q'|q must have.*dimensions"
        ):
            sample_era5_thermodynamic_profile(
                path, valid_time=requested, location=GeographicPoint(3, 4)
            )
    else:
        profile = sample_era5_thermodynamic_profile(
            path,
            valid_time=requested,
            location=GeographicPoint(3, 4),
        )
        np.testing.assert_array_equal(profile.pressure_pa, [100000, 90000])


@pytest.mark.parametrize("ascending", [False, True])
def test_decimal_longitude_equivalents_use_the_same_native_support(tmp_path, ascending):
    path = tmp_path / "decimal_longitude.nc"
    longitude = [-0.1, 0.1] if ascending else [0.1, -0.1]
    with h5netcdf.File(path, "w", backend="h5py") as file:
        file.dimensions = {"valid_time": 2, "latitude": 1, "longitude": 2}
        for name, unit, values in (
            ("valid_time", "hours since 2024-01-01", [0, 1]),
            ("latitude", "degrees_north", [1]),
            ("longitude", "degrees_east", longitude),
        ):
            file.create_variable(name, (name,), data=values).attrs["units"] = unit
        file.create_variable("expver", ("valid_time",), data=[5, 1])
        sp = np.full((2, 1, 2), np.nan, dtype=np.float64)
        sp[:, 0, longitude.index(-0.1)] = [90000.0, 100000.0]
        file.create_variable("sp", ("valid_time", "latitude", "longitude"), data=sp).attrs[
            "units"
        ] = "Pa"
    valid_time = EPOCH + timedelta(minutes=30)
    for lon in (-0.1, 359.9):
        fields = sample_era5_surface_fields(
            path, valid_time=valid_time, location=GeographicPoint(1, lon)
        )
        assert fields["sp"] == 95000.0
    with pytest.raises(ValueError, match="longitude.*outside"):
        sample_era5_surface_fields(
            path, valid_time=valid_time, location=GeographicPoint(1, 359.89999)
        )


def test_missing_local_file_is_not_a_coverage_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        sample_era5_thermodynamic_profile(
            tmp_path / "missing.nc",
            valid_time=EPOCH,
            location=GeographicPoint(0, 0),
        )


@pytest.fixture
def era5_surface_file(tmp_path: Path) -> Path:
    path = tmp_path / "era5-surface.nc"
    with h5netcdf.File(path, "w", backend="h5py") as file:
        axes = {
            "valid_time": ("seconds since 2024-01-01", [3600, 0]),
            "latitude": ("degrees_north", [60, 56]),
            "longitude": ("degrees_east", [350, 354]),
        }
        file.dimensions = dict.fromkeys(axes, 2)
        for name, (unit, values) in axes.items():
            var = file.create_variable(name, (name,), dtype="i8", data=values)
            var.attrs["units"] = unit
        versions = file.create_variable("expver", ("valid_time",), dtype=h5py.string_dtype())
        versions[:] = ["0005", "0001"]
        sp = file.create_variable(
            "sp",
            ("longitude", "valid_time", "latitude"),
            dtype="i2",
            fillvalue=-32767,
            data=np.arange(8, dtype=np.int16).reshape((2, 2, 2)),
        )
        sp.attrs.update(units="Pa", scale_factor=100.0, add_offset=99000.0)
        z = file.create_variable(
            "z",
            ("valid_time", "latitude", "longitude"),
            dtype="f8",
            data=np.full((2, 2, 2), -100.0, dtype=np.float64),
        )
        z.attrs["units"] = "m**2 s**-2"
    return path


def test_surface_sampling_reuses_axes_and_packing(era5_surface_file):
    point = dict(valid_time=EPOCH + timedelta(minutes=30), location=GeographicPoint(58.0, -8.0))
    fields = sample_era5_surface_fields(era5_surface_file, **point, fields=("sp", "z"))
    assert fields == {"sp": 99350.0, "z": -100.0}
    assert sample_era5_surface_fields(era5_surface_file, **point) == {"sp": 99350.0}
    native = sample_era5_surface_fields(era5_surface_file, **point, dtype=np.float32)["sp"]
    assert isinstance(native, np.float32)
    assert native == pytest.approx(99350.0)


@pytest.mark.parametrize("fault", ["missing", "pressure", "units", "selection"])
def test_surface_rejects_invalid_inputs(era5_surface_file, fault):
    fields = ("sp", "sp") if fault == "selection" else ("sp",)
    with h5netcdf.File(era5_surface_file, "a", backend="h5py") as file:
        var = file.variables["sp"]
        if fault == "missing":
            var[:] = -32767
        elif fault == "pressure":
            var.attrs["add_offset"] = -99000.0
        elif fault == "units":
            var.attrs["units"] = "K"
    with pytest.raises(ValueError):
        sample_era5_surface_fields(
            era5_surface_file,
            valid_time=EPOCH,
            location=GeographicPoint(60.0, 350.0),
            fields=fields,
        )


def test_typed_reanalysis_coverage_selection_and_support(era5_file: Path) -> None:
    source = ERA5PressureSource(era5_file)
    inventory = source.inspect()
    assert inventory.times == (EPOCH + timedelta(hours=1), EPOCH)
    assert inventory.pressure_pa == (50000, 80000, 100000)
    assert inventory.available == ("t", "q") and not inventory.missing
    valid_time = EPOCH + timedelta(minutes=15)
    weather: PressureProfileSource = source
    sample = weather.pressure_profile(valid_time=valid_time, location=GeographicPoint(57, -7))
    np.testing.assert_array_equal(sample.temperature_k, [305, 285, 255])
    assert sample.location == GeographicPoint(57, -7)
    with pytest.raises(MissingCapability):
        FixedPressureSource(sample).pressure_profile(
            valid_time=valid_time, location=GeographicPoint(58, -7)
        )
    assert (
        FixedPressureSource(sample).pressure_profile(
            valid_time=valid_time, location=GeographicPoint(57, 353)
        )
        is sample
    )
    with pytest.raises(MissingCapability, match="outside"):
        source.pressure_profile(valid_time=EPOCH, location=GeographicPoint(45, -7))
    with h5py.File(era5_file, "a") as f:
        del f["q"]
    assert source.inspect().missing == ("q",)
    with pytest.raises(MissingCapability, match="q"):
        source.pressure_profile(valid_time=valid_time, location=GeographicPoint(57, -7))
    with h5py.File(era5_file, "a") as f:
        f["t"].attrs["units"] = "C"
    with pytest.raises(InconsistentProduct, match="units"):
        source.inspect()


def test_model_surface_quantity_and_memory(era5_surface_file: Path) -> None:
    source = ERA5SurfaceSource(era5_surface_file, dtype=np.float32)
    valid_time = EPOCH + timedelta(minutes=30)
    assert source.inspect().available == ("sp", "z")
    assert not source.inspect().pressure_pa
    sample = source.surface_field(
        valid_time=valid_time, location=GeographicPoint(58, -8), quantity=SurfaceQuantity.PRESSURE
    )
    assert isinstance(sample.value, np.float32) and sample.value == 99350
    assert sample.quantity == SurfaceQuantity.PRESSURE
    assert (
        FixedSurfaceSource(sample).surface_field(
            valid_time=valid_time,
            location=GeographicPoint(58, -8),
            quantity=SurfaceQuantity.PRESSURE,
        )
        is sample
    )
    with pytest.raises(MissingCapability):
        FixedSurfaceSource(sample).surface_field(
            valid_time=valid_time,
            location=GeographicPoint(58, -8),
            quantity=SurfaceQuantity.GEOPOTENTIAL,
        )
    assert (
        source.surface_field(
            valid_time=valid_time,
            location=GeographicPoint(58, -8),
            quantity=SurfaceQuantity.GEOPOTENTIAL,
        ).value
        == -100
    )
