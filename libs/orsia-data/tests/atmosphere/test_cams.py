"""Check ADS-layout EGG4 decoding and collocated dry-air composition assembly."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import h5netcdf
import numpy as np
import pytest

from orsia_atmosphere import (
    PressureGasProfile,
    PressureProfile,
    collocate_gas_fractions,
    hydrostatic_atmosphere,
)
from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere import (
    EGG4Source,
    sample_cams_egg4_gas_profile,
)
from orsia_data.sources.atmosphere import FixedCompositionSource
from orsia_foundations import GeographicPoint
from orsia_foundations.constants import MOLAR_MASS_DRY_AIR_KG_MOL
from orsia_foundations.species import GasSpecies

TIME = datetime(2021, 2, 3, 3, tzinfo=UTC)


def write_cams(
    path: Path,
    *,
    names: tuple[str, ...] = ("co2", "ch4"),
    sign: float = 1,
    low_level: int = 500,
    units: str = "kg kg**-1",
) -> None:
    axes = {
        "valid_time": ([0, 6], "hours since 2021-02-03"),
        "pressure_level": ([low_level, 1000], "hPa"),
        "latitude": ([51, 50], "degrees_north"),
        "longitude": ([350, 351], "degrees_east"),
    }
    with h5netcdf.File(path, "w") as f:
        f.dimensions = {name: len(values) for name, (values, _) in axes.items()}
        for name, (values, unit) in axes.items():
            f.create_variable(name, (name,), data=np.asarray(values)).attrs["units"] = unit
        f.create_variable("expver", ("valid_time",), data=np.array([b"0001", b"0001"]))
        field = np.broadcast_to(
            np.array([0.0006, 0.0008], dtype=np.float64)[None, :, None, None], (2, 2, 2, 2)
        )
        for name in names:
            f.create_variable(name, tuple(axes), data=sign * field).attrs["units"] = units


def load(path: Path):
    return sample_cams_egg4_gas_profile(path, valid_time=TIME, location=GeographicPoint(50.5, -9.5))


def test_egg4_interpolation_and_hydrostatic_basis(tmp_path: Path) -> None:
    path = tmp_path / "cams.nc"
    write_cams(path)
    cams = load(path)
    assert cams.valid_time == TIME
    assert cams.location == GeographicPoint(50.5, -9.5)
    np.testing.assert_array_equal(cams.pressure_pa, [100000, 50000])
    assert tuple(cams.gas_fractions) == (GasSpecies("CO2"), GasSpecies("CH4"))
    assert cams.gas_fractions[GasSpecies("CO2")].convention == "dry_air_mass"
    assert cams.gas_fractions[GasSpecies("CH4")].molar_mass_kg_mol == 0.0160425
    np.testing.assert_allclose(cams.gas_fractions[GasSpecies("CO2")].values, [0.0008, 0.0006])
    p = np.array([100000, np.sqrt(100000 * 50000), 50000], dtype=np.float64)
    weather = PressureProfile(
        p,
        np.array([290.0, 250.0, 230.0], dtype=np.float64),
        np.array([0.1, 0.04, 0.0], dtype=np.float64),
    )
    local_weather = replace(weather, valid_time=TIME, location=GeographicPoint(50.5, 350.5))
    ratios = collocate_gas_fractions(cams, local_weather)
    assert ratios.gas_fractions[GasSpecies("CO2")].convention == "dry_air_mass"
    np.testing.assert_allclose(
        ratios.gas_fractions[GasSpecies("CO2")].values, [0.0008, 0.0007, 0.0006]
    )
    column = hydrostatic_atmosphere(
        local_weather,
        p,
        bottom_altitude_m=50,
        gravity_m_s2=9.81,
        composition=ratios,
    )
    expected = 0.0008 * MOLAR_MASS_DRY_AIR_KG_MOL / 0.0440095
    dry, gases = column.column_amounts()
    assert gases[column.species.index(GasSpecies("CO2"))] / dry < expected
    co2 = ratios.gas_fractions[GasSpecies("CO2")]
    constant = replace(co2, values=np.full(3, 0.0008, dtype=np.float64))
    column = hydrostatic_atmosphere(
        weather,
        p,
        bottom_altitude_m=50,
        gravity_m_s2=9.81,
        composition=PressureGasProfile(p, {GasSpecies("CO2"): constant}),
    )
    dry, gases = column.column_amounts()
    assert gases[column.species.index(GasSpecies("CO2"))] / dry == pytest.approx(expected)


def test_egg4_subset(tmp_path: Path) -> None:
    path = tmp_path / "cams.nc"
    write_cams(path, names=("ch4",))
    cams = load(path)
    assert tuple(cams.gas_fractions) == (GasSpecies("CH4"),)
    single = sample_cams_egg4_gas_profile(
        path, valid_time=TIME, location=GeographicPoint(50.5, -9.5), dtype=np.float32
    )
    assert single.pressure_pa.dtype == single.gas_fractions[GasSpecies("CH4")].values.dtype
    assert single.pressure_pa.dtype == np.float32


@pytest.mark.parametrize(
    "name,value,match",
    [
        ("names", (), "co2 or ch4"),
        ("sign", -1, "nonnegative"),
        ("low_level", 0, "positive"),
        ("units", "m", "units"),
    ],
)
def test_egg4_invalid_data(tmp_path: Path, name, value, match: str) -> None:
    path = tmp_path / "cams.nc"
    write_cams(path, **{name: value})
    with pytest.raises(ValueError, match=match):
        load(path)


def test_egg4_invalid_selection(tmp_path: Path) -> None:
    p = tmp_path / "cams.nc"
    with pytest.raises(ValueError, match="timezone"):
        sample_cams_egg4_gas_profile(
            p, valid_time=TIME.replace(tzinfo=None), location=GeographicPoint(50, 0)
        )


def test_typed_species_only_and_in_memory_selection(tmp_path: Path) -> None:
    path = tmp_path / "tracers.nc"
    write_cams(path)
    source = EGG4Source(path)
    valid_time = TIME
    assert source.inspect().available == ("co2", "ch4")
    with h5netcdf.File(path, "a") as f:
        f.variables["ch4"][:] = -1
    gas = GasSpecies("CO2")
    sample = source.composition_profile(
        valid_time=valid_time, location=GeographicPoint(50.5, -9.5), species=gas
    )
    assert set(sample.gas_fractions) == {gas}
    assert sample.gas_fractions[gas].convention == "dry_air_mass"
    with pytest.raises(InconsistentProduct):
        source.composition_profile(
            valid_time=valid_time, location=GeographicPoint(50.5, -9.5), species=GasSpecies("CH4")
        )
    with pytest.raises(MissingCapability, match="O3"):
        source.composition_profile(
            valid_time=valid_time, location=GeographicPoint(50.5, -9.5), species=GasSpecies("O3")
        )
    assert (
        FixedCompositionSource(sample).composition_profile(
            valid_time=valid_time, location=GeographicPoint(50.5, -9.5), species=gas
        )
        is sample
    )
    with pytest.raises(MissingCapability):
        FixedCompositionSource(sample).composition_profile(
            valid_time=valid_time, location=GeographicPoint(50.5, -9.5), species=GasSpecies("CH4")
        )
