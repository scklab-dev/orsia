"""Validate the pressure and collocation contracts without local file decoders."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from orsia_atmosphere import (
    GasFraction,
    PressureGasProfile,
    PressureProfile,
    collocate_gas_fractions,
    hydrostatic_atmosphere,
)
from orsia_foundations import GeographicPoint
from orsia_foundations.species import GasSpecies

TIME = datetime(2021, 2, 3, 3, tzinfo=UTC)


def test_gas_fraction_compares_by_identity_and_snapshots_values() -> None:
    values = np.array([0.0004, 0.0005], dtype=np.float64)
    fraction = GasFraction(values, "dry_air_mole")
    other = replace(fraction, values=values.copy())

    assert fraction.values is not values and not fraction.values.flags.writeable
    assert fraction != other
    with pytest.raises(TypeError, match="unhashable"):
        hash(fraction)


def test_gas_profile_owns_aligned_fields_and_reuses_fraction_convention() -> None:
    p = np.array([100000.0, 50000.0], dtype=np.float64)
    values = np.array([0.0004, 0.0005], dtype=np.float64)
    fractions = {GasSpecies("CO2"): GasFraction(values, "dry_air_mole")}
    composition = PressureGasProfile(
        p, fractions, valid_time=TIME, location=GeographicPoint(50.5, 350.5)
    )
    p[:] = 1
    values[:] = 0
    fractions.clear()

    assert not composition.pressure_pa.flags.writeable
    assert not composition.gas_fractions[GasSpecies("CO2")].values.flags.writeable
    weather = PressureProfile(
        np.array([100000.0, 50000.0], dtype=np.float64),
        np.array([280.0, 250.0], dtype=np.float64),
        np.array([0.01, 0], dtype=np.float64),
    )
    same_instant = TIME.astimezone(timezone(timedelta(hours=2)))
    weather = replace(weather, valid_time=same_instant, location=GeographicPoint(50.5, -9.5))
    assert weather.valid_time is not None and weather.valid_time.tzinfo is UTC
    fraction = collocate_gas_fractions(composition, weather).gas_fractions[GasSpecies("CO2")]
    np.testing.assert_array_equal(fraction.values, [0.0004, 0.0005])
    assert fraction.convention == "dry_air_mole" and fraction.molar_mass_kg_mol is None


def test_reject_mismatched_samples_and_pressure_extrapolation() -> None:
    weather = PressureProfile(
        np.array([100000.0, 50000.0], dtype=np.float64),
        np.array([280.0, 250.0], dtype=np.float64),
        np.array([0.01, 0], dtype=np.float64),
    )
    composition = PressureGasProfile(
        weather.pressure_pa,
        {GasSpecies("CO2"): GasFraction(np.full(2, 0.0004, dtype=np.float64), "dry_air_mole")},
        valid_time=TIME,
        location=GeographicPoint(50.5, 350.5),
    )
    located = replace(weather, valid_time=TIME, location=GeographicPoint(50.5, 350.5))
    with pytest.raises(ValueError, match="together"):
        replace(located, location=None)
    with pytest.raises(ValueError, match="together"):
        replace(located, valid_time=None)
    for mismatch in (
        weather,
        replace(located, valid_time=TIME + timedelta(hours=1)),
        replace(located, location=GeographicPoint(50, 350.5)),
        replace(located, location=GeographicPoint(50.5, 0)),
    ):
        with pytest.raises(ValueError, match="same valid time and point"):
            collocate_gas_fractions(composition, mismatch)
    for pressure in (
        np.array([101000.0, 50000.0], dtype=np.float64),
        np.array([100000.0, 49000.0], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="select the overlap"):
            collocate_gas_fractions(composition, replace(located, pressure_pa=pressure))


def test_reject_gas_data_that_cannot_form_a_common_profile() -> None:
    p = np.array([100000.0, 50000.0], dtype=np.float64)
    fraction = GasFraction(np.zeros(2, dtype=np.float64), "dry_air_mole")
    for fractions, message in (
        ({}, "at least one"),
        ({GasSpecies("H2O"): fraction}, "no H2O"),
        ({GasSpecies("CO2"): replace(fraction, values=np.zeros(1, dtype=np.float64))}, "aligned"),
    ):
        with pytest.raises(ValueError, match=message):
            PressureGasProfile(p, fractions, valid_time=TIME, location=GeographicPoint(50.5, 350.5))


def test_float32_collocation_handles_knots_closer_than_logarithm_rounding() -> None:
    low = np.float32(100_000)
    mid = np.nextafter(low, np.float32(np.inf))
    high = np.nextafter(mid, np.float32(np.inf))
    assert np.log(low) == np.log(high)
    co2 = GasSpecies("CO2")
    fractions = GasFraction(np.array([0.25, 0.125], dtype=np.float32), "dry_air_mole")
    composition = PressureGasProfile(
        np.array([high, low], dtype=np.float32),
        {co2: fractions},
        valid_time=TIME,
        location=GeographicPoint(50.5, 350.5),
    )
    weather = PressureProfile(
        np.array([mid], dtype=np.float32), np.full(1, 280, np.float32), np.zeros(1, np.float32)
    )
    result = (
        collocate_gas_fractions(
            composition, replace(weather, valid_time=TIME, location=GeographicPoint(50.5, 350.5))
        )
        .gas_fractions[co2]
        .values
    )
    assert result.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(result, [0.1875], rtol=2 * float(np.finfo(np.float32).eps))


def test_float32_collocation_retains_small_weight_near_high_pressure() -> None:
    co2 = GasSpecies("CO2")
    point = GeographicPoint(50.5, 350.5)
    fraction = GasFraction(np.array([0, 0.0004], dtype=np.float32), "dry_air_mole")
    composition = PressureGasProfile(
        np.array([100000.015625, 30000], dtype=np.float32),
        {co2: fraction},
        valid_time=TIME,
        location=point,
    )
    weather = PressureProfile(
        np.array([100000], dtype=np.float32),
        np.full(1, 280, np.float32),
        np.zeros(1, np.float32),
        valid_time=TIME,
        location=point,
    )
    expected = 0.0004 * np.log1p(0.015625 / 100000) / np.log(100000.015625 / 30000)
    actual = collocate_gas_fractions(composition, weather).gas_fractions[co2].values
    np.testing.assert_allclose(actual, [expected], rtol=2e-6, atol=0)


def test_collocation_on_a_single_knot_owns_result() -> None:
    co2 = GasSpecies("CO2")
    pressure = np.array([100_000.0], dtype=np.float64)
    composition = PressureGasProfile(
        pressure,
        {co2: GasFraction(np.array([0.125], dtype=np.float64), "dry_air_mole")},
        valid_time=TIME,
        location=GeographicPoint(50.5, 350.5),
    )
    weather = PressureProfile(
        pressure, np.array([280.0], dtype=np.float64), np.zeros(1, dtype=np.float64)
    )
    values = (
        collocate_gas_fractions(
            composition, replace(weather, valid_time=TIME, location=GeographicPoint(50.5, 350.5))
        )
        .gas_fractions[co2]
        .values
    )
    assert not values.flags.writeable
    np.testing.assert_array_equal(values, [0.125])


@pytest.mark.parametrize(
    ("value", "convention", "mass", "message"),
    [
        (-0.01, "dry_air_mole", None, "in \\[0, 1\\]"),
        (0.001, "dry_air_mass", None, "positive molar mass"),
        (0.001, "dry_air_mass", 0.0, "positive molar mass"),
        (0.001, "total_air_mole", 0.044, "omit the molar mass"),
        (0.001, "volume", None, "unsupported gas fraction convention"),
    ],
)
def test_fraction_basis_validation(value, convention, mass, message):
    with pytest.raises(ValueError, match=message):
        GasFraction(np.array([value], dtype=np.float64), convention, mass)


def test_hydrostatic_requires_equal_pressure_axis_and_compatible_known_points():
    p = np.array([100_000, 80_000], dtype=np.float64)
    weather = PressureProfile(
        p,
        np.full_like(p, 280),
        np.zeros_like(p),
        valid_time=TIME,
        location=GeographicPoint(50.5, 350.5),
    )
    fractions = {GasSpecies("CO2"): GasFraction(np.full_like(p, 0.00042), "dry_air_mole")}
    composition = PressureGasProfile(
        p, fractions, valid_time=TIME, location=GeographicPoint(50.5, 350.5)
    )
    shifted = replace(composition, pressure_pa=p + 10)
    later = replace(composition, valid_time=TIME + timedelta(hours=1))
    for inconsistent, message in [(shifted, "pressure axis"), (later, "same valid time")]:
        with pytest.raises(ValueError, match=message):
            hydrostatic_atmosphere(
                weather, p, bottom_altitude_m=0, gravity_m_s2=9.81, composition=inconsistent
            )
    aligned = collocate_gas_fractions(composition, weather)
    assert aligned.valid_time == TIME and aligned.location == weather.location
    np.testing.assert_array_equal(aligned.pressure_pa, weather.pressure_pa)
    with pytest.raises(ValueError, match="same valid time"):
        collocate_gas_fractions(replace(composition, valid_time=None, location=None), weather)
