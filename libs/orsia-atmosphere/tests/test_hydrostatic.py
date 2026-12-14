from typing import Any, Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from orsia_atmosphere import (
    GasFraction,
    PressureGasProfile,
    PressureProfile,
    hydrostatic_atmosphere,
)
from orsia_foundations.constants import (
    AVOGADRO_MOL1,
    GAS_CONSTANT_J_MOL_K,
    MOLAR_MASS_DRY_AIR_KG_MOL,
    MOLAR_MASS_WATER_KG_MOL,
)
from orsia_foundations.species import GasSpecies

GRAVITY = 9.7
CO2_MOLAR_MASS = 0.04401


def test_dry_isothermal_column_uses_target_pressure_and_altitude_anchor() -> None:
    knots = np.array([100_000.0, 70_000.0, 1_000.0], dtype=np.float64)
    target = np.array([90_000.0, 80_000.0, 5_000.0], dtype=np.float64)
    temperature = np.full(3, 270.0, dtype=np.float64)
    column = hydrostatic_atmosphere(
        PressureProfile(knots, temperature, np.zeros(3, dtype=np.float64)),
        target,
        bottom_altitude_m=-125.0,
        gravity_m_s2=GRAVITY,
    )
    temperature[:] = 300.0

    assert column.species == (GasSpecies("H2O"),)
    assert_allclose(column.pressure_pa, [85_000.0, 42_500.0])
    assert_allclose(column.temperature_k, [270.0, 270.0])
    mass = np.array([10_000.0, 75_000.0], dtype=np.float64) / GRAVITY
    assert_allclose(column.dry_air_molecules_m2, mass * AVOGADRO_MOL1 / MOLAR_MASS_DRY_AIR_KG_MOL)
    assert_allclose(column.gas_molecules_m2, np.zeros((2, 1), dtype=np.float64))
    assert_allclose(
        column.altitude_boundaries_m,
        -125.0
        + GAS_CONSTANT_J_MOL_K
        * 270.0
        / (MOLAR_MASS_DRY_AIR_KG_MOL * GRAVITY)
        * np.log(target[0] / target),
    )


@pytest.mark.parametrize(
    "convention", ["dry_air_mass", "total_air_mass", "dry_air_mole", "total_air_mole"]
)
def test_moist_isothermal_column_and_fraction_conventions(
    convention: Literal["dry_air_mass", "total_air_mass", "dry_air_mole", "total_air_mole"],
) -> None:
    knots = np.array([90_000.0, 55_000.0, 20_000.0], dtype=np.float64)
    q = 0.12
    temperature = 280.0
    air_mass = 70_000.0 / GRAVITY
    dry_moles = (1 - q) * air_mass / MOLAR_MASS_DRY_AIR_KG_MOL
    water_moles = q * air_mass / MOLAR_MASS_WATER_KG_MOL
    co2_moles = 0.001 * dry_moles
    fractions = {
        "dry_air_mass": co2_moles * CO2_MOLAR_MASS / ((1 - q) * air_mass),
        "total_air_mass": co2_moles * CO2_MOLAR_MASS / air_mass,
        "dry_air_mole": co2_moles / dry_moles,
        "total_air_mole": co2_moles / (dry_moles + water_moles),
    }
    column = hydrostatic_atmosphere(
        PressureProfile(
            knots, np.full(3, temperature, dtype=np.float64), np.full(3, q, dtype=np.float64)
        ),
        knots[[0, -1]],
        bottom_altitude_m=300.0,
        gravity_m_s2=GRAVITY,
        composition=PressureGasProfile(
            knots,
            {
                GasSpecies("CO2"): GasFraction(
                    np.full(3, fractions[convention], dtype=np.float64),
                    convention,
                    CO2_MOLAR_MASS if convention.endswith("mass") else None,
                )
            },
        ),
    )

    assert column.species == (GasSpecies("H2O"), GasSpecies("CO2"))
    assert_allclose(column.dry_air_molecules_m2, [dry_moles * AVOGADRO_MOL1])
    assert_allclose(
        column.gas_molecules_m2,
        AVOGADRO_MOL1 * np.array([[water_moles, co2_moles]], dtype=np.float64),
    )
    total_dry, total_gases = column.column_amounts()
    assert_allclose(total_gases[1] / total_dry, 0.001)
    pressure_scale_height = (
        GAS_CONSTANT_J_MOL_K * temperature * (dry_moles + water_moles) / (air_mass * GRAVITY)
    )
    assert_allclose(
        column.altitude_boundaries_m, [300.0, 300.0 + pressure_scale_height * np.log(90 / 20)]
    )


def test_pressure_split_and_merge_conserve_amounts_for_nonconstant_knot_profiles() -> None:
    knots = 1000 * np.array([100.0, 80.0, 50.0], dtype=np.float64)
    temperatures = np.array([300.0, 280.0, 220.0], dtype=np.float64)
    q = np.array([0.02, 0.18, 0.06], dtype=np.float64)
    o2 = np.array([0.1, 0.15, 0.21], dtype=np.float64)
    co2 = np.array([0.0005, 0.001, 0.0002], dtype=np.float64)
    fractions = {
        GasSpecies("O2"): GasFraction(o2, "total_air_mole"),
        GasSpecies("CO2"): GasFraction(co2, "dry_air_mass", CO2_MOLAR_MASS),
    }
    coarse = hydrostatic_atmosphere(
        PressureProfile(knots, temperatures, q),
        1000 * np.array([95.0, 60.0], dtype=np.float64),
        bottom_altitude_m=100.0,
        gravity_m_s2=GRAVITY,
        composition=PressureGasProfile(knots, fractions),
    )
    fine = hydrostatic_atmosphere(
        PressureProfile(knots, temperatures, q),
        1000 * np.array([95.0, 90.0, 83.0, 72.0, 66.0, 60.0], dtype=np.float64),
        bottom_altitude_m=100.0,
        gravity_m_s2=GRAVITY,
        composition=PressureGasProfile(knots, fractions),
    )

    dry_per_kg = (1 - q) / MOLAR_MASS_DRY_AIR_KG_MOL
    wet_per_kg = q / MOLAR_MASS_WATER_KG_MOL
    knot_moles = np.array(
        [dry_per_kg, wet_per_kg, o2 * (dry_per_kg + wet_per_kg), co2 * (1 - q) / CO2_MOLAR_MASS],
        dtype=np.float64,
    )
    source_first = (knot_moles[:, 0] + knot_moles[:, 1]) / 2
    source_second = (knot_moles[:, 1] + knot_moles[:, 2]) / 2
    from_first = 1000 * np.array([5, 7, 3, 0, 0])
    from_second = 1000 * np.array([0, 0, 8, 6, 6])
    fine_expected = (np.outer(from_first, source_first) + np.outer(from_second, source_second)) * (
        AVOGADRO_MOL1 / GRAVITY
    )
    assert (
        fine.species == coarse.species == (GasSpecies("H2O"), GasSpecies("O2"), GasSpecies("CO2"))
    )
    assert_allclose(fine.dry_air_molecules_m2, fine_expected[:, 0], rtol=2e-15)
    assert_allclose(fine.gas_molecules_m2, fine_expected[:, 1:], rtol=2e-15)
    assert_allclose(fine.dry_air_molecules_m2.sum(), coarse.dry_air_molecules_m2[0], rtol=2e-15)
    assert_allclose(fine.gas_molecules_m2.sum(axis=0), coarse.gas_molecules_m2[0], rtol=2e-15)
    assert_allclose(
        (
            fine.dry_air_molecules_m2 * MOLAR_MASS_DRY_AIR_KG_MOL
            + fine.gas_molecules_m2[:, 0] * MOLAR_MASS_WATER_KG_MOL
        )
        / AVOGADRO_MOL1,
        (from_first + from_second) / GRAVITY,
    )

    assert_allclose(fine.temperature_k, [292.5, 286.5, (3 * 281.5 + 8 * 272) / 11, 258, 246])
    assert_allclose(coarse.temperature_k, [(15 * 287.5 + 20 * 260) / 35])
    first_rt = GAS_CONSTANT_J_MOL_K * source_first[:2].sum() * 287.5
    second_rt = GAS_CONSTANT_J_MOL_K * source_second[:2].sum() * 260
    assert_allclose(
        coarse.altitude_boundaries_m,
        [100.0, 100.0 + (15 * first_rt + 20 * second_rt) / (35 * GRAVITY) * np.log(95 / 60)],
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pressure_knots_pa", [1.0], "align"),
        ("pressure_knots_pa", [75_000.0, 100_000.0], "strictly decreasing"),
        ("pressure_knots_pa", [100_000.0, -1.0], "positive support"),
        ("pressure_knots_pa", [100_000.0, np.inf], "finite vector"),
        ("target_interfaces_pa", [90_000.0, 90_000.0], "strictly decreasing"),
        ("target_interfaces_pa", [90_000.0, 0.0], "positive and strictly decreasing"),
        ("target_interfaces_pa", [110_000.0, 55_000.0], "bracketed"),
        ("target_interfaces_pa", [90_000.0, 40_000.0], "bracketed"),
        ("temperature_k", [270.0], "align"),
        ("temperature_k", [270.0, 0.0], "finite and positive"),
        ("specific_humidity_kg_kg", [0.0, np.nan], "finite and in"),
        ("specific_humidity_kg_kg", [-0.001, 0.01], "humidity .* must be"),
        ("specific_humidity_kg_kg", [0.0, 1.0], "humidity .* must be"),
        ("bottom_altitude_m", np.inf, "altitude_m must be finite"),
        ("gravity_m_s2", 0.0, "gravity_m_s2 must be finite and positive"),
        ("gravity_m_s2", np.nan, "gravity_m_s2 must be finite and positive"),
    ],
)
def test_invalid_grid_or_state_raises(field: str, value: list[float] | float, message: str) -> None:
    inputs: dict[str, Any] = dict(
        pressure_knots_pa=np.array([100_000.0, 50_000.0], dtype=np.float64),
        temperature_k=np.array([300.0, 250.0], dtype=np.float64),
        specific_humidity_kg_kg=np.array([0.01, 0.005], dtype=np.float64),
        target_interfaces_pa=np.array([90_000.0, 55_000.0], dtype=np.float64),
        bottom_altitude_m=0.0,
        gravity_m_s2=GRAVITY,
    )
    inputs[field] = np.array(value, dtype=np.float64) if isinstance(value, list) else value
    with pytest.raises(ValueError, match=message):
        profile = PressureProfile(
            *(
                inputs.pop(k)
                for k in ("pressure_knots_pa", "temperature_k", "specific_humidity_kg_kg")
            )
        )
        hydrostatic_atmosphere(profile, **inputs)


@pytest.mark.parametrize(
    ("species", "fraction", "message"),
    [
        (
            GasSpecies("H2O"),
            GasFraction(np.zeros(2, dtype=np.float64), "dry_air_mole"),
            "no H2O",
        ),
        (
            GasSpecies("CO2"),
            GasFraction(np.ones(1, dtype=np.float64), "dry_air_mole"),
            "align",
        ),
        (
            GasSpecies("CO2"),
            GasFraction(np.ones(2, dtype=np.float64), "total_air_mass", CO2_MOLAR_MASS),
            "mass budget",
        ),
        (
            GasSpecies("CO2"),
            GasFraction(np.ones(2, dtype=np.float64), "total_air_mole"),
            "molecular budget",
        ),
    ],
)
def test_invalid_gas_fraction_raises(
    species: GasSpecies, fraction: GasFraction, message: str
) -> None:
    pressure = np.array([100_000.0, 50_000.0], dtype=np.float64)
    with pytest.raises(ValueError, match=message):
        hydrostatic_atmosphere(
            PressureProfile(
                pressure,
                np.array([300.0, 250.0], dtype=np.float64),
                np.full(2, 0.15, dtype=np.float64),
            ),
            pressure,
            bottom_altitude_m=0.0,
            gravity_m_s2=GRAVITY,
            composition=PressureGasProfile(pressure, {species: fraction}),
        )


def test_nonwater_fractions_share_the_dry_air_budget() -> None:
    pressure = np.array([100_000.0, 50_000.0], dtype=np.float64)
    fraction = GasFraction(np.full(2, 0.6, dtype=np.float64), "dry_air_mole")
    with pytest.raises(ValueError, match="molecular budget"):
        hydrostatic_atmosphere(
            PressureProfile(
                pressure, np.array([300.0, 250.0], dtype=np.float64), np.zeros(2, dtype=np.float64)
            ),
            pressure,
            bottom_altitude_m=0.0,
            gravity_m_s2=GRAVITY,
            composition=PressureGasProfile(
                pressure, {GasSpecies("CO2"): fraction, GasSpecies("O2"): fraction}
            ),
        )
