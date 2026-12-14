import numpy as np
import pytest

from orsia_atmosphere import (
    GasFraction,
    PressureGasProfile,
    PressureProfile,
    ground_pressure_profile,
    hydrostatic_atmosphere,
)
from orsia_foundations.constants import AVOGADRO_MOL1, MOLAR_MASS_WATER_KG_MOL
from orsia_foundations.species import GasSpecies


@pytest.fixture
def profile() -> PressureProfile:
    return PressureProfile(
        np.array([100000.0, 90000.0, 80000.0], dtype=np.float64),
        np.array([320.0, 280.0, 270.0], dtype=np.float64),
        np.array([0.03, 0.01, 0.005], dtype=np.float64),
    )


def test_ground_layer_uses_explicit_surface_knot_and_no_underground_state(profile: PressureProfile):
    surface_pressure = 95000.0
    ground = ground_pressure_profile(
        profile,
        surface_pressure_pa=surface_pressure,
        surface_temperature_k=290,
        surface_specific_humidity_kg_kg=0.012,
    )
    np.testing.assert_array_equal(ground.pressure_pa, [surface_pressure, 90000, 80000])
    np.testing.assert_array_equal(ground.temperature_k, [290, 280, 270])
    np.testing.assert_array_equal(ground.specific_humidity_kg_kg, [0.012, 0.01, 0.005])
    assert profile.pressure_pa[0] == 100000
    altitude, gravity = 742.0, 9.7
    co2 = GasFraction(np.full(3, 410e-6, dtype=np.float64), "dry_air_mole")
    column = hydrostatic_atmosphere(
        ground,
        np.array([surface_pressure, 90000.0, 82000.0], dtype=np.float64),
        bottom_altitude_m=altitude,
        gravity_m_s2=gravity,
        composition=PressureGasProfile(ground.pressure_pa, {GasSpecies("CO2"): co2}),
    )
    assert column.altitude_boundaries_m[0] == altitude
    assert np.all(np.diff(column.altitude_boundaries_m) > 0)
    assert column.temperature_k[0] == 285
    assert column.species == (GasSpecies("H2O"), GasSpecies("CO2"))
    np.testing.assert_allclose(column.gas_molecules_m2[:, 1], column.dry_air_molecules_m2 * 410e-6)
    expected_surface_water = (5000 / gravity) * 0.011 * AVOGADRO_MOL1 / MOLAR_MASS_WATER_KG_MOL
    assert column.gas_molecules_m2[0, 0] == pytest.approx(expected_surface_water)


def test_ground_uses_or_replaces_a_coincident_pressure_knot(profile: PressureProfile):
    coincident = ground_pressure_profile(profile, surface_pressure_pa=90000)
    np.testing.assert_array_equal(coincident.pressure_pa, [90000, 80000])
    np.testing.assert_array_equal(coincident.temperature_k, [280, 270])
    replaced = ground_pressure_profile(
        profile,
        surface_pressure_pa=90000,
        surface_temperature_k=286,
        surface_specific_humidity_kg_kg=0.012,
    )
    np.testing.assert_array_equal(replaced.pressure_pa, coincident.pressure_pa)
    np.testing.assert_array_equal(replaced.temperature_k, [286, 270])


def test_surface_below_all_native_levels_is_explicit_additional_support(profile: PressureProfile):
    ground = ground_pressure_profile(
        profile,
        surface_pressure_pa=101000,
        surface_temperature_k=290,
        surface_specific_humidity_kg_kg=0.01,
    )
    np.testing.assert_array_equal(ground.pressure_pa, [101000, 100000, 90000, 80000])


@pytest.mark.parametrize("surface_pressure", [95000, 101000])
def test_rejects_surface_gap_even_if_native_knots_bracket_the_ground(
    profile: PressureProfile, surface_pressure: float
):
    with pytest.raises(ValueError, match="unsupported surface pressure gap"):
        ground_pressure_profile(profile, surface_pressure_pa=surface_pressure)


@pytest.mark.parametrize(
    ("pressure", "t", "q", "message"),
    [
        (0, None, None, "surface_pressure_pa"),
        (80000, 280, 0.01, "no knot above the surface"),
        (95000, 290, None, "provide both"),
        (95000, None, 0.01, "provide both"),
        (95000, float("nan"), 0.01, "temperature"),
        (95000, 290, 1.0, "specific humidity"),
    ],
)
def test_rejects_invalid_ground_support(
    profile: PressureProfile, pressure: float, t: float | None, q: float | None, message: str
):
    with pytest.raises(ValueError, match=message):
        ground_pressure_profile(
            profile,
            surface_pressure_pa=pressure,
            surface_temperature_k=t,
            surface_specific_humidity_kg_kg=q,
        )


def test_pressure_column_allows_truncation_but_rejects_extrapolation(profile: PressureProfile):
    column = hydrostatic_atmosphere(
        profile,
        np.array([95000.0, 85000.0], dtype=np.float64),
        bottom_altitude_m=1200,
        gravity_m_s2=9.8,
    )
    assert column.altitude_boundaries_m[0] == 1200
    assert column.species == (GasSpecies("H2O"),)
    for target in ([101000.0, 85000.0], [95000.0, 79000.0]):
        with pytest.raises(ValueError, match="bracketed"):
            hydrostatic_atmosphere(
                profile,
                np.array(target, dtype=np.float64),
                bottom_altitude_m=1200,
                gravity_m_s2=9.8,
            )


@pytest.mark.parametrize("bad_pressure", [[90000, 100000], [90000, 90000], [0], []])
def test_profile_rejects_invalid_pressure_grid(bad_pressure: list[int]):
    with pytest.raises(ValueError, match="pressure_pa"):
        PressureProfile(
            np.array(bad_pressure, dtype=np.float64),
            np.ones(2, dtype=np.float64),
            np.zeros(2, dtype=np.float64),
        )


def test_profile_validates_alignment_and_owns_its_arrays():
    pressure = np.array([100000.0, 90000.0], dtype=np.float64)
    with pytest.raises(ValueError, match="align"):
        PressureProfile(
            pressure, np.array([280.0], dtype=np.float64), np.array([0.01, 0.005], dtype=np.float64)
        )
    profile = PressureProfile(
        pressure,
        np.array([280.0, 275.0], dtype=np.float64),
        np.array([0.01, 0.005], dtype=np.float64),
    )
    pressure[:] = 0
    np.testing.assert_array_equal(profile.pressure_pa, [100000, 90000])
    assert not profile.pressure_pa.flags.writeable


def test_zero_source_knot_is_never_used_for_the_upper_layer():
    p = np.array([100_000, 80_000, 0], dtype=np.float64)
    t = np.array([300, 280, 100], dtype=np.float64)
    q = np.array([0.02, 0.01, 0.9], dtype=np.float64)
    weather = PressureProfile(p, t, q)
    ground = ground_pressure_profile(weather, surface_pressure_pa=p[0])
    np.testing.assert_array_equal(ground.pressure_pa, p[:-1])
    args = dict(bottom_altitude_m=0.0, gravity_m_s2=9.81)
    raw = hydrostatic_atmosphere(weather, p[:-1], **args)
    prepared = hydrostatic_atmosphere(ground, p[:-1], **args)
    np.testing.assert_array_equal(raw.gas_molecules_m2, prepared.gas_molecules_m2)
    with pytest.raises(ValueError, match="bracketed"):
        hydrostatic_atmosphere(weather, np.array([100_000, 79_999], dtype=p.dtype), **args)
    with pytest.raises(ValueError, match="no knot above"):
        ground_pressure_profile(weather, surface_pressure_pa=p[1])
