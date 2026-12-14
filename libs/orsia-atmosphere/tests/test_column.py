import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from orsia_atmosphere import (
    LayerAtmosphere,
    LevelAtmosphere,
    integrate_profile,
    integrate_water_density_products,
    remap_uniform_in_altitude,
)
from orsia_foundations.constants import BOLTZMANN_J_K
from orsia_foundations.species import GasSpecies

_SPECIES = (GasSpecies("CO2"), GasSpecies("H2O"), GasSpecies("CH4"))


@pytest.mark.parametrize("convention", ["total_air", "dry_air"])
def test_integrate_moist_profile(convention):
    altitude = np.array([0.0, 100.0, 400.0], dtype=np.float64)
    pressure = np.array([100_000.0, 75_000.0, 50_000.0], dtype=np.float64)
    temperature = np.array([250.0, 300.0, 200.0], dtype=np.float64)
    abundance = np.array(
        [[0.04, 0.20, 0.02], [0.09, 0.10, 0.04], [0.05, 0.0, 0.008]], dtype=np.float64
    )
    if convention == "dry_air":
        abundance /= np.array([[0.80], [0.90], [1.0]], dtype=np.float64)
    levels = LevelAtmosphere(
        altitude, pressure, temperature, _SPECIES, abundance, abundance_convention=convention
    )
    altitude[:] = pressure[:] = temperature[:] = abundance[:] = 0

    layers = integrate_profile(levels)

    assert layers.species == _SPECIES
    assert_array_equal(layers.altitude_boundaries_m, [0.0, 100.0, 400.0])
    assert_array_equal(layers.pressure_pa, [87_500.0, 62_500.0])
    assert_array_equal(layers.temperature_k, [275.0, 250.0])
    # Endpoint densities in units of 1/k_B: dry=[320, 225, 250], CO2=[16, 22.5, 12.5],
    # H2O=[80, 25, 0], and CH4=[8, 10, 2]. Integrate over 100 m and 300 m.
    assert_allclose(layers.dry_air_molecules_m2 * BOLTZMANN_J_K, [27_250.0, 71_250.0], rtol=1e-14)
    assert_allclose(
        layers.gas_molecules_m2 * BOLTZMANN_J_K,
        [[1925.0, 5250.0, 900.0], [5250.0, 3750.0, 1800.0]],
        rtol=1e-14,
    )
    dry, totals = layers.column_amounts()
    assert totals[0] / dry == pytest.approx(7175.0 / 98_500.0)


def test_remap_splits_and_joins_layers_and_preserves_totals():
    source = LayerAtmosphere(
        np.array([0.0, 100.0, 400.0], dtype=np.float64),
        np.array([87_500.0, 62_500.0], dtype=np.float64),
        np.array([275.0, 250.0], dtype=np.float64),
        _SPECIES,
        np.array([20.0, 60.0], dtype=np.float64),
        np.array([[2.0, 8.0, 1.0], [5.0, 12.0, 3.0]], dtype=np.float64),
    )
    target = np.array([0.0, 50.0, 250.0, 400.0], dtype=np.float64)
    remapped = remap_uniform_in_altitude(source, target)
    target[:] = 0

    assert remapped.species == source.species
    assert_array_equal(remapped.altitude_boundaries_m, [0.0, 50.0, 250.0, 400.0])
    assert_allclose(remapped.pressure_pa, [87_500.0, 68_750.0, 62_500.0], rtol=1e-14)
    assert_allclose(remapped.temperature_k, [275.0, 256.25, 250.0], rtol=1e-14)
    assert_allclose(remapped.dry_air_molecules_m2, [10.0, 40.0, 30.0], rtol=1e-14)
    assert_allclose(
        remapped.gas_molecules_m2, [[1.0, 4.0, 0.5], [3.5, 10.0, 2.0], [2.5, 6.0, 1.5]], rtol=1e-14
    )
    dry, gases = remapped.column_amounts()
    assert dry == pytest.approx(80.0)
    assert_allclose(gases, [7.0, 20.0, 4.0], rtol=1e-14)


def test_clipping_dry_air_only_does_not_extrapolate_or_scale_state():
    levels = LevelAtmosphere(
        np.array([0.0, 200.0], dtype=np.float64),
        np.array([100_000.0, 0.0], dtype=np.float64),
        np.array([200.0, 250.0], dtype=np.float64),
        (),
        np.empty((2, 0), dtype=np.float64),
        abundance_convention="dry_air",
    )
    source = integrate_profile(levels)
    output = remap_uniform_in_altitude(source, np.array([50.0, 100.0], dtype=np.float64))
    assert output.column_amounts()[0] * BOLTZMANN_J_K == pytest.approx(12_500.0)
    assert_array_equal(output.pressure_pa, [50_000.0])
    assert_array_equal(output.temperature_k, [225.0])
    assert output.gas_molecules_m2.shape == (1, 0)
    with pytest.raises(ValueError, match="within the source"):
        remap_uniform_in_altitude(
            source,
            np.array([0.0, 210.0], dtype=np.float64),
        )


def test_water_only_column_has_no_dry_air_reference():
    levels = LevelAtmosphere(
        np.array([0.0, 100.0], dtype=np.float64),
        np.array([100_000.0, 50_000.0], dtype=np.float64),
        np.array([250.0, 250.0], dtype=np.float64),
        (GasSpecies("H2O"),),
        np.ones((2, 1), dtype=np.float64),
        abundance_convention="total_air",
    )
    layers = integrate_profile(levels)
    dry, gases = layers.column_amounts()
    assert dry == 0
    assert gases[0] * BOLTZMANN_J_K == pytest.approx(30_000.0)


@pytest.mark.parametrize("convention", ["total_air", "dry_air"])
def test_water_density_products_integrate_linear_factors_exactly(convention):
    # n_H2O = [4, 1, 0] and n_dry = [6, 7, 0], including a zero-pressure top.
    water = np.array([4.0, 1.0, 0.0], dtype=np.float64)
    dry = np.array([6.0, 7.0, 0.0], dtype=np.float64)
    temperature = np.full(3, 280.0, dtype=np.float64)
    abundance = (
        np.array([0.4, 0.125, 0.0], dtype=np.float64)
        if convention == "total_air"
        else np.array([4 / 6, 1 / 7, 0.0], dtype=np.float64)
    )
    levels = LevelAtmosphere(
        np.array([0.0, 3.0, 9.0], dtype=np.float64),
        BOLTZMANN_J_K * temperature * (water + dry),
        temperature,
        (GasSpecies("H2O"),),
        abundance[:, None],
        abundance_convention=convention,
    )
    self_product, foreign_product = integrate_water_density_products(levels)
    # Integrate (4 - 3u)^2 and (4 - 3u)(6 + u) in the first interval, with u in [0, 1].
    assert_allclose(self_product, [21.0, 2.0], rtol=1e-14)
    assert_allclose(foreign_product, [48.0, 14.0], rtol=1e-14)


def test_water_density_products_vanish_without_water():
    levels = LevelAtmosphere(
        np.array([0.0, 15.0], dtype=np.float64),
        np.array([100000.0, 0.0], dtype=np.float64),
        np.full(2, 270.0, dtype=np.float64),
        (),
        np.empty((2, 0), dtype=np.float64),
        abundance_convention="total_air",
    )
    assert_array_equal(integrate_water_density_products(levels), np.zeros((2, 1), dtype=np.float64))


@pytest.mark.parametrize(
    ("surface_density", "thickness_m", "representable"),
    [(1e20, 1e-4, True), (1e20, 1.0, False), (1e-24, 1e20, True), (1e39, 1e-40, True)],
)
def test_water_density_products_use_wide_intermediates(surface_density, thickness_m, representable):
    temperature_k = 300.0
    pressure = BOLTZMANN_J_K * temperature_k * surface_density
    levels = LevelAtmosphere(
        np.array([0, thickness_m], dtype=np.float32),
        np.array([pressure, pressure / 2], dtype=np.float32),
        np.full(2, temperature_k, dtype=np.float32),
        (GasSpecies("H2O"),),
        np.full((2, 1), 0.25, dtype=np.float32),
        abundance_convention="total_air",
    )
    if not representable:
        with pytest.raises(ValueError, match="density-product integrals must be finite"):
            integrate_water_density_products(levels)
        return
    # Integral of the squared linear total density. Use the actual stored
    # pressures, since the low-density case has subnormal float32 pressures.
    bottom, top = (float(p) / (BOLTZMANN_J_K * temperature_k) for p in levels.pressure_pa)
    total = float(levels.altitude_m[1]) * (bottom**2 + bottom * top + top**2) / 3
    self_product, foreign_product = integrate_water_density_products(levels)
    assert self_product.dtype == foreign_product.dtype == np.float32
    assert_allclose(self_product, [total / 16], rtol=2e-7, atol=0)
    assert_allclose(foreign_product, [3 * total / 16], rtol=2e-7, atol=0)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("altitude_m", [0.0], "finite vector"),
        ("altitude_m", [0.0, np.nan], "finite vector"),
        ("altitude_m", [100.0, 0.0], "positive spacing"),
        ("pressure_pa", [50_000.0, 100_000.0], "strictly decrease"),
        ("temperature_k", [250.0, 0.0], "temperature_k"),
        ("abundance", [0.1, 0.2], "abundance must have shape"),
        ("abundance", [[0.3, -0.01], [0.2, 0.01]], "nonnegative values"),
        ("abundance", [[0.6, 0.6], [0.2, 0.01]], "available air"),
        ("abundance", [[1.1, 0.0], [0.2, 0.01]], "available air"),
    ],
)
def test_invalid_level_fields(field, value, message):
    fields = {
        "altitude_m": np.array([0.0, 100.0], dtype=np.float64),
        "pressure_pa": np.array([100_000.0, 50_000.0], dtype=np.float64),
        "temperature_k": np.array([250.0, 200.0], dtype=np.float64),
        "abundance": np.array([[0.1, 0.01], [0.2, 0.01]], dtype=np.float64),
    }
    fields[field] = np.array(value, dtype=np.float64)
    with pytest.raises(ValueError, match=message):
        LevelAtmosphere(
            **fields,
            species=(GasSpecies("H2O"), GasSpecies("CO2")),
            abundance_convention="total_air",
        )


def test_reject_ambiguous_species_and_excess_dry_air_amount():
    with pytest.raises(ValueError, match="species identities must be unique"):
        LevelAtmosphere(
            np.array([0.0, 100.0], dtype=np.float64),
            np.array([100_000.0, 50_000.0], dtype=np.float64),
            np.array([250.0, 200.0], dtype=np.float64),
            (GasSpecies("CO2"), GasSpecies("CO2")),
            np.array([[0.1, 0.01], [0.2, 0.01]], dtype=np.float64),
            abundance_convention="dry_air",
        )
    with pytest.raises(ValueError, match="exceed the dry-air amount"):
        LayerAtmosphere(
            np.array([0.0, 100.0], dtype=np.float64),
            np.array([75_000.0], dtype=np.float64),
            np.array([225.0], dtype=np.float64),
            (GasSpecies("CO2"), GasSpecies("CH4")),
            np.array([5.0], dtype=np.float64),
            np.array([[3.0, 3.0]], dtype=np.float64),
        )
