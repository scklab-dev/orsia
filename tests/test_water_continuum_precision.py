import numpy as np

from orsia_atmosphere import LevelAtmosphere, integrate_profile, integrate_water_density_products
from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralGrid
from orsia_foundations.constants import BOLTZMANN_J_K
from orsia_radiative.absorption import layer_water_continuum_optical_depth
from orsia_radiative.column import transmission
from orsia_spectroscopy import evaluate_mt_ckd_water_continuum
from orsia_spectroscopy.references import WaterContinuumReference


def test_continuum_precision_against_two_layer_analytic_column():
    temperature = 300.0
    reference_pressure = 1e5
    reference_density = reference_pressure / (BOLTZMANN_J_K * temperature)
    knots = np.arange(6198.0, 6210.0, 2.0, dtype=np.float64)
    # At T_ref on these native knots, the radiation factor is the wavenumber.
    absco_scale = 1e4 * reference_density / knots
    reference = WaterContinuumReference(
        knots,
        np.array([0, 3e-53, 0, 3e-53, 3e-61, 0], dtype=np.float64) * absco_scale,
        np.array([0, 0, 6e-54, 6e-54, 0, 0], dtype=np.float64) * absco_scale,
        np.zeros_like(knots),
        reference_pressure,
        temperature,
        (290.0, 310.0),
    )
    # Across two 1 km layers, the endpoint water densities are (2, 1, 0) * 1e24.
    # Dry-air density is ten times water density. Integrating the square of
    # each linear segment gives factors 7/3 and 1/3, respectively.
    levels = LevelAtmosphere(
        np.array([0.0, 1000.0, 2000.0], dtype=np.float64),
        np.array([2.0, 1.0, 0.0], dtype=np.float64) * (11e24 * BOLTZMANN_J_K * temperature),
        np.full(3, temperature, dtype=np.float64),
        (GasSpecies("H2O"),),
        np.full((3, 1), 1 / 11, dtype=np.float64),
        abundance_convention="total_air",
    )
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, knots[1:-1])
    self_coeff, foreign_coeff = evaluate_mt_ckd_water_continuum(
        reference, grid, temperature_k=integrate_profile(levels).temperature_k
    )
    self_path, foreign_path = integrate_water_density_products(levels)
    depth64 = layer_water_continuum_optical_depth(
        self_coefficients_m5=self_coeff,
        foreign_coefficients_m5=foreign_coeff,
        self_density_product_m5_inv=self_path,
        foreign_density_product_m5_inv=foreign_path,
    )
    expected = np.array([[0.07, 0.14, 0.21, 7e-10], [0.01, 0.02, 0.03, 1e-10]], dtype=np.float64)
    expected_transmission = np.exp(-np.array([0.08, 0.16, 0.24, 8e-10], dtype=np.float64))
    np.testing.assert_allclose(depth64, expected, rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        transmission(grid, vertical_extinction_depth=depth64, zenith_cosine=1.0),
        expected_transmission,
        rtol=1e-14,
        atol=0,
    )

    with np.errstate(over="ignore", under="ignore"):
        assert self_coeff[0, 0] > 0 and self_coeff.astype(np.float32)[0, 0] == 0
        assert np.isfinite(foreign_path[0]) and np.isinf(foreign_path.astype(np.float32)[0])

    stored = depth64.astype(np.float32)
    eps = float(np.finfo(np.float32).eps)
    np.testing.assert_allclose(stored, expected, rtol=eps, atol=0)
    assert (
        transmission(grid, vertical_extinction_depth=stored.astype(np.float64), zenith_cosine=1.0)[
            -1
        ]
        < 1
    )
