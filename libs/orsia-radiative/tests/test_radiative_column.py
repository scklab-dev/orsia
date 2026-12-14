from dataclasses import replace
from math import acos, degrees

import numpy as np
import pytest
from scipy.constants import c, h, k
from scipy.special import expn

from orsia_atmosphere.column import LayerAtmosphere
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid, convert_density
from orsia_foundations.species import GasSpecies
from orsia_radiative import thermal
from orsia_radiative.absorption import fixed_table_absorption, layer_absorption_optical_depth
from orsia_radiative.column import AtmosphericOptics, transmission
from orsia_radiative.solar import ScatteringDiscretization, SolarAngles, radiance
from orsia_spectroscopy.cross_sections import LayerCrossSections


def _grid(dtype=np.float64):
    return SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([9000, 11000], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_direct_reflection_uses_one_column_and_both_zenith_cosines(dtype):
    grid = _grid(dtype)
    amounts = np.array([[2], [3]], dtype=dtype)
    sections = np.array([[[0.02, 0.1]], [[0.1, 0.15]]], dtype=dtype)
    scattering = np.array([[0.02, 0], [0, 0.07]], dtype=dtype)
    irradiance = np.array([1, 2], dtype=dtype)
    albedo = np.array([0.6, 0.4], dtype=dtype)
    depth = layer_absorption_optical_depth(amounts, sections)
    optics = AtmosphericOptics(grid, absorption_depth=depth, rayleigh_depth=scattering)
    mu_sun, mu_view = 0.5, 0.8
    result = radiance(
        optics,
        irradiance=irradiance,
        surface_reflectance=albedo,
        angles=SolarAngles(degrees(acos(mu_sun)), degrees(acos(mu_view)), 0),
        controls=ScatteringDiscretization(max_order=0),
    ).density
    assert isinstance(result, np.ndarray)
    assert result.dtype == dtype
    np.testing.assert_allclose(
        result,
        irradiance
        * albedo
        * mu_sun
        / np.pi
        * np.exp(-(depth + scattering).sum(axis=0) * (1 / mu_sun + 1 / mu_view)),
        rtol=2e-7,
        atol=0.0,
    )


def test_columndepth_validation():
    grid = _grid()
    valid = np.ones((1, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="shape"):
        AtmosphericOptics(
            grid, absorption_depth=valid, rayleigh_depth=np.ones((2, 2), dtype=np.float64)
        )
    with pytest.raises(ValueError, match="shape"):
        AtmosphericOptics(grid, absorption_depth=valid.T)
    with pytest.raises(ValueError, match="absorption_depth"):
        AtmosphericOptics(grid, absorption_depth=-valid)
    with pytest.raises(ValueError, match="cosine"):
        transmission(grid, vertical_extinction_depth=valid, zenith_cosine=0)


def test_fixed_table_absorption_binds_species_not_input_position():
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, np.array([900, 1000], dtype=np.float64))
    co2, ch4 = GasSpecies("CO2"), GasSpecies("CH4")
    atmosphere = LayerAtmosphere(
        np.array([0, 100], dtype=np.float64),
        np.array([9e4], dtype=np.float64),
        np.array([280], dtype=np.float64),
        (co2, ch4),
        np.array([30], dtype=np.float64),
        np.array([[2, 5]], dtype=np.float64),
    )
    a = LayerCrossSections(
        co2,
        None,
        "cross_section",
        grid,
        atmosphere.temperature_k,
        atmosphere.pressure_pa,
        np.array([[0.01, 0.025]], dtype=np.float64),
        atmosphere.altitude_boundaries_m,
    )
    b = replace(a, species=ch4, cross_sections_m2_per_molecule=3 * a.cross_sections_m2_per_molecule)
    np.testing.assert_allclose(
        fixed_table_absorption(atmosphere, grid, [b, a]).absorption_depth, [[0.17, 0.425]]
    )
    np.testing.assert_array_equal(fixed_table_absorption(atmosphere, grid, []).absorption_depth, 0)
    for bad, message in (
        ([a, a], "duplicate"),
        ([replace(a, species=GasSpecies("O3"))], "unknown"),
        ([replace(a, isotopologue="626")], "whole-gas"),
        ([replace(a, temperature_k=a.temperature_k + 1)], "pressure/temperature"),
        ([replace(a, grid=SpectralGrid(grid.coordinate, grid.points + 1))], "samples"),
        ([replace(a, cross_sections_m2_per_molecule=np.zeros((1, 1), dtype=np.float64))], "values"),
    ):
        with pytest.raises(ValueError, match=message):
            fixed_table_absorption(atmosphere, grid, bad)


def test_thermal_column_matches_analytic_emission_and_downwelling():
    grid = _grid()
    tau = np.array([[0.2, 0.8]], dtype=np.float64)
    temperatures = np.array([277.0], dtype=np.float64)
    emissivity = np.array([0.4, 0.7], dtype=np.float64)
    wavelength_m = grid.points * 1e-9

    def planck(temperature_k):
        return (
            2
            * h
            * c**2
            * 1e-9
            / (wavelength_m**5 * np.expm1(h * c / (wavelength_m * k * temperature_k)))
        )

    blackbody = planck(277.0)
    # Integrate each angular dependence independently of the column quadrature.
    hemisphere = 1 - 2 * expn(3, tau[0])
    mu = 0.62
    kwargs = dict(
        layer_temperatures_k=temperatures,
        surface_temperature_k=300.0,
        surface_emissivity=emissivity,
        view_zenith_cosine=mu,
    )
    terms = thermal.column_terms(
        AtmosphericOptics(grid, absorption_depth=tau), angular_order=64, **kwargs
    )
    t_view = np.exp(-tau[0] / mu)
    np.testing.assert_allclose(terms.atmosphere.density, (1 - t_view) * blackbody)
    np.testing.assert_allclose(
        terms.reflected.density, (1 - emissivity) * blackbody * hemisphere * t_view
    )
    expected_surface = t_view * emissivity * planck(300.0)
    np.testing.assert_allclose(terms.surface.density, expected_surface)
    total = thermal.radiance(
        AtmosphericOptics(grid, absorption_depth=tau), angular_order=64, **kwargs
    ).density
    np.testing.assert_allclose(
        total,
        expected_surface + blackbody * ((1 - t_view) + (1 - emissivity) * hemisphere * t_view),
    )
    assert isinstance(total, np.ndarray)
    wn, expected = convert_density(grid, total, SpectralCoordinate.WAVENUMBER_CM1)
    wn_kwargs = {**kwargs, "surface_emissivity": emissivity[::-1]}
    wn_total = thermal.radiance(
        AtmosphericOptics(wn, absorption_depth=tau[:, ::-1]), angular_order=64, **wn_kwargs
    )
    np.testing.assert_allclose(wn_total.density, expected)


def test_thermal_column_declared_limits():
    grid = _grid()
    depth = np.zeros((1, 2), dtype=np.float64)
    opts = dict(
        layer_temperatures_k=np.array([280.0], dtype=np.float64),
        surface_temperature_k=300.0,
        surface_emissivity=np.ones(2, dtype=np.float64),
        view_zenith_cosine=1.0,
    )
    clear = AtmosphericOptics(grid, absorption_depth=depth, rayleigh_depth=depth)
    terms = thermal.column_terms(clear, **opts)
    np.testing.assert_array_equal(terms.reflected.density, 0)
    np.testing.assert_array_equal(terms.atmosphere.density, 0)
    with pytest.raises(ValueError, match="scattering"):
        thermal.column_terms(
            AtmosphericOptics(grid, absorption_depth=depth, rayleigh_depth=depth + 1), **opts
        )
    with pytest.raises(ValueError, match="angular_order"):
        thermal.column_terms(clear, angular_order=True, **opts)
    with pytest.raises(ValueError, match="zenith_cosine"):
        thermal.column_terms(clear, **{**opts, "view_zenith_cosine": 0.0})
    with pytest.raises(ValueError, match="temperatures"):
        thermal.column_terms(
            clear, **{**opts, "layer_temperatures_k": -opts["layer_temperatures_k"]}
        )
