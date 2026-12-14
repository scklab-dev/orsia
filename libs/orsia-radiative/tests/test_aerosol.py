import numpy as np
import pytest

from orsia_radiative.aerosol import LognormalAerosolPopulation, lognormal_aerosol_optics


def _population(index: float) -> LognormalAerosolPopulation:
    return {
        "volume_fraction": 0.5,
        "median_radius_um": 0.1,
        "geometric_width": 1.2,
        "wavelength_um": (0.4, 0.8),
        "real_index": (index, index),
        "absorption_index": (0.05, 0.05),
    }


def test_mie_mixture_weights_g_by_scattering_and_albedo_by_extinction():
    wavelengths = np.array([500, 600], dtype=np.float64)
    populations = [_population(1.25), _population(1.5)]

    def mie(index, diameters, wavelength):
        assert index.imag == -0.05
        extinction, scattering, g = (2, 0.5, 0.4) if index.real == 1.25 else (1, 0.9, -0.2)
        ones = np.ones_like(diameters)
        return extinction * wavelength * ones, scattering * wavelength * ones, ones, g * ones

    extinction, albedo, g = lognormal_aerosol_optics(
        wavelengths,
        populations,
        mie,
        reference_wavelength_nm=500,
        quadrature_order=32,
        calculation_step_nm=50,
    )
    np.testing.assert_allclose(extinction, [1, 1.2])
    np.testing.assert_allclose(albedo, (0.5 + 0.9) / (2 + 1))
    np.testing.assert_allclose(g, (0.5 * 0.4 - 0.9 * 0.2) / (0.5 + 0.9))


def test_mie_mixture_refuses_invalid_provider_output_and_grid():
    wavelengths = np.array([500, 600], dtype=np.float64)

    def bad_mie(_index, diameters, _wavelength):
        values = np.ones_like(diameters)
        return values, 2 * values, values, values

    with pytest.raises(ValueError, match="provider"):
        lognormal_aerosol_optics(
            wavelengths,
            [_population(1.5)],
            bad_mie,
            reference_wavelength_nm=500,
            quadrature_order=32,
        )
    with pytest.raises(ValueError, match="ordered positive"):
        lognormal_aerosol_optics(
            wavelengths[::-1],
            [_population(1.5)],
            bad_mie,
            reference_wavelength_nm=500,
            quadrature_order=32,
        )
    with pytest.raises(ValueError, match="population"):
        lognormal_aerosol_optics(
            wavelengths,
            [_population(-1.5)],
            bad_mie,
            reference_wavelength_nm=500,
            quadrature_order=32,
        )
