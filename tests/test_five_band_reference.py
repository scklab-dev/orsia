"""Small tests of the experiment adapters without provider downloads or legacy data."""

import numpy as np
import pytest
from scipy.constants import Boltzmann, c, h
from scipy.special import expn

from notebooks.support.five_band_inputs import uv_sections
from notebooks.support.sasktran2_layers import thermal_reflected_boundary


def test_uv_interpolation_uses_native_wavelengths_then_holds_temperature():
    samples = [
        (200, np.array([318, 322], dtype=np.float64), np.array([2, 6], dtype=np.float64)),
        (300, np.array([319, 323], dtype=np.float64), np.array([8, 16], dtype=np.float64)),
    ]
    nm = np.array([321, 320], dtype=np.float64)
    temperature = np.array([190, 250, 310], dtype=np.float64)
    np.testing.assert_allclose(uv_sections(samples, nm, temperature), [[5, 4], [8.5, 7], [12, 10]])
    with pytest.raises(ValueError, match="wavelength support"):
        uv_sections(samples, nm - 2, temperature)


def test_reflected_lte_boundary_matches_isothermal_exponential_integral():
    wn = np.array([1000, 1100, 2300], dtype=np.float64)
    tau = np.array([[0.1, 0.4, 1.0], [0.2, 0.6, 2.0]], dtype=np.float64)
    albedo = np.array([0.0, 0.03, 0.3], dtype=np.float64)
    temperature = np.full(2, 280, dtype=np.float64)
    actual = thermal_reflected_boundary(
        dict(wavenumbers_cm1=wn, absorption_depth=tau, temperature_k=temperature, albedo=albedo)
    )
    frequency = 100 * c * wn
    planck = 2 * h * frequency**3 / c**2 / np.expm1(h * frequency / (Boltzmann * 280)) * 100 * c
    np.testing.assert_allclose(
        actual, albedo * planck * (1 - 2 * expn(3, tau.sum(axis=0))), rtol=1e-10
    )
