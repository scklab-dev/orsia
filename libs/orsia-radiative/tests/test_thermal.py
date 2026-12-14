"""Check the thermal transfer against the homogeneous-layer analytic solution."""

import numpy as np
import pytest

from orsia_foundations.forwarddiff import Dual
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.thermal import column_terms


def terms(waves, temperatures, depths, temperature=310, emissivity=None):
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, waves)
    return column_terms(
        AtmosphericOptics(grid, absorption_depth=depths),
        layer_temperatures_k=temperatures,
        surface_temperature_k=temperature,
        surface_emissivity=(np.ones_like(waves) if emissivity is None else emissivity),
        view_zenith_cosine=1.0,
    )


def blackbody(waves, temperature):
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    metres = waves.astype(np.float64) * 1e-9
    return (2 * h * c**2 / metres**5) / np.expm1(h * c / (k * metres * temperature)) * 1e-9


@pytest.mark.parametrize("dtype,rtol", [(np.float32, 2e-7), (np.float64, 3e-14)])
def test_nonisothermal_layers_and_surface_emission(dtype, rtol):
    waves = np.array([8000, 10000, 12000], dtype=dtype)
    eps = np.array([0, 0.5, 1], dtype=dtype)
    temperatures = np.array([270, 240], dtype=dtype)
    depths = np.array([[0.2, 0.7, 0], [0.1, 0, 1000]], dtype=dtype)
    result = terms(waves, temperatures, depths, temperature=310, emissivity=eps)
    tf, tn = np.exp(-depths.astype(np.float64))
    for got, expected in (
        (result.surface.density, eps * blackbody(waves, 310) * tf * tn),
        (
            result.atmosphere.density,
            blackbody(waves, 270) * (1 - tf) * tn + blackbody(waves, 240) * (1 - tn),
        ),
    ):
        assert isinstance(got, np.ndarray) and got.dtype == dtype
        np.testing.assert_allclose(got, expected, rtol=rtol)


def test_thin_layer_emission():
    waves = np.array([10_000.0, 11_000.0], dtype=np.float64)
    got = terms(
        waves,
        temperatures=np.array([300.0], dtype=np.float64),
        depths=np.array([[1e-18, 1e-18]], dtype=np.float64),
    ).atmosphere.density
    np.testing.assert_allclose(got, blackbody(waves, 300) * 1e-18, rtol=3e-14, atol=0)


def test_cold_wien_tail_underflows_to_zero():
    got = terms(
        np.array([1.0, 2.0], dtype=np.float64),
        temperatures=np.array([1.0], dtype=np.float64),
        depths=np.ones((1, 2), dtype=np.float64),
    ).atmosphere.density
    np.testing.assert_array_equal(got, [0.0, 0.0])


@pytest.mark.parametrize(
    "waves,temperatures,depths,message",
    [
        ([0.0, 9000.0], [290.0], [[0.2, 0.3]], "spectral points"),
        ([9000.0, 8000.0], [290.0], [[0.2, 0.3]], "spectral points"),
        ([8000.0, 9000.0], [np.nan], [[0.2, 0.3]], "layer_temperatures"),
        ([8000.0, 9000.0], [290.0], [[0.2]], "absorption_depth"),
        ([8000.0, 9000.0], [290.0], [[-0.2, 0.3]], "absorption_depth"),
    ],
)
def test_rejects_invalid_column(waves, temperatures, depths, message):
    with pytest.raises(ValueError, match=message):
        terms(
            np.array(waves, dtype=np.float64),
            temperatures=np.array(temperatures, dtype=np.float64),
            depths=np.array(depths, dtype=np.float64),
        )


@pytest.mark.parametrize(
    "temperature,emissivity,message",
    [
        (0.0, 1.0, "surface_temperature"),
        (300.0, 1.01, "emissivity"),
        (1e100, 1.0, "finite support"),
    ],
)
def test_rejects_invalid_surface_or_unrepresentable_radiance(temperature, emissivity, message):
    waves = np.array([10000, 11000], dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        terms(
            waves,
            np.array([280], dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
            temperature=temperature,
            emissivity=np.full_like(waves, emissivity),
        )


def test_surface_temperature_precision_matches_arrays_for_numpy_and_dual_scalars():
    waves = np.array([10000, 11000], dtype=np.float32)
    temperatures = np.array([280], dtype=np.float32)
    depths = np.zeros((1, 2), dtype=np.float32)
    python = terms(waves, temperatures, depths, temperature=300.000001).surface.density
    numpy_scalar = terms(waves, temperatures, depths, temperature=np.float32(300)).surface.density
    np.testing.assert_array_equal(python, numpy_scalar)
    for mismatched in (
        np.float64(300),
        Dual(np.array(300, dtype=np.float64), np.ones(1, dtype=np.float64)),
    ):
        with pytest.raises(ValueError, match="surface_temperature_k must share the spectral dtype"):
            terms(waves, temperatures, depths, temperature=mismatched)
