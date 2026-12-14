"""Check precision and direction-last derivatives of direct slant transfer."""

import numpy as np
import pytest

from orsia_foundations import forwarddiff as fd
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative.paths import direct_surface_radiance, integrate_path_optical_depth


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_path_depth_and_direct_reflection_keep_all_directions(dtype):
    p = np.array([3, 5], dtype=dtype)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([100, 200], dtype=dtype))
    extinction = np.array([[0.2, 0.1], [0.03, 0.02]], dtype=dtype)
    seeds = np.stack((extinction, np.zeros_like(extinction)), axis=-1)
    solar = integrate_path_optical_depth(grid, p, fd.Dual(extinction, seeds))
    assert isinstance(solar, fd.Dual)
    expected_depth = p @ extinction
    np.testing.assert_allclose(solar.value, expected_depth, rtol=2e-7)
    np.testing.assert_allclose(
        solar.derivatives, np.stack((expected_depth, 0 * p), axis=-1), rtol=2e-7
    )
    view = np.array([0.6, 0.09], dtype=dtype)
    reflectance = fd.Dual(np.ones_like(p) / 4, np.stack((0 * p, 1 + 0 * p), axis=-1))
    result = direct_surface_radiance(
        grid,
        solar_optical_depth=solar,
        viewing_optical_depth=view,
        reflectance=reflectance,
        irradiance=p,
        incidence_cosine=0.8,
    ).density
    assert isinstance(result, fd.Dual)
    assert result.value.dtype == result.derivatives.dtype == dtype
    expected = p * 0.2 / np.pi * np.exp(-expected_depth - view)
    np.testing.assert_allclose(result.value, expected, rtol=2e-7)
    np.testing.assert_allclose(
        result.derivatives, np.stack((-expected * expected_depth, 4 * expected), axis=-1), rtol=4e-7
    )
    np.testing.assert_array_equal(
        integrate_path_optical_depth(grid, p[:0], extinction[:0]), np.zeros_like(p)
    )


def test_slant_transfer_rejects_bad_extinction_and_irradiance():
    p = np.array([3, 5], dtype=np.float64)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([100, 200], dtype=np.float64))
    with pytest.raises(ValueError, match="vector"):
        integrate_path_optical_depth(grid, p[:, None], p[None, :])
    with pytest.raises(ValueError, match="finite support"):
        integrate_path_optical_depth(grid, p, np.full((2, 2), 1e308, dtype=p.dtype))
    with pytest.raises(ValueError, match="incidence cosine"):
        direct_surface_radiance(
            grid,
            solar_optical_depth=p,
            viewing_optical_depth=p,
            reflectance=p * 0.1,
            irradiance=p,
            incidence_cosine=np.nan,
        )
    with pytest.raises(ValueError, match="fixed"):
        direct_surface_radiance(
            grid,
            solar_optical_depth=p,
            viewing_optical_depth=p,
            reflectance=p * 0.1,
            # pyrefly: ignore [bad-argument-type] - exercise the runtime boundary
            irradiance=fd.Dual(p, p[:, None]),
            incidence_cosine=1,
        )
    with pytest.raises(ValueError, match="reflectance"):
        direct_surface_radiance(
            grid,
            solar_optical_depth=p,
            viewing_optical_depth=p,
            reflectance=p,
            irradiance=p,
            incidence_cosine=1,
        )
