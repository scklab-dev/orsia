from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from orsia_foundations import BandResponse, SpectralCoordinate, SpectralGrid


@pytest.mark.parametrize(
    ("shape", "expected_coefficients", "expected_mean"),
    [([3.0, 1.0], [0.75, 0.25], 6.0), ([1.0, 3.0], [0.25, 0.75], 10.0)],
    ids=["band A", "band B"],
)
def test_two_band_reference_case(shape, expected_coefficients, expected_mean):
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([1600.0, 1610.0], dtype=np.float64)
    )
    band = BandResponse(grid, np.array(shape, dtype=np.float64))

    np.testing.assert_allclose(band.coefficients, expected_coefficients, rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        BandResponse(grid, 4.0 * np.array(shape, dtype=np.float64)).coefficients,
        expected_coefficients,
        rtol=1e-14,
        atol=0,
    )
    assert band.mean(np.array([4.0, 12.0], dtype=np.float64)) == pytest.approx(
        expected_mean, rel=1e-14
    )


def test_band_normalises_over_irregular_segments_and_preserves_a_constant():
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM,
        np.array([1000.0, 1010.0, 1030.0, 1100.0, 1140.0], dtype=np.float64),
        breaks=(3,),
    )
    shape = np.array([2.0, 1.0, 0.0, 0.5, 1.0], dtype=np.float64)
    band = BandResponse(grid, shape)

    assert band.grid is grid
    np.testing.assert_array_equal(shape, [2.0, 1.0, 0.0, 0.5, 1.0])
    shape[:] = 1.0
    np.testing.assert_allclose(
        band.normalised_shape, np.array([2, 1, 0, 0.5, 1], dtype=np.float64) / 55
    )
    np.testing.assert_allclose(band.coefficients, np.array([10, 15, 0, 10, 20]) / 55)
    assert grid.integrate(band.normalised_shape) == pytest.approx(1.0, rel=1e-14)
    assert band.mean(np.full(5, 7.5, dtype=np.float64)) == pytest.approx(7.5, rel=1e-14)


def test_band_rejects_mixed_precision_without_converting():
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([1600.0, 1610.0], dtype=np.float64)
    )
    samples = np.array([3.0, 1.0], dtype=np.float32)
    with pytest.raises(ValueError, match="same dtype"):
        BandResponse(grid, cast(NDArray[np.float64], samples))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_band_mean_retains_precision(dtype):
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([1000, 1002], dtype=dtype))
    band = BandResponse(grid, np.array([3, 1], dtype=dtype))
    assert grid.integration_weights.dtype == band.normalised_shape.dtype == band.coefficients.dtype
    assert band.coefficients.dtype == np.dtype(dtype)
    integral = grid.integrate(band.normalised_shape)
    mean = band.mean(np.array([2, 10], dtype=dtype))
    assert isinstance(integral, dtype) and integral == 1
    assert isinstance(mean, dtype) and mean == 4


def test_band_is_invariant_to_scale_beyond_the_unscaled_integral_range():
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([1600.0, 1610.0], dtype=np.float64)
    )
    ordinary = BandResponse(grid, np.array([1.0, 0.5], dtype=np.float64))
    extreme = BandResponse(grid, np.array([1e308, 5e307], dtype=np.float64))
    np.testing.assert_array_equal(extreme.normalised_shape, ordinary.normalised_shape)
    np.testing.assert_array_equal(extreme.coefficients, ordinary.coefficients)
    assert extreme.mean(np.full(2, 7.5, dtype=np.float64)) == pytest.approx(7.5, rel=1e-14)


@pytest.mark.parametrize("shape", [[1e308, 1e-308], [1.0, 1.0]])
def test_band_reports_unrepresentable_normalisation(shape):
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([1e-310, 2e-310], dtype=np.float64)
    )
    with pytest.raises(ValueError, match="float64 range"):
        BandResponse(grid, np.array(shape, dtype=np.float64))


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ([[1.0, 1.0]], "matching the grid length"),
        ([1.0], "matching the grid length"),
        ([-1.0, 1.0], "finite and nonnegative"),
        ([1.0, np.inf], "finite and nonnegative"),
        ([0.0, 0.0], "nonzero integral"),
    ],
)
def test_band_rejects_invalid_response_shape(shape, message):
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, np.array([1000.0, 1200.0], dtype=np.float64)
    )
    with pytest.raises(ValueError, match=message):
        BandResponse(grid, np.array(shape, dtype=np.float64))


@pytest.mark.parametrize("samples", [[1.0], [1.0, np.nan]])
def test_band_mean_requires_finite_samples_aligned_with_grid(samples):
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([1000.0, 1200.0], dtype=np.float64)
    )
    band = BandResponse(grid, np.array([1.0, 1.0], dtype=np.float64))
    with pytest.raises(ValueError, match="finite vector matching the grid length"):
        band.mean(np.array(samples, dtype=np.float64))
