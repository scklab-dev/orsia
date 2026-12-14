from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.differentiate import jacobian as finite_jacobian

from orsia_foundations import forwarddiff as fd
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.precision import Float, FloatArray
from orsia_radiative.absorption import (
    layer_absorption_optical_depth,
    layer_water_continuum_optical_depth,
)
from orsia_radiative.column import transmission as column_transmission


def _transmit[P: Float](depth: FloatArray[P] | fd.Dual[P]) -> FloatArray[P] | fd.Dual[P]:
    values = depth.value if isinstance(depth, fd.Dual) else depth
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.arange(1, values.shape[1] + 1, dtype=values.dtype)
    )
    if isinstance(depth, fd.Dual):
        return column_transmission(grid, vertical_extinction_depth=depth, zenith_cosine=1.0)
    return column_transmission(grid, vertical_extinction_depth=depth, zenith_cosine=1.0)


def test_vertical_absorption_analytic_column():
    amounts = np.array([[1e20, 2e20], [3e20, 4e20]], dtype=np.float64)
    sigma = 1e-20 * np.array([[[1.0, 0.0], [2.0, 0.0]], [[3.0, 0.0], [4.0, 0.0]]], dtype=np.float64)

    depth = layer_absorption_optical_depth(amounts, sigma)

    np.testing.assert_allclose(depth, [[5.0, 0.0], [25.0, 0.0]])
    np.testing.assert_allclose(_transmit(depth), [np.exp(-30), 1.0], atol=0)


def test_vertical_absorption_analytic_column_jacobian():
    amounts = np.array([[1e20, 2e20], [3e20, 4e20]], dtype=np.float64)
    sigma = 1e-20 * np.array(
        [[[1.0, 0.0, 0.25], [2.0, 0.0, 0.5]], [[3.0, 0.0, 0.1], [4.0, 0.0, 0.2]]], dtype=np.float64
    )

    def column[T: (NDArray[np.float64], fd.Dual[np.float64])](state: T) -> T:
        depth = layer_absorption_optical_depth(fd.reshape(state, amounts.shape), sigma)
        return cast(T, _transmit(depth))

    state = amounts.ravel()
    value, jacobian = fd.jacobian(column, state, block_size=2)
    expected = np.exp(np.array([-30.0, 0.0, -2.35], dtype=np.float64))
    expected_jacobian = -expected[:, None] * sigma.reshape(-1, expected.size).T
    np.testing.assert_allclose(column(state), expected, atol=0)
    np.testing.assert_allclose(value, column(state), rtol=1e-14, atol=0)
    np.testing.assert_allclose(jacobian, expected_jacobian, rtol=1e-14, atol=0)
    assert value[1] == 1.0
    np.testing.assert_array_equal(jacobian[1], np.zeros(state.size, dtype=np.float64))


def test_vertical_absorption_jacobian_matches_finite_differences():
    amounts = 1e20 * np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    sigma = 1e-20 * np.array(
        [[[0.4, 0.0, 0.01], [0.1, 0.0, 0.3]], [[0.2, 0.0, 0.1], [0.05, 0.0, 0.2]]], dtype=np.float64
    )

    def transmission[T: (NDArray[np.float64], fd.Dual[np.float64])](state: T) -> T:
        column = fd.reshape(state, (2, 2))
        return cast(T, _transmit(layer_absorption_optical_depth(column, sigma)))

    # Perturb dimensionless scales near one, not the molecular amounts near 1e20.
    def scaled_transmission(scales):
        return transmission(scales * amounts)

    _, jacobian = fd.jacobian(transmission, amounts, block_size=2)
    reference = finite_jacobian(
        lambda points: np.apply_along_axis(scaled_transmission, 0, points),
        np.ones_like(amounts),
        tolerances={"rtol": 1e-10, "atol": 1e-12},
    )
    assert np.all(reference.success), reference
    np.testing.assert_allclose(jacobian * amounts, reference.df, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vertical_absorption_numpy_sum_overflow_is_opaque(dtype):
    depths = np.full((2, 2), np.finfo(dtype).max, dtype=dtype)
    transmission = _transmit(depths)
    assert isinstance(transmission, np.ndarray)
    assert transmission.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(transmission, [0.0, 0.0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_absorption_retains_dtype_and_dual_direction(dtype):
    amounts = np.array([[1, 2], [3, 4]], dtype=dtype)
    sigma = np.array([[[0.5, 0.5], [0.25, 0.25]], [[0.125, 0.125], [0.25, 0.25]]], dtype=dtype)
    dual = fd.Dual(amounts, np.ones((2, 2, 1), dtype=dtype))
    depth = layer_absorption_optical_depth(amounts, sigma)
    dual_depth = layer_absorption_optical_depth(dual, sigma)
    transmission = _transmit(depth)
    dual_transmission = _transmit(dual_depth)
    assert isinstance(transmission, np.ndarray) and isinstance(dual_transmission, fd.Dual)
    for array in (
        depth,
        dual_depth.value,
        dual_depth.derivatives,
        transmission,
        dual_transmission.value,
        dual_transmission.derivatives,
    ):
        assert array.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(depth, [[1, 1], [1.375, 1.375]])
    np.testing.assert_array_equal(dual_depth.derivatives, [[[0.75], [0.75]], [[0.375], [0.375]]])
    expected = np.exp(dtype(-2.375))
    np.testing.assert_allclose(
        transmission, [expected, expected], rtol=2 * np.finfo(dtype).eps, atol=0
    )
    np.testing.assert_allclose(dual_transmission.value, transmission, atol=0)
    np.testing.assert_allclose(
        dual_transmission.derivatives, [[-dtype(1.125) * expected]] * 2, atol=0
    )


def test_absorption_rejects_mixed_operands():
    sigma = np.ones((1, 1, 1), dtype=np.float64)
    amounts = np.ones((1, 1), dtype=np.float32)
    dual = fd.Dual(amounts, amounts[..., None])
    with pytest.raises(ValueError, match="same dtype"):
        layer_absorption_optical_depth(amounts, sigma)
    with pytest.raises(ValueError, match="same dtype"):
        layer_absorption_optical_depth(dual, sigma)  # pyrefly: ignore [no-matching-overload]
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="spectral dtype"):
        bad = cast(NDArray[np.float32], np.ones((1, 2), dtype=np.float16))
        column_transmission(grid, vertical_extinction_depth=bad, zenith_cosine=1.0)


def test_continuum_float32_representable_factors_and_mixed_dtype_rejection():
    coefficients = np.array([[0.125]], dtype=np.float32)
    integrals = np.array([2], dtype=np.float32)
    depth = layer_water_continuum_optical_depth(
        self_coefficients_m5=coefficients,
        foreign_coefficients_m5=coefficients,
        self_density_product_m5_inv=integrals,
        foreign_density_product_m5_inv=integrals,
    )
    assert depth.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(depth, [[0.5]])
    with pytest.raises(ValueError, match="same dtype"):
        layer_water_continuum_optical_depth(
            self_coefficients_m5=coefficients,
            foreign_coefficients_m5=coefficients,
            self_density_product_m5_inv=integrals,
            foreign_density_product_m5_inv=integrals.astype(np.float64),
        )


def test_absorption_checks_physical_domain_for_dual_primals():
    negative_amount = fd.Dual(
        np.array([[-1.0]], dtype=np.float64), np.ones((1, 1, 1), dtype=np.float64)
    )
    with pytest.raises(ValueError, match="nonnegative"):
        layer_absorption_optical_depth(negative_amount, np.ones((1, 1, 1), dtype=np.float64))


def test_absorption_rejects_misaligned_layers_and_negative_depth():
    with pytest.raises(ValueError, match="matching"):
        layer_absorption_optical_depth(
            np.ones((2, 1), dtype=np.float64), np.ones((1, 1, 2), dtype=np.float64)
        )
    with pytest.raises(ValueError, match="vertical_extinction_depth"):
        _transmit(np.array([[-1.0, 0.0]], dtype=np.float64))


def test_water_continuum_products_add_to_line_optical_depth():
    continuum = layer_water_continuum_optical_depth(
        self_coefficients_m5=1e-55 * np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        foreign_coefficients_m5=1e-55 * np.array([[8.0, 1.0], [6.0, 7.0]], dtype=np.float64),
        self_density_product_m5_inv=np.array([1e54, 0.0], dtype=np.float64),
        foreign_density_product_m5_inv=np.array([0.0, 1e54], dtype=np.float64),
    )
    np.testing.assert_allclose(continuum, [[0.1, 0.2], [0.6, 0.7]], atol=0)
    lines = np.array([[0.2, 0.3], [0.4, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(
        _transmit(lines + continuum),
        np.exp(np.array([-1.3, -1.2], dtype=np.float64)),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"foreign_coefficients_m5": np.ones((1, 3), dtype=np.float64)}, "matching"),
        ({"self_density_product_m5_inv": np.ones(2, dtype=np.float64)}, "matching"),
        ({"foreign_density_product_m5_inv": np.array([-1.0], dtype=np.float64)}, "nonnegative"),
        ({"self_coefficients_m5": np.full((1, 2), np.nan, dtype=np.float64)}, "finite"),
        (
            {"self_coefficients_m5": np.full((1, 2), 1e308, dtype=np.float64)},
            "depth must be finite",
        ),
    ],
)
def test_water_continuum_depth_checks_inputs(change, message):
    fields = dict(
        self_coefficients_m5=np.ones((1, 2), dtype=np.float64),
        foreign_coefficients_m5=np.ones((1, 2), dtype=np.float64),
        self_density_product_m5_inv=np.array([2.0], dtype=np.float64),
        foreign_density_product_m5_inv=np.array([1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match=message):
        layer_water_continuum_optical_depth(**(fields | change))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_absorption_differentiates_both_factors(dtype):
    amounts = np.array([[2, 3]], dtype=dtype)
    sections = np.array([[[4, 5], [6, 7]]], dtype=dtype)
    dn = np.array([[[1, 0], [0, -2]]], dtype=dtype)
    ds = np.array([[[[3, 0], [1, -4]], [[0, 2], [1, 0]]]], dtype=dtype)
    active_sections = fd.Dual(sections, ds)
    sigma_only = layer_absorption_optical_depth(amounts, active_sections)
    both = layer_absorption_optical_depth(fd.Dual(amounts, dn), active_sections)
    np.testing.assert_array_equal(sigma_only.derivatives, [[[6, 6], [5, -8]]])
    np.testing.assert_array_equal(both.value, [[26, 31]])
    np.testing.assert_array_equal(both.derivatives, [[[10, -6], [10, -22]]])
    assert both.value.dtype == both.derivatives.dtype == dtype
    with pytest.raises(ValueError, match="direction count"):
        layer_absorption_optical_depth(fd.Dual(amounts, dn[..., :1]), active_sections)


def test_absorption_accumulates_in_float32_not_just_rounding_the_result():
    amounts = np.array([[2**24, 1, 1]], dtype=np.float32)
    sigma = np.ones((1, 3, 1), dtype=np.float32)
    depth = layer_absorption_optical_depth(amounts, sigma)
    dual = layer_absorption_optical_depth(fd.Dual(amounts, amounts[..., None]), sigma)
    np.testing.assert_array_equal(depth, [[2**24]])
    np.testing.assert_array_equal(dual.value, depth)
    np.testing.assert_array_equal(dual.derivatives[..., 0], depth)
