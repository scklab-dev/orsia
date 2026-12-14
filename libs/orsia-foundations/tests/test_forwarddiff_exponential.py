"""Check exponential kernels against product rules and high-precision arithmetic."""

from decimal import Decimal, localcontext
from typing import cast

import numpy as np
import pytest

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import FloatArray


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def assert_close(actual, expected, dtype, *, extreme=False):
    tolerance = (
        (2e-4 if extreme else 4e-6) if dtype == np.float32 else (4e-12 if extreme else 3e-14)
    )
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=0)


def test_scaled_affine_product_preserves_cancelled_exponent_and_direction(dtype):
    large = dtype(1e38 if dtype == np.float32 else 1e308)
    offset = dtype(-110.0 if dtype == np.float32 else -900.0)
    coordinates = (
        fd.Dual(large, np.array([large, large], dtype=dtype)),
        fd.Dual(large, np.array([large, 0.0], dtype=dtype)),
    )
    result = fd.affine_exp_product(
        np.array(0.0, dtype=dtype), coordinates, (4.0, -4.0), (np.array(0.0, dtype=dtype),)
    )
    np.testing.assert_array_equal(result.derivatives, np.zeros(2, dtype=np.float64))
    result = fd.affine_exp_product(
        np.array(offset),
        (fd.Dual(dtype(1), np.array([large], dtype=dtype)),),
        (-2.0,),
        (np.array(large),),
    )
    with localcontext() as ctx:
        ctx.prec = 100
        gain = Decimal(float(large))
        expected = (Decimal(float(offset)) - 2).exp() * gain
        tangent = -2 * expected * gain
    assert result.value.dtype == result.derivatives.dtype == dtype
    assert_close(result.value, float(expected), dtype)
    assert_close(result.derivatives, [float(tangent)], dtype)


def test_scaled_weighted_product_spans_internal_exponent_limits(dtype):
    scales = np.array([-5e18, 5e18], dtype=dtype)
    weights = np.ones(2, dtype=dtype)
    x = np.array(1.0, dtype=dtype)
    zero = np.array(0.0, dtype=dtype)
    assert fd.weighted_scaled_exp_product(x, zero, scales, weights) == 0
    with pytest.raises(FloatingPointError, match="value"):
        fd.weighted_scaled_exp_product(x, x, scales, weights)
    with pytest.raises(ValueError, match="weights"):
        fd.weighted_scaled_exp_product(x, x, scales, np.zeros_like(weights))


def test_scaled_weighted_product_recovers_overflowing_exponential(dtype):
    scale = dtype(110 if dtype == np.float32 else 900)
    gain = dtype(1e-38 if dtype == np.float32 else 1e-308)
    x = fd.Dual(dtype(1), np.array([0.5, -2.0], dtype=dtype))
    scales = np.array([scale, -scale], dtype=dtype)[::-1]
    weights = np.array([3, 1], dtype=dtype)[::-1]
    result = fd.weighted_scaled_exp_product(x, np.array(-gain), scales, weights)
    with localcontext() as ctx:
        ctx.prec = 100
        s, g = Decimal(float(scale)), -Decimal(float(gain))
        high, low = s.exp(), (-s).exp()
        expected = g * (3 * high + low) / 4
        slope = g * s * (3 * high - low) / 4
    assert result.value.dtype == result.derivatives.dtype == dtype
    assert_close(result.value, float(expected), dtype)
    assert_close(result.derivatives, [float(slope / 2), float(-2 * slope)], dtype)


@pytest.mark.parametrize("mixed", [None, "offset", "coordinate", "factor"])
def test_scaled_affine_product_common_dtype(dtype, mixed):
    other = np.float64 if dtype is np.float32 else np.float32
    offset = np.array(0, dtype=other if mixed == "offset" else dtype)
    x = np.array([[0], [1]], dtype=other if mixed == "coordinate" else dtype)
    f = np.array([1, 0, -2], dtype=other if mixed == "factor" else dtype)[::-1]
    dx = np.broadcast_to(np.array([1, 0], dtype=x.dtype), x.shape + (2,))
    df = np.broadcast_to(np.array([0, 1], dtype=f.dtype), f.shape + (2,))
    if mixed is not None:
        with pytest.raises(ValueError, match="same dtype"):
            fd.affine_exp_product(offset, (fd.Dual(x, dx),), (0.5,), (fd.Dual(f, df),))
        return
    value = fd.affine_exp_product(offset, (x,), (np.float64(0.5),), (f,))
    result = fd.affine_exp_product(offset, (fd.Dual(x, dx),), (0.5,), (fd.Dual(f, df),))
    exp = np.exp(0.5 * x.astype(np.float64))
    assert value.dtype == result.value.dtype == result.derivatives.dtype == dtype
    assert_close(value, exp * f, dtype)
    np.testing.assert_array_equal(value, result.value)
    assert_close(
        result.derivatives,
        np.stack((0.5 * exp * f, np.broadcast_to(exp, result.shape)), axis=-1),
        dtype,
    )


@pytest.mark.parametrize("mixed", [None, "coordinate", "gain", "scales", "weights"])
def test_scaled_weighted_product_common_dtype(dtype, mixed):
    other = np.float64 if dtype is np.float32 else np.float32
    x = np.array([[0], [1]], dtype=other if mixed == "coordinate" else dtype)
    g = np.array([0, -2, 1], dtype=other if mixed == "gain" else dtype)
    s = np.array([-0.5, 1], dtype=other if mixed == "scales" else dtype)
    w = np.array([3, 1], dtype=other if mixed == "weights" else dtype)
    dx = np.ones(x.shape + (1,), dtype=x.dtype)
    dg = np.ones(g.shape + (1,), dtype=g.dtype)
    if mixed is not None:
        with pytest.raises(ValueError, match="same dtype"):
            fd.weighted_scaled_exp_product(fd.Dual(x, dx), fd.Dual(g, dg), s, w)
        return
    active_x = fd.weighted_scaled_exp_product(fd.Dual(x, dx), g, s, w)
    active_g = fd.weighted_scaled_exp_product(x, fd.Dual(g, dg), s, w)
    value = fd.weighted_scaled_exp_product(x, g, s, w)
    terms = w * np.exp(s * x.astype(np.float64))
    mean = terms.sum(axis=-1, keepdims=True) / w.sum()
    slope = (s * terms).sum(axis=-1, keepdims=True) / w.sum()
    assert value.dtype == dtype
    assert_close(value, mean * g, dtype)
    for result, expected in ((active_x, slope * g), (active_g, np.broadcast_to(mean, value.shape))):
        assert result.value.dtype == result.derivatives.dtype == dtype
        np.testing.assert_array_equal(result.value, value)
        assert_close(result.derivatives, expected[..., None], dtype)


@pytest.mark.parametrize("kernel", ["affine", "weighted"])
def test_scaled_products_validate_float32_output_range(kernel):
    x, zero, one = (np.array(v, dtype=np.float32) for v in (100, 0, 1))
    gain = fd.Dual(zero, np.ones(1, dtype=np.float32))
    if kernel == "affine":
        with pytest.raises(FloatingPointError, match="value"):
            fd.affine_exp_product(zero, (x,), (1.0,), (one,))
        with pytest.raises(FloatingPointError, match="tangent"):
            fd.affine_exp_product(zero, (x,), (1.0,), (gain,))
    else:
        weights = one[None]
        with pytest.raises(FloatingPointError, match="value"):
            fd.weighted_scaled_exp_product(x, one, weights, weights)
        with pytest.raises(FloatingPointError, match="tangent"):
            fd.weighted_scaled_exp_product(x, gain, weights, weights)


def test_scaled_affine_product_rounds_at_float32_overflow_boundary():
    one = np.array(1, dtype=np.float32)
    zero = np.zeros_like(one)
    largest = np.array([-np.finfo(np.float32).max, np.finfo(np.float32).max], dtype=np.float32)
    # exp(2**-26) moves the magnitudes just above float32 max, below the midpoint.
    result = fd.affine_exp_product(zero, (one,), (2.0**-26,), (largest,))
    np.testing.assert_array_equal(result, largest)


@pytest.mark.parametrize("dtype_code", ["f2", "i4", np.dtype(np.float32).newbyteorder("S")])
def test_scaled_affine_product_preserves_native_dtype_validation(dtype_code):
    offset = np.array(0, dtype=np.float64)
    wrong = cast(FloatArray[np.float32], np.array(1, dtype=dtype_code))
    with pytest.raises(ValueError, match="float32|float64"):
        fd.affine_exp_product(offset, (wrong,), (1.0,), ())


def test_exp_product_broadcast_product_rule(dtype):
    x = np.array([[-0.3], [0.4]], dtype=dtype)
    a = np.array([0.0, -2.0, 3.0], dtype=dtype)
    b = np.array([[1.2], [0.7]], dtype=dtype)
    dx = np.array([[[1.0, -2.0]], [[-0.4, 0.5]]], dtype=dtype)
    da = np.array([[0.3, 0.4], [0.2, -0.1], [-0.7, 0.2]], dtype=dtype)
    db = np.array([[[0.1, -0.2]], [[0.4, 0.6]]], dtype=dtype)
    result = fd.exp_product(fd.Dual(x, dx), fd.Dual(a, da), fd.Dual(b, db))
    expected = np.exp(x) * a * b
    tangent = np.exp(x)[..., None] * (
        (a * b)[..., None] * dx + b[..., None] * da + a[..., None] * db
    )
    assert_close(result.value, expected, dtype)
    assert_close(result.derivatives, tangent, dtype)
    assert result.value.dtype == result.derivatives.dtype == dtype
    np.testing.assert_array_equal(result.value, fd.exp_product(x, a, b))
    before = result.value.copy()
    x[:] = 9
    a[:] = 9
    b[:] = 9
    np.testing.assert_array_equal(result.value, before)
    assert not result.value.flags.writeable and not result.derivatives.flags.writeable


@pytest.mark.parametrize("zero_count", [0, 1, 2, 3])
def test_exp_product_zero_factors(dtype, zero_count):
    factors = np.array([0.0] * zero_count + [-2.0] * (3 - zero_count), dtype=dtype)
    duals = [fd.Dual(v, np.eye(3, dtype=dtype)[i]) for i, v in enumerate(factors)]
    result = fd.exp_product(dtype(0), *duals)
    expected = np.array([np.prod(np.delete(factors, i)) for i in range(3)], dtype=dtype)
    assert_close(result.value, np.prod(factors), dtype)
    assert_close(result.derivatives, expected, dtype)


@pytest.mark.parametrize("exponent", [-1000.0, 0.0, 1000.0])
def test_exp_product_decimal_extremes(exponent):
    a, b = np.float64(1e200), np.float64(-1e100)
    if exponent > 0:
        a, b = np.float64(1e-200), np.float64(-1e-100)
    if exponent == 0:
        a, b = np.float64(1e300), np.float64(1e-300)
    result = fd.exp_product(fd.Dual(exponent, np.array([1e-100], dtype=np.float64)), a, b)
    with localcontext() as ctx:
        ctx.prec = 100
        expected = Decimal(exponent).exp() * Decimal(float(a)) * Decimal(float(b))
        tangent = expected * Decimal(1e-100)
    assert_close(result.value, float(expected), np.float64, extreme=True)
    assert_close(result.derivatives, float(tangent), np.float64, extreme=True)


def test_exp_product_intermediate_range_and_cancellation(dtype):
    large = dtype(1e30 if dtype == np.float32 else 1e300)
    x = dtype(-100 if dtype == np.float32 else -800)
    result = fd.exp_product(fd.Dual(x, np.array([large], dtype=dtype)))
    with localcontext() as ctx:
        ctx.prec = 100
        expected = float(Decimal(float(x)).exp() * Decimal(float(large)))
    assert_close(result.derivatives, [expected], dtype, extreme=True)
    assert fd.exp_product(dtype(0), large, large, 1 / large, 1 / large) == pytest.approx(
        1, rel=2e-4
    )
    cancellation = fd.exp_product(
        dtype(1000),
        fd.Dual(dtype(1), np.array([1], dtype=dtype)),
        fd.Dual(dtype(0), np.array([0], dtype=dtype)),
    )
    assert cancellation.value == 0 and cancellation.derivatives[0] == 0
    # A finite zero primal can coexist with an overflowing derivative.
    with pytest.raises(FloatingPointError, match="tangent"):
        fd.exp_product(dtype(1000), fd.Dual(dtype(0), np.array([1], dtype=dtype)))
    # Cancel derivative contributions before applying the large exponential.
    result = fd.exp_product(
        dtype(1000),
        fd.Dual(dtype(0), np.array([1], dtype=dtype)),
        fd.Dual(dtype(0), np.array([-1], dtype=dtype)),
    )
    assert result.value == 0 and result.derivatives[0] == 0


@pytest.mark.parametrize("axes", [None, (), 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("active", [(True, False), (False, True), (True, True)])
def test_weighted_exp_mean_rule(dtype, axes, keepdims, active):
    x = np.linspace(-0.4, 0.6, 24, dtype=dtype).reshape(2, 3, 4)[:, :, ::-1]
    w = np.array([[[1.0], [0.5], [2.0]]], dtype=dtype)
    dx = np.full(x.shape + (2,), 0.2, dtype=dtype)
    dw = np.array([[[[0.1, -0.2]], [[0.2, 0.1]], [[-0.1, 0.3]]]], dtype=dtype)
    result = fd.weighted_exp_mean(
        fd.Dual(x, dx) if active[0] else x,
        fd.Dual(w, dw) if active[1] else w,
        axis=axes,
        keepdims=keepdims,
    )
    assert isinstance(result, fd.Dual)
    normalized = (
        tuple(range(3)) if axes is None else ((axes % 3,) if isinstance(axes, int) else axes)
    )
    broadcast_weights = np.broadcast_to(w, x.shape)
    total = np.sum(broadcast_weights, axis=normalized, keepdims=True)
    mean = np.sum(broadcast_weights * np.exp(x), axis=normalized, keepdims=True) / total
    terms = np.zeros(x.shape + (2,), dtype=dtype)
    if active[0]:
        terms += (w * np.exp(x))[..., None] * dx
    if active[1]:
        terms += (np.exp(x) - mean)[..., None] * dw
    tangent = np.sum(terms, axis=normalized, keepdims=True) / total[..., None]
    if not keepdims:
        mean = np.squeeze(mean, axis=normalized)
        tangent = np.squeeze(tangent, axis=normalized)
    assert_close(result.value, mean, dtype)
    np.testing.assert_allclose(
        result.derivatives,
        tangent,
        rtol=5e-6 if dtype == np.float32 else 1e-13,
        atol=2e-7 if dtype == np.float32 else 5e-16,
    )
    assert result.value.dtype == result.derivatives.dtype == dtype
    np.testing.assert_array_equal(
        result.value, fd.weighted_exp_mean(x, w, axis=axes, keepdims=keepdims)
    )


def decimal_mean(x, w, dx, dw):
    with localcontext() as ctx:
        ctx.prec = 100
        xs, ws, dxs, dws = ([Decimal(float(v)) for v in a] for a in (x, w, dx, dw))
        total = sum(ws, Decimal(0))
        mean = (
            sum((weight * value.exp() for value, weight in zip(xs, ws, strict=True)), Decimal(0))
            / total
        )
        derivative = (
            sum(
                weight * value.exp() * seed + (value.exp() - mean) * weight_seed
                for value, weight, seed, weight_seed in zip(xs, ws, dxs, dws, strict=True)
            )
            / total
        )
        return float(mean), float(derivative)


@pytest.mark.parametrize(
    "case", ["large_weights", "small_weights", "zero_weight", "underflow", "overflow_exp"]
)
def test_weighted_exp_mean_decimal_extremes(dtype, case):
    large = 1e30 if dtype == np.float32 else 1e300
    depth = 100 if dtype == np.float32 else 800
    x, w, dx, dw = [0.1, -0.2], [large, large], [0.2, -0.1], [large / 3, -large / 2]
    if case == "small_weights":
        w, dw = [1 / large, 2 / large], [1 / large, -1 / large]
    elif case == "zero_weight":
        x, w, dx, dw = [depth, 0], [0, large], [0, 0], [1 / large, 0]
    elif case == "underflow":
        x, w, dx, dw = [-depth, -depth - 1], [1, 2], [large, -large / 2], [0, 0]
    elif case == "overflow_exp":
        x, w, dx, dw = [depth, 0], [1 / large, large], [0.1, 0.2], [0, 0]
    x, w, dx, dw = (np.array(a, dtype=dtype) for a in (x, w, dx, dw))
    result = fd.weighted_exp_mean(fd.Dual(x, dx[:, None]), fd.Dual(w, dw[:, None]))
    mean, tangent = decimal_mean(x, w, dx, dw)
    assert_close(result.value, dtype(mean), dtype, extreme=True)
    assert_close(result.derivatives, [dtype(tangent)], dtype, extreme=True)


def test_weighted_exp_mean_constant_and_scaling(dtype):
    weights = np.array([1.0, 2.0, 3.0], dtype=dtype)
    result = fd.weighted_exp_mean(dtype(50), fd.Dual(weights, np.ones((3, 1), dtype=dtype)))
    assert result.derivatives[0] == 0
    x = np.array([0.1, -0.2, 0.3], dtype=dtype)
    expected = fd.weighted_exp_mean(x, weights)
    for scale in [1e-20, 1e20]:
        assert_close(fd.weighted_exp_mean(x, weights * dtype(scale)), expected, dtype, extreme=True)
    # Directions that only scale the weights leave the normalized mean unchanged.
    result = fd.weighted_exp_mean(x, fd.Dual(weights, weights[:, None]))
    assert abs(result.derivatives[0]) < (2e-7 if dtype == np.float32 else 1e-15)


def test_empty_shapes_and_zero_directions(dtype):
    empty = np.empty((0, 3), dtype=dtype)
    result = fd.exp_product(fd.Dual(empty, np.empty((0, 3, 0), dtype=dtype)), dtype(2))
    assert result.shape == (0, 3) and result.derivatives.shape == (0, 3, 0)
    result = fd.weighted_exp_mean(
        fd.Dual(empty, np.empty((0, 3, 0), dtype=dtype)), dtype(1), axis=1
    )
    assert result.shape == (0,) and result.derivatives.shape == (0, 0)
    result = fd.weighted_exp_mean(fd.Dual(dtype(0), np.empty((0,), dtype=dtype)), dtype(1))
    assert result.shape == () and result.derivatives.shape == (0,)
    with pytest.raises(ValueError, match="positive sum"):
        fd.weighted_exp_mean(empty, dtype(1), axis=0)
    assert fd.exp_product(dtype(0)) == 1


def test_exponential_kernel_errors_and_error_policy(dtype):
    x = fd.Dual(dtype(0), np.ones(1, dtype=dtype))
    y = fd.Dual(dtype(0), np.ones(2, dtype=dtype))
    for function in [fd.exp_product, fd.weighted_exp_mean]:
        with pytest.raises(ValueError, match="direction counts"):
            function(x, y)
        with pytest.raises(ValueError, match="finite"):
            function(dtype(np.nan), dtype(1))
        with pytest.raises(ValueError, match="dtype"):
            function(cast(FloatArray[np.float32], np.array([1], dtype=np.int64)), dtype(1))
        with pytest.raises(ValueError):
            function(np.ones(2, dtype=dtype), np.ones(3, dtype=dtype))
        with pytest.raises(FloatingPointError):
            function(dtype(1000), dtype(1))
    for weights in [np.array([0, 0], dtype=dtype), np.array([1, -1], dtype=dtype)]:
        with pytest.raises(ValueError, match="positive sum"):
            fd.weighted_exp_mean(dtype(0), weights)
    for axis in [2, (0, 0)]:
        with pytest.raises(ValueError, match="ax"):
            fd.weighted_exp_mean(np.ones(2, dtype=dtype), dtype(1), axis=axis)
    with np.errstate(all="raise"):
        fd.exp_product(dtype(-1000), dtype(0))
        fd.weighted_exp_mean(np.array([-1000, 1000], dtype=dtype), np.array([1, 0], dtype=dtype))
        assert all(value == "raise" for value in np.geterr().values())


def test_exponential_composition_jacobian():
    def model(x):
        return fd.weighted_exp_mean(fd.exp_product(x, x, 0.2), x + 2)

    x = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    value, jacobian = fd.jacobian(model, x, block_size=1)
    np.testing.assert_array_equal(value, model(x))
    step = 1e-5
    expected = np.array(
        [
            (model(x + step * d) - model(x - step * d)) / (2 * step)
            for d in np.eye(3, dtype=np.float64)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(jacobian, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("shape,axis", [((), None), ((3,), ()), ((0, 3), ()), ((2, 0), 0)])
@pytest.mark.parametrize("count", [0, 1, 4])
def test_weighted_mean_shapes(dtype, shape, axis, count):
    x = np.ones(shape, dtype=dtype)
    dx = np.zeros(shape + (count,), dtype=dtype)
    result = fd.weighted_exp_mean(fd.Dual(x, dx), dtype(1), axis=axis)
    expected_shape = (0,) if shape == (2, 0) else shape
    assert result.shape == expected_shape
    assert result.derivatives.shape == expected_shape + (count,)
    np.testing.assert_array_equal(result.derivatives, 0)
    only_weights = fd.weighted_exp_mean(
        x, fd.Dual(dtype(1), np.ones(count, dtype=dtype)), axis=axis
    )
    assert only_weights.shape == expected_shape
    assert only_weights.derivatives.shape == expected_shape + (count,)
    np.testing.assert_array_equal(only_weights.derivatives, 0)


def test_large_signed_tangent_cancellation(dtype):
    x = dtype(50 if dtype == np.float32 else 500)
    seed = dtype(1e30 if dtype == np.float32 else 1e300)
    result = fd.exp_product(
        fd.Dual(x, np.array([seed], dtype=dtype)), fd.Dual(dtype(1), np.array([-seed], dtype=dtype))
    )
    assert np.isfinite(result.value) and result.derivatives[0] == 0
    result = fd.weighted_exp_mean(
        fd.Dual(np.array([x, x], dtype=dtype), np.array([[seed], [-seed]], dtype=dtype)), dtype(1)
    )
    assert np.isfinite(result.value) and result.derivatives[0] == 0


def test_exponential_common_dtype(dtype):
    other = np.float64 if dtype is np.float32 else np.float32
    x = fd.Dual(dtype(0.1), np.ones(2, dtype=dtype))
    with pytest.raises(ValueError, match="same dtype"):
        fd.exp_product(dtype(0.1), 1.0, x, other(2))
    with pytest.raises(ValueError, match="same dtype"):
        fd.exp_product(0.0, other(1), dtype(2))
    with pytest.raises(ValueError, match="same dtype"):
        fd.weighted_exp_mean(other(0.1), x)
    assert fd.exp_product(dtype(0), 1.0).dtype == dtype
    assert fd.exp_product(0.0, 1.0, dtype(2)).dtype == dtype
    assert fd.weighted_exp_mean(dtype(0), 1.0).dtype == dtype


def test_weight_sum_overflow_and_subnormal_weights(dtype):
    maximum = np.finfo(dtype).max
    minimum = np.nextafter(dtype(0), dtype(1))
    for weight in [maximum, minimum]:
        w = np.array([weight, weight], dtype=dtype)
        result = fd.weighted_exp_mean(np.array([0.0, 0.5], dtype=dtype), w)
        assert_close(result, (1 + np.exp(dtype(0.5))) / 2, dtype, extreme=True)


def test_close_exponent_weight_derivative(dtype):
    epsilon = dtype(4 * np.finfo(dtype).eps)
    x = np.array([0, epsilon], dtype=dtype)
    w = np.ones(2, dtype=dtype)
    dw = np.array([1, -1], dtype=dtype)
    result = fd.weighted_exp_mean(x, fd.Dual(w, dw[:, None]))
    expected = -np.expm1(float(epsilon)) / 2
    assert_close(result.derivatives, [expected], dtype)
    for scale in [1.0, 1e20, 1e-20]:
        weights = w * dtype(scale)
        seeds = np.array([[weights[0]], [0]], dtype=dtype)
        result = fd.weighted_exp_mean(x, fd.Dual(weights, seeds))
        assert_close(result.derivatives, [expected / 2], dtype, extreme=True)


def test_exponential_kernels_public_exports():
    assert "exp_product" in fd.__all__
    assert "weighted_exp_mean" in fd.__all__
