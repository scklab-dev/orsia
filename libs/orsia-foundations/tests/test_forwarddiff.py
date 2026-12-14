"""Analytic, independent difference and representation checks for forward mode."""

import operator
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
from scipy import special
from scipy.differentiate import derivative as finite_derivative
from scipy.differentiate import jacobian as finite_jacobian

from orsia_foundations import forwarddiff as fd


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def dual(value, dtype, k=3):
    value = np.asarray(value, dtype=dtype)
    seeds = (np.arange(value.size * k, dtype=dtype).reshape(value.shape + (k,)) + 1) / 7
    return fd.Dual(value, seeds)


def close(actual, expected, dtype):
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3e-6 if dtype == np.float32 else 2e-14,
        atol=3e-6 if dtype == np.float32 else 2e-14,
    )


@pytest.mark.parametrize(
    "operation,derivative",
    [
        (fd.exp, np.exp),
        (fd.expm1, np.exp),
        (fd.log, lambda x: 1 / x),
        (fd.log1p, lambda x: 1 / (1 + x)),
        (fd.sqrt, lambda x: 1 / (2 * np.sqrt(x))),
        (fd.sin, np.cos),
        (fd.cos, lambda x: -np.sin(x)),
        (fd.negative, lambda x: -np.ones_like(x)),
    ],
)
@pytest.mark.parametrize("shape,k", [((), 0), ((), 2), ((2, 3), 3), ((0, 2), 1)])
def test_elementary(dtype, operation, derivative, shape, k):
    x = dual(
        np.linspace(0.2, 1.3, np.prod(shape, dtype=int), dtype=np.float64).reshape(shape), dtype, k
    )
    result = operation(x)
    assert result.value.dtype == result.derivatives.dtype == dtype
    np.testing.assert_array_equal(result.value, operation(x.value))
    ufunc = getattr(np, operation.__name__)
    np.testing.assert_array_equal(result.value, ufunc(x.value))
    dispatched = ufunc(x)
    np.testing.assert_array_equal(dispatched.value, result.value)
    np.testing.assert_array_equal(dispatched.derivatives, result.derivatives)
    close(result.derivatives, derivative(x.value)[..., None] * x.derivatives, dtype)
    assert isinstance(operation(dtype(0.5)), np.ndarray)
    assert operation(dtype(0.5)).dtype == dtype
    assert operation(0.5).dtype == np.float64


@pytest.mark.parametrize(
    "operation,rule",
    [
        (fd.add, lambda a, b, da, db: da + db),
        (fd.subtract, lambda a, b, da, db: da - db),
        (fd.multiply, lambda a, b, da, db: b * da + a * db),
        (fd.divide, lambda a, b, da, db: (da - a / b * db) / b),
    ],
)
@pytest.mark.parametrize(
    "shapes", [((), (2, 3)), ((3,), (2, 1)), ((2, 1, 3), (4, 1)), ((0, 1), (1, 3))]
)
@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
def test_broadcast_binary(dtype, operation, rule, shapes, active):
    a = dual(np.full(shapes[0], 0.7, dtype=np.float64), dtype)
    b = dual(np.full(shapes[1], 1.2, dtype=np.float64), dtype)
    result = operation(a if active[0] else a.value, b if active[1] else b.value)
    expected = rule(
        a.value[..., None],
        b.value[..., None],
        a.derivatives if active[0] else 0,
        b.derivatives if active[1] else 0,
    )
    close(result.derivatives, np.broadcast_to(expected, result.derivatives.shape), dtype)
    np.testing.assert_array_equal(result.value, operation(a.value, b.value))


@pytest.mark.parametrize("operation", [fd.add, fd.subtract, fd.multiply, fd.divide])
@pytest.mark.parametrize("other_dtype", [np.float32, np.float64, None])
@pytest.mark.parametrize("kind", ["scalar", "array", "dual"])
def test_binary_precision(dtype, operation, other_dtype, kind):
    x = dual([1.0, 2.0], dtype)
    other = 2.0 if other_dtype is None else other_dtype(2.0)
    if other_dtype is not None and kind == "array":
        other = np.array([2.0, 3.0], dtype=other_dtype)
    if other_dtype is not None and kind == "dual":
        other = dual([2.0, 3.0], other_dtype)
    for a, b in [(x, other), (other, x)]:
        if other_dtype is not None and other_dtype != dtype:
            with pytest.raises(ValueError, match="same dtype"):
                operation(a, b)
        else:
            out = operation(a, b)
            assert out.value.dtype == out.derivatives.dtype == dtype
    for a, b in [(x.value, 2.0), (2.0, x.value)]:
        assert operation(a, b).dtype == dtype
    assert operation(2.0, 3.0).dtype == np.float64


def test_no_implicit_conversion_in_operators_or_ufuncs():
    x = dual([1.0, 2.0], np.float32)
    for other in (np.float64(2), np.ones(2, dtype=np.float64), x.astype(np.float64)):
        for a, b in ((x, other), (other, x)):
            with pytest.raises(ValueError, match="same dtype"):
                operator.mul(a, b)
            with pytest.raises(ValueError, match="same dtype"):
                np.multiply(a, b)


@pytest.mark.parametrize("operation", [fd.matmul, fd.sum_product, fd.stack, fd.concatenate])
def test_contractions_and_collections_reject_mixed_dtypes(operation):
    a, b = np.ones((2, 2), dtype=np.float32), np.ones((2, 2), dtype=np.float64)
    for x, y in ((a, b), (fd.Dual(a, a[..., None]), fd.Dual(b, b[..., None]))):
        with pytest.raises(ValueError, match="same dtype"):
            if operation in (fd.stack, fd.concatenate):
                operation([x, y])
            else:
                operation(x, y)


@pytest.mark.parametrize("target", [np.float32, np.float64])
def test_dual_astype_preserves_both_buffers_and_directions(dtype, target):
    x = dual([1.25, -2.5], dtype)[::-1]
    converted = x.astype(np.dtype(target))
    assert converted.shape == x.shape and converted.n_directions == x.n_directions
    for original, output in ((x.value, converted.value), (x.derivatives, converted.derivatives)):
        np.testing.assert_array_equal(output, original.astype(target))
        assert output.dtype == target and not output.flags.writeable
        assert not np.shares_memory(original, output)


@pytest.mark.parametrize("value,seed", [(1e40, 1.0), (1.0, 1e40)])
def test_dual_astype_rejects_overflow_in_either_buffer(value, seed):
    x = fd.Dual(value, np.array([seed], dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        x.astype(np.float32)


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_operators_and_ufuncs(dtype, op):
    x = dual([1.0, 2.0], dtype)
    for other in (2.0, dtype(2.0), np.array([2.0, 3.0], dtype=dtype), x):
        for a, b in ((x, other), (other, x)):
            out = op(a, b)
            assert isinstance(out, fd.Dual)
            assert out.value.dtype == out.derivatives.dtype == dtype
    close((-x).derivatives, -x.derivatives, dtype)
    assert +x is x
    exponential, squared = np.exp(x), np.power(x, 2)
    assert isinstance(exponential, fd.Dual) and isinstance(squared, fd.Dual)
    np.testing.assert_array_equal(exponential.derivatives, fd.exp(x).derivatives)
    np.testing.assert_array_equal(squared.derivatives, (x**2).derivatives)


@pytest.mark.parametrize("name", ["add", "subtract", "multiply", "divide", "matmul"])
@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
def test_binary_ufunc_routes(dtype, name, active):
    a, b = dual([0.5, 0.8], dtype), dual([1.2, 1.7], dtype)
    left, right = a if active[0] else a.value, b if active[1] else b.value
    expected = getattr(fd, name)(left, right)
    result = getattr(np, name)(left, right)
    assert result.value.dtype == result.derivatives.dtype == dtype
    np.testing.assert_array_equal(result.value, expected.value)
    np.testing.assert_array_equal(result.derivatives, expected.derivatives)


@pytest.mark.parametrize("exponent", [2, 2.0, np.float32(2.0), np.float64(2.0)])
def test_power_ufunc_scalar_exponents(dtype, exponent):
    x = dual([0.5, 1.2], dtype)
    if isinstance(exponent, (np.float32, np.float64)) and type(exponent) is not dtype:
        with pytest.raises(ValueError, match="same dtype"):
            np.power(x, exponent)
        return
    result = np.power(x, exponent)
    assert isinstance(result, fd.Dual)
    expected = fd.power(x, exponent)
    assert result.value.dtype == expected.value.dtype
    assert result.derivatives.dtype == expected.derivatives.dtype
    np.testing.assert_array_equal(result.value, expected.value)
    np.testing.assert_array_equal(result.derivatives, expected.derivatives)


@pytest.mark.parametrize("p", [0, 1, 2, -2, 2.0, 1.5, np.float32(2.0), np.float64(2.0)])
def test_power(dtype, p):
    x = dual([0.5, 1.0, 2.0], dtype)
    if isinstance(p, (np.float32, np.float64)) and type(p) is not dtype:
        for base in (x, x.value):
            with pytest.raises(ValueError, match="same dtype"):
                fd.power(base, p)  # pyrefly: ignore[no-matching-overload] - wrong dtype
        with pytest.raises(ValueError, match="same dtype"):
            x**p  # pyrefly: ignore[unsupported-operation] - wrong dtype
        return
    out = fd.power(x, p)
    assert out.value.dtype == out.derivatives.dtype == dtype
    close(
        out.derivatives,
        p * x.value[..., None] ** (p - 1) * x.derivatives,
        dtype,
    )
    np.testing.assert_array_equal(out.value, fd.power(x.value, p))
    for power in (0, 1, 2):
        y = dual([0.0, -2.0], dtype)
        result = y**power
        expected = (
            np.zeros_like(y.derivatives)
            if power == 0
            else power * y.value[..., None] ** (power - 1) * y.derivatives
        )
        np.testing.assert_array_equal(result.derivatives, expected)


@pytest.mark.parametrize(
    ("precision", "base", "seed"), [(np.float32, 1e-25, 1e30), (np.float64, 1e-200, 1e300)]
)
def test_power_preserves_tangent_when_slope_underflows(precision, base, seed):
    x = precision(base)
    seeds = np.array([seed, -seed, 0], dtype=precision)
    result = fd.power(fd.Dual(x, seeds), 3)
    # Scale the seeds first so the reference never forms x**2 on its own.
    expected = 3 * (seeds.astype(np.float64) * float(x)) * float(x)
    assert result.value == 0
    np.testing.assert_allclose(result.derivatives, expected, rtol=4e-7, atol=0)


@pytest.mark.parametrize(("precision", "base"), [(np.float32, 1e-30), (np.float64, 1e-200)])
def test_power_preserves_tangent_when_slope_overflows(precision, base):
    x = precision(base)
    result = fd.power(fd.Dual(x, np.array([x, -x, 0], dtype=precision)), -1)
    np.testing.assert_allclose(
        result.derivatives, [-1 / float(x), 1 / float(x), 0], rtol=4e-7, atol=0
    )
    with pytest.raises(FloatingPointError, match="nonfinite tangent"):
        fd.power(fd.Dual(x, np.ones(1, dtype=precision)), -1)


@pytest.mark.parametrize(("precision", "bits"), [(np.float32, 24), (np.float64, 53)])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("offset", [1, 2])
def test_power_uses_original_integer_parity(precision, bits, sign, offset):
    exponent = sign * (2**bits + offset)
    base = precision(-1)
    expected_value = -1 if offset % 2 else 1
    dual_base = fd.Dual(base, np.array([1, -1], dtype=precision))
    for result in (
        fd.power(dual_base, exponent),
        dual_base**exponent,
        np.power(dual_base, exponent),
    ):
        assert isinstance(result, fd.Dual)
        assert result.value == expected_value
        assert result.value.dtype == result.derivatives.dtype == precision
        slope = precision(exponent * -expected_value)
        np.testing.assert_array_equal(result.derivatives, [slope, -slope])
    assert fd.power(base, exponent) == expected_value


def test_float32_power_tangent_without_rounding_the_exponent_difference():
    x = np.float32(1 - 2**-18)
    p = np.float32(2**24 + 2)
    assert p - np.float32(1) == np.float32(2**24)
    result = fd.power(fd.Dual(x, np.ones(1, dtype=np.float32)), p)
    # For a unit seed, x times the tangent equals p times the primal.
    np.testing.assert_allclose(x * result.derivatives, p * result.value, rtol=3e-7, atol=0)


@pytest.mark.parametrize("p", [0, 1, 2, -2, 0.5])
@pytest.mark.parametrize("k", [0, 2])
def test_scalar_power_representation(dtype, p, k):
    x = dual(0.5, dtype, k)
    result = fd.power(x, p)
    ordinary = fd.power(dtype(0.5), p)
    for value in (result.value, ordinary):
        assert isinstance(value, np.ndarray)
        assert value.shape == () and value.dtype == dtype
    assert result.derivatives.shape == (k,)
    assert not result.value.flags.writeable and not result.derivatives.flags.writeable
    close(result.derivatives, p * 0.5 ** (p - 1) * x.derivatives, dtype)
    np.testing.assert_array_equal(result.value, ordinary)


@pytest.mark.parametrize(
    "operation", [fd.add, fd.subtract, fd.multiply, fd.divide, fd.matmul, fd.sum_product]
)
def test_binary_zero_direction_count_mismatch(dtype, operation):
    empty, active = dual([0.5], dtype, 0), dual([1.0], dtype, 1)
    for left, right in ((empty, active), (active, empty)):
        with pytest.raises(ValueError, match="direction counts"):
            operation(left, right)


@pytest.mark.parametrize(
    "index",
    [
        0,
        -1,
        slice(None, None, -1),
        (Ellipsis, 1),
        (None, Ellipsis, 1, None),
        (1, 2),
        (slice(None), None),
    ],
)
def test_index_and_ownership(dtype, index):
    value = np.arange(6, dtype=dtype).reshape(2, 3)
    seeds = np.ones((2, 3, 2), dtype=dtype)
    x = fd.Dual(value, seeds)
    result = x[index]
    np.testing.assert_array_equal(result.value, value[index])
    for j in range(2):
        np.testing.assert_array_equal(result.derivatives[..., j], seeds[..., j][index])
    value[:] = -100
    seeds[:] = -100
    assert np.all(x.value >= 0)
    assert np.all(x.derivatives == 1)
    for array in (x.value, x.derivatives, result.value, result.derivatives):
        with pytest.raises(ValueError):
            array[...] = 10
    assert not hasattr(x, "__dict__")


@pytest.mark.parametrize(
    "axis,keepdims", [(None, False), (None, True), (-1, False), ((-1, 0), True), ((), False)]
)
def test_reductions(dtype, axis, keepdims):
    x = dual(np.arange(24).reshape(2, 3, 4), dtype)
    result = fd.sum(x, axis, keepdims=keepdims)
    np.testing.assert_array_equal(result.value, np.sum(x.value, axis=axis, keepdims=keepdims))
    for j in range(x.n_directions):
        close(
            result.derivatives[..., j],
            np.sum(x.derivatives[..., j], axis=axis, keepdims=keepdims),
            dtype,
        )
    assert result.value.dtype == result.derivatives.dtype == dtype
    for value in (np.empty((0,), dtype=dtype), np.array(2.0, dtype=dtype)):
        empty = fd.Dual(value, np.zeros(value.shape + (0,), dtype=dtype))
        reduced = fd.sum(empty)
        assert reduced.shape == () and reduced.derivatives.shape == (0,)
        assert reduced.value.dtype == dtype


def test_shape_operations(dtype):
    x = dual(np.arange(6).reshape(2, 3), dtype, k=0)
    for operation in (
        lambda a: fd.reshape(a, (3, -1)),
        lambda a: fd.transpose(a),
        lambda a: fd.transpose(a, (-1, 0)),
        lambda a: fd.broadcast_to(a, (4, 2, 3)),
    ):
        out = operation(x)
        np.testing.assert_array_equal(out.value, operation(x.value))
        assert out.derivatives.shape == out.shape + (0,)
    x = dual(np.arange(6).reshape(2, 3), dtype)
    for operation in (
        lambda a: fd.reshape(a, (3, -1)),
        lambda a: fd.transpose(a),
        lambda a: fd.broadcast_to(a, (4, 2, 3)),
    ):
        out = operation(x)
        for j in range(x.n_directions):
            np.testing.assert_array_equal(out.derivatives[..., j], operation(x.derivatives[..., j]))


@pytest.mark.parametrize("operation", [fd.stack, fd.concatenate])
@pytest.mark.parametrize("axis", [0, -1])
def test_collections(dtype, operation, axis):
    x = dual(np.arange(6).reshape(2, 3), dtype)
    y = dual(np.arange(6).reshape(2, 3) + 1, dtype)
    for collection in ([x, x], [x, y]):
        result = operation(collection, axis)
        assert result.value.dtype == result.derivatives.dtype == collection[-1].value.dtype
        np.testing.assert_array_equal(result.value, operation([v.value for v in collection], axis))
        for j in range(x.n_directions):
            np.testing.assert_array_equal(
                result.derivatives[..., j],
                operation([v.derivatives[..., j] for v in collection], axis),
            )
    with pytest.raises(ValueError):
        operation([])
    with pytest.raises(ValueError):
        operation([x, dual(x.value, dtype, 1)])
    with pytest.raises(ValueError, match="only arrays or only Dual"):
        operation([x, y.value])


@pytest.mark.parametrize(
    "shapes",
    [
        ((3,), (3,)),
        ((2, 3), (3,)),
        ((3,), (3, 2)),
        ((2, 3), (3, 4)),
        ((0,), (0,)),
        ((2, 0), (0,)),
        ((0,), (0, 2)),
        ((2, 0), (0, 4)),
        ((0, 3), (3, 4)),
        ((2, 3), (3, 0)),
        ((2, 1, 3, 4), (5, 4, 2)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((4, 3), (2, 3, 5)),
        ((0, 2, 3), (1, 3, 4)),
        ((2, 3, 0), (1, 0, 4)),
        ((2, 0, 3), (3, 4)),
        ((2, 3, 4), (4, 0)),
    ],
)
@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("k", [0, 1, 2])
def test_matmul(dtype, shapes, active, k):
    a = dual(np.arange(np.prod(shapes[0])).reshape(shapes[0]), dtype, k)
    b = dual(np.arange(np.prod(shapes[1])).reshape(shapes[1]), dtype, k)
    left, right = a if active[0] else a.value, b if active[1] else b.value
    result = fd.matmul(left, right)
    assert isinstance(result, fd.Dual)
    np.testing.assert_array_equal(result.value, a.value @ b.value)
    product = left @ right
    assert isinstance(product, fd.Dual)
    np.testing.assert_array_equal(product.derivatives, result.derivatives)
    assert result.derivatives.shape == result.shape + (k,)
    for j in range(k):
        expected = (a.derivatives[..., j] @ b.value if active[0] else 0) + (
            a.value @ b.derivatives[..., j] if active[1] else 0
        )
        close(result.derivatives[..., j], expected, dtype)


@pytest.mark.parametrize("operation", [fd.add, fd.subtract, fd.multiply, fd.divide])
@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("k", [0, 1, 5])
def test_binary_strides_and_ownership(dtype, operation, active, k):
    a = dual(np.full((2, 1, 6), 0.7, dtype=np.float64), dtype, k)[:, :, ::-2]
    b = fd.transpose(dual(np.full((3, 4), 1.2, dtype=np.float64), dtype, k))
    snapshots = [buffer.copy() for x in (a, b) for buffer in (x.value, x.derivatives)]
    left, right = a if active[0] else a.value, b if active[1] else b.value
    result = operation(left, right)
    assert result.value.dtype == result.derivatives.dtype == dtype
    for j in range(k):
        av, bv = a.value, b.value
        da = a.derivatives[..., j] if active[0] else 0
        db = b.derivatives[..., j] if active[1] else 0
        if operation is fd.add:
            expected = da + db
        elif operation is fd.subtract:
            expected = da - db
        elif operation is fd.multiply:
            expected = bv * da + av * db
        else:
            expected = (da - av / bv * db) / bv
        close(result.derivatives[..., j], np.broadcast_to(expected, result.shape), dtype)
    buffers = [buffer for x in (a, b) for buffer in (x.value, x.derivatives)]
    for buffer, snapshot in zip(buffers, snapshots, strict=True):
        np.testing.assert_array_equal(buffer, snapshot)
        for output in (result.value, result.derivatives):
            assert not output.flags.writeable
            if operation not in (fd.add, fd.subtract) or active == (True, True):
                assert not np.shares_memory(output, buffer)


@pytest.mark.parametrize(
    "shapes",
    [
        ((7,), (7,)),
        ((3, 7), (7,)),
        ((7,), (7, 4)),
        ((3, 7), (7, 4)),
        ((2, 1, 3, 7), (4, 7, 5)),
        ((7,), (2, 7, 4)),
        ((2, 3, 7), (7,)),
    ],
)
@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
def test_matmul_strides_and_differences(dtype, shapes, active):
    rng = np.random.default_rng(582)
    operands = []
    for shape in shapes:
        value = rng.normal(size=shape).astype(dtype)
        tangent = rng.normal(size=shape + (5,)).astype(dtype)
        operands.append(fd.Dual(value, tangent)[::-1])
    a, b = operands
    left, right = a if active[0] else a.value, b if active[1] else b.value
    result = fd.matmul(left, right)
    assert isinstance(result, fd.Dual)
    assert result.value.dtype == result.derivatives.dtype == dtype
    av, bv = a.value, b.value
    da, db = a.derivatives, b.derivatives
    for j in range(5):
        expected = (da[..., j] @ bv if active[0] else 0) + (av @ db[..., j] if active[1] else 0)
        close(result.derivatives[..., j], expected, dtype)
        step = 0.01 if dtype == np.float32 else 1e-4
        dl, dr = da[..., j] if active[0] else 0, db[..., j] if active[1] else 0
        finite = ((av + step * dl) @ (bv + step * dr) - (av - step * dl) @ (bv - step * dr)) / (
            2 * step
        )
        np.testing.assert_allclose(result.derivatives[..., j], finite, rtol=3e-4, atol=3e-4)
    for operand, value, tangent in ((a, av, da), (b, bv, db)):
        np.testing.assert_array_equal(operand.value, value)
        np.testing.assert_array_equal(operand.derivatives, tangent)
        assert not np.shares_memory(result.derivatives, operand.derivatives)
    assert not result.value.flags.writeable and not result.derivatives.flags.writeable


@pytest.mark.parametrize("operation", [fd.add, fd.subtract, fd.multiply, fd.divide, fd.matmul])
@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
def test_binary_finite_errors_and_policy(dtype, operation, active):
    large = np.finfo(dtype).max
    a = fd.Dual(np.array([2.0], dtype=dtype), np.array([[large]], dtype=dtype))
    b_value = -0.25 if operation is fd.subtract else 0.25 if operation is fd.divide else 2.0
    b = fd.Dual(np.array([b_value], dtype=dtype), np.array([[-large]], dtype=dtype))
    # These rules overflow a tangent whenever the relevant contribution is present.
    if operation is fd.add:
        b = fd.Dual(b.value, -b.derivatives)
    if operation in (fd.add, fd.subtract) and active != (True, True):
        return
    with np.errstate(all="raise"):
        policy = np.geterr()
        with pytest.raises(FloatingPointError):
            operation(a if active[0] else a.value, b if active[1] else b.value)
        assert np.geterr() == policy
    # Ordinary inputs are validated each time, including an empty direction block.
    constant = np.array([1.0], dtype=dtype)
    readonly = constant.view()
    readonly.flags.writeable = False
    empty = dual([1.0], dtype, 0)
    operation(empty, readonly)
    constant[0] = np.nan
    with pytest.raises(ValueError):
        operation(empty, readonly)


def model(x):
    return fd.stack([fd.sum(fd.sin(x * x)), fd.sum(fd.log1p(x) / (2.0 + x))])


def test_composition_and_finite_differences(dtype):
    x = np.array([0.2, 0.5, 1.2], dtype=dtype)
    expected = np.stack(
        [2 * x * np.cos(x * x), 1 / ((1 + x) * (2 + x)) - np.log1p(x) / (2 + x) ** 2]
    )
    value, jac = fd.jacobian(model, x)
    close(jac, expected, dtype)
    np.testing.assert_array_equal(value, model(x))
    for block_size in (1, 2, 10):
        vb, jb = fd.jacobian(model, x, block_size=block_size)
        np.testing.assert_array_equal(vb, value)
        np.testing.assert_array_equal(jb, jac)
    directions = np.array([[1.0, 2.0], [-0.3, 0.7], [0.2, 0.5]], dtype=dtype)
    callback = fd.with_directional_derivatives(model)
    for d in (directions, directions[:, :1], np.empty((3, 0), dtype=dtype)):
        _, product = callback(x, d)
        close(product, jac @ d, dtype)
        assert product.dtype == dtype
    # SciPy perturbs and evaluates the ordinary floating-point model, not the dual path.
    tolerance = 2e-5 if dtype == np.float32 else 1e-10
    reference = finite_jacobian(
        lambda points: np.apply_along_axis(model, 0, points),
        x,
        tolerances={"rtol": tolerance, "atol": tolerance},
    )
    assert np.all(reference.success), reference
    np.testing.assert_allclose(jac, reference.df, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("block_size", [None, 1])
def test_study_jacobian_selects_and_couples_model_inputs(dtype, block_size):
    def model(*, albedo, temperature, pressure):
        return fd.stack(
            [
                albedo * temperature + pressure,
                temperature**2 + pressure * albedo,
                fd.constant(pressure**2, like=albedo),
            ]
        )

    pressure_ref = 5.0
    value, jac = fd.jacobian(
        lambda p: model(albedo=p[0], temperature=p[1], pressure=pressure_ref)[:2],
        np.array([2.0, 3.0], dtype=dtype),
        block_size=block_size,
    )
    np.testing.assert_array_equal(value, [11.0, 19.0])
    np.testing.assert_array_equal(jac, [[3.0, 2.0], [5.0, 6.0]])
    assert value.dtype == jac.dtype == dtype

    total, coupled = fd.jacobian(
        lambda p: fd.sum(model(albedo=p[0], temperature=2 * p[0] + p[1], pressure=pressure_ref)),
        np.array([2.0, -1.0], dtype=dtype),
        block_size=block_size,
    )
    assert total.shape == () and total == 55.0
    np.testing.assert_array_equal(coupled, [24.0, 8.0])
    assert total.dtype == coupled.dtype == dtype


def test_scalar_derivative_propagates_one_parameter_through_several_inputs(dtype):
    c = np.array([2.0, 3.0], dtype=dtype)
    d = np.array([4.0, 5.0], dtype=dtype)

    def model(t):
        assert t.shape == () and t.n_directions == 1
        assert t.value.dtype == dtype
        return (c + t) * (d - 2 * t)

    value, slope = fd.derivative(model, dtype(0.0))
    np.testing.assert_array_equal(value, [8.0, 15.0])
    np.testing.assert_array_equal(slope, [0.0, -1.0])
    for result in (value, slope):
        assert result.dtype == dtype
        assert result.flags.writeable and result.flags.owndata and result.flags.c_contiguous


def test_scalar_derivative_conversion_and_errors():
    v, d = fd.derivative(lambda t: t * t, 3.0)
    assert v.shape == d.shape == () and v.dtype == d.dtype == np.float64
    assert (v, d) == (9.0, 6.0)
    v, d = fd.derivative(lambda t: t.astype(np.float64) * 2, np.float32(3))
    assert v.dtype == d.dtype == np.float64 and (v, d) == (6.0, 2.0)
    v, d = fd.derivative(lambda t: fd.constant(4.0, like=t), 0)
    assert (v, d) == (4.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        fd.derivative(lambda t: t, float("inf"))
    with pytest.raises(ValueError, match="count"):
        fd.derivative(lambda t: fd.Dual(0.0, np.zeros(2, dtype=np.float64)), 0.0)


def test_directional_derivative_adapter(dtype):
    callback = fd.with_directional_derivatives(lambda x: x * x)
    state = np.array([2.0, 3.0], dtype=dtype)
    seeds = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    dual = fd.Dual(value=state, derivatives=seeds)
    np.testing.assert_array_equal(dual.derivatives, seeds)
    assert not hasattr(dual, "tangent")
    assert not hasattr(fd, "tangent_callback")
    value, products = callback(state, seeds)
    np.testing.assert_array_equal(value, [4.0, 9.0])
    np.testing.assert_array_equal(products, [[4.0, 8.0], [18.0, 24.0]])
    assert value.dtype == products.dtype == dtype
    assert not value.flags.writeable and not products.flags.writeable
    with pytest.raises(ValueError, match="seed block"):
        callback(state, seeds[:, 0])
    identity = fd.with_directional_derivatives(lambda x: x)
    value, products = identity(state, seeds)
    state[0] = np.nan
    seeds[0, 0] = np.inf
    assert value[0] == 2.0 and products[0, 0] == 1.0
    with pytest.raises(ValueError, match="finite"):
        identity(state, seeds)


def test_blocked_dual_model_can_retain_immutable_snapshots(dtype):
    received = []

    def model(x):
        received.append(x)
        return x

    state = np.array([2.0, 3.0], dtype=dtype)
    value, jac = fd.jacobian(model, state, block_size=1)
    state[:] = value[:] = -1.0
    jac[:] = -1.0
    assert len(received) == 2
    for index, block in enumerate(received):
        np.testing.assert_array_equal(block.value, [2.0, 3.0])
        np.testing.assert_array_equal(
            block.derivatives, np.eye(2, dtype=np.float64)[:, index : index + 1]
        )
        assert not block.value.flags.writeable and not block.derivatives.flags.writeable


def test_evaluation_dtype_ownership_and_empty(dtype):
    x = np.array([0.2, 0.5], dtype=dtype)

    value, jac = fd.jacobian(lambda a: a.astype(np.float64) * 2.0, x, block_size=1)
    assert value.dtype == jac.dtype == np.float64
    for result in (value, jac):
        assert result.flags.writeable and result.flags.owndata and result.flags.c_contiguous
        assert not np.shares_memory(result, x)
    v, j = fd.jacobian(lambda a: fd.constant(3.0, like=a), np.empty(0, dtype=dtype))
    assert v.shape == () and j.shape == (0,)
    assert v.dtype == j.dtype == dtype
    v, j = fd.jacobian(lambda a: a[:0], x, block_size=1)
    assert v.shape == (0,) and j.shape == (0, 2)
    for k in (0, 1, 3):
        identity = fd.with_directional_derivatives(lambda a: a)
        v, j = identity(np.empty(0, dtype=dtype), np.empty((0, k), dtype=dtype))
        assert v.shape == (0,) and j.shape == (0, k)
    with pytest.raises(ValueError, match="count"):
        fd.with_directional_derivatives(lambda a: dual([1, 2], dtype, 2))(x, x[:, None])
    with pytest.raises(ValueError, match="count"):
        fd.jacobian(lambda a: dual([1, 2], dtype, 2), x, block_size=1)


@pytest.mark.parametrize(
    "operation",
    [
        bool,
        int,
        float,
        np.asarray,
        np.array,
        abs,
        hash,
        lambda x: x == x,
        lambda x: x != x,
        lambda x: x < x,
        lambda x: x <= x,
        lambda x: x > x,
        lambda x: x >= x,
        np.sum,
        np.abs,
        np.maximum,
        lambda x: np.exp(x, out=np.empty(2, dtype=np.float64)),
        lambda x: np.exp(x, where=True),
        lambda x: np.exp(x, dtype=np.float64),
        lambda x: np.add.reduce(x),
        lambda x: np.power(x, x),
        lambda x: x + object(),
    ],
)
def test_no_silent_derivative_loss(dtype, operation):
    with pytest.raises(TypeError):
        operation(dual([1.0, 2.0], dtype))


@pytest.mark.parametrize(
    "operation",
    [
        lambda x: fd.log(x - 2),
        lambda x: fd.log1p(x - 3),
        lambda x: fd.sqrt(x - 1),
        lambda x: x / 0,
        lambda x: (x - 1) ** -1,
        lambda x: (x - 2) ** 0.5,
        lambda x: fd.transpose(x, (0, 0)),
        lambda x: fd.transpose(x, ()),
        lambda x: fd.sum(x, (0, -1)),
        lambda x: fd.sum(x, 1),
        lambda x: x[0, 0],
        lambda x: x[Ellipsis, Ellipsis],
        lambda x: fd.matmul(x, 1.0),
        lambda x: x + fd.Dual(np.array([1.0], dtype=np.float64), np.ones((1, 1), dtype=np.float64)),
    ],
)
def test_invalid_domains_shapes_counts(dtype, operation):
    with pytest.raises(ValueError):
        operation(dual([1.0], dtype))


def test_invalid_representations(dtype):
    x = dual([1.0], dtype)
    for index in (True, (False,)):
        with pytest.raises(TypeError):
            x[index]
    for wrong in (np.float16, np.int64, complex, object):
        with pytest.raises(ValueError):
            fd.Dual(np.ones(1, dtype=wrong), np.ones((1, 2), dtype=dtype))
        with pytest.raises(ValueError):
            fd.exp(np.ones(1, dtype=wrong))
    other_dtype = np.float64 if dtype == np.float32 else np.float32
    with pytest.raises(ValueError):
        fd.Dual(np.ones(1, dtype=other_dtype), np.ones((1, 2), dtype=dtype))
    with pytest.raises(ValueError):
        fd.constant(other_dtype(1.0), like=x)  # pyrefly: ignore[bad-argument-type] - wrong dtype
    for tangent in (
        np.ones((2, 2), dtype=dtype),
        np.array(1.0, dtype=dtype),
        np.array([[np.nan]], dtype=dtype),
        np.ones((1, 2), dtype=np.float16),
    ):
        with pytest.raises(ValueError):
            fd.Dual(np.ones(1, dtype=dtype), tangent)  # pyrefly: ignore[bad-specialization] - invalid tangent dtype
    with pytest.raises(ValueError):
        fd.with_directional_derivatives(lambda a: a)(
            x.value,
            np.ones((1, 1), dtype=other_dtype),  # pyrefly: ignore[bad-argument-type] - mismatched dtype
        )


def test_finite_policy_and_local_errstate(dtype):
    x = dual([1.0], dtype)
    before = np.geterr()
    with np.errstate(all="raise"):
        policy = np.geterr()
        with pytest.raises(FloatingPointError):
            fd.exp(x * 1000.0)
        with pytest.raises(FloatingPointError):
            fd.exp(dtype(1000.0))
        with pytest.raises(FloatingPointError):
            fd.multiply(dual([np.finfo(dtype).max], dtype), 2.0)
        assert np.all(fd.exp(-x * 10000.0).value == 0)
        assert np.geterr() == policy
    assert np.geterr() == before
    for value in (np.inf, np.nan):
        with pytest.raises(ValueError):
            fd.exp(value)
    with pytest.raises(ValueError):
        x * 10**1000
    if dtype == np.float32:
        with pytest.raises(ValueError):
            x * 1e100
    assert fd.sqrt(dtype(0.0)).shape == ()
    assert fd.sqrt(dtype(0.0)) == 0
    # expm1's derivative factor must remain nonzero even if its primal rounds to -1.
    tiny = fd.expm1(dual([-30.0], dtype))
    assert np.all(tiny.derivatives > 0)


@pytest.mark.parametrize("change", ["dtype", "shape", "value"])
def test_jacobian_rejects_inconsistent_blocks(dtype, change):
    x = np.array([1.0, 2.0], dtype=dtype)

    def inconsistent(a):
        if a.derivatives[0, 0]:
            return a
        if change == "dtype":
            other = np.float64 if dtype == np.float32 else np.float32
            return fd.Dual(a.value.astype(other), a.derivatives.astype(other))
        if change == "shape":
            return a[0]
        return a + 1

    with pytest.raises(ValueError, match="changed"):
        fd.jacobian(inconsistent, x, block_size=1)


@pytest.mark.parametrize("block_size", [0, -1, True, 1.5])
def test_jacobian_rejects_invalid_block_sizes(block_size):
    with pytest.raises(ValueError, match="block_size"):
        fd.jacobian(lambda a: a, np.ones(2, dtype=np.float64), block_size=block_size)


def test_jacobian_rejects_invalid_parameter_vectors():
    with pytest.raises(ValueError, match="vector"):
        fd.jacobian(lambda a: a, np.ones((2, 1), dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        fd.jacobian(lambda a: a, np.array([np.inf], dtype=np.float64))
    with pytest.raises(ValueError, match="dtype"):
        fd.jacobian(lambda a: a, np.ones(2, dtype=np.int32))  # pyrefly: ignore[bad-specialization] - invalid dtype


def test_concurrent_independent_calls(dtype):
    states = [np.array([0.2, 0.5, 1.2], dtype=dtype) + i / 100 for i in range(8)]
    expected = [fd.jacobian(model, x, block_size=1) for x in states]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda x: fd.jacobian(model, x, block_size=1), states))
    for observed, reference in zip(results, expected, strict=True):
        for a, b in zip(observed, reference, strict=True):
            np.testing.assert_array_equal(a, b)


def test_small_log_and_nonfinite_tangent(dtype):
    value = np.array([np.finfo(dtype).tiny / 16], dtype=dtype)
    x = fd.Dual(value, value[:, None])
    np.testing.assert_array_equal(fd.log(x).derivatives, [[1.0]])
    # Finite primal output can still have an overflowing tangent.
    x = fd.Dual(dtype(1.0), np.array([np.finfo(dtype).max], dtype=dtype))
    with pytest.raises(FloatingPointError):
        fd.exp(x)
    with pytest.raises(FloatingPointError):
        fd.sum(fd.Dual(np.full(2, np.finfo(dtype).max, dtype=dtype), np.zeros((2, 0), dtype=dtype)))


def test_unsupported_protocol_controls(dtype):
    x = dual([1.0], dtype)
    for ufunc, inputs in (
        (np.exp, (object(),)),
        (np.exp, (x, x)),
        (np.add, (x, object())),
        (np.add, (object(), x)),
        (np.add, (x,)),
        (np.add, ()),
        (np.add, (x, x, x)),
        (np.absolute, (x,)),
        (np.maximum, (x, x)),
        (np.power, (object(), 2)),
        (np.power, (x, object())),
        (np.power, (x, x)),
        (np.power, (x, np.array(2.0, dtype=dtype))),
    ):
        assert x.__array_ufunc__(ufunc, "__call__", *inputs) is NotImplemented
    with pytest.raises(ValueError):
        fd.power(x, np.inf)
    with pytest.raises(ValueError):
        fd.power(x, 10**1000)


def test_static_rejection_contracts(tmp_path):
    # Run unsuppressed negative fixtures separately from the project's positive gate.
    lines = [
        "import numpy as np",
        "from orsia_foundations import forwarddiff as fd",
        "x = np.ones(2, dtype=np.float32)",
        "fd.Dual(np.ones(2, dtype=np.float16), np.ones((2, 1), dtype=np.float16))",
        "fd.exp(np.ones(2, dtype=np.int64))",
        "fd.exprel(np.ones(2, dtype=np.int64))",
        "fd.sinc(np.ones(2, dtype=np.complex128))",
        "fd.sum_product(x, np.ones(2, dtype=np.int64))",
        "fd.multiply(fd.Dual(x, x[:, None]), np.ones(2, dtype=np.float64))",
        "fd.Dual(x, x[:, None]) * fd.Dual(x.astype(np.float64), x[:, None].astype(np.float64))",
        "fd.Dual(x, x[:, None]).astype(np.float16)",
        "fd.multiply(x, np.ones(2, dtype=np.complex128))",
        "fd.with_directional_derivatives(lambda a: a.value)",
        "fd.jacobian(lambda p: p.value, x)",
        "fd.jacobian(lambda p, seeds: p, x)",
        "fd.derivative(lambda a: a, x)",
        "fd.power(fd.Dual(x, x[:, None]), fd.Dual(x, x[:, None]))",
        "fd.affine_exp_product(x, (x,), (1.0,), (np.ones(2, dtype=np.int64),))",
        "fd.weighted_scaled_exp_product(x, x, x, np.ones(2, dtype=np.float16))",
        "fd.Dual([1.0, 2.0], x[:, None])",
        "fd.Dual(object(), x[:, None])",
        "fd.stack([1.0, 2.0])",
        "fd.stack([x, fd.Dual(x, x[:, None])])",
        "fd.concatenate([fd.Dual(x, x[:, None]), x])",
        "fd.Dual(x, x[:, None])[[0]]",
        "fd.Dual(x, x[:, None])[x]",
        "fd.power(fd.Dual(x, x[:, None]), x)",
    ]
    fixture = tmp_path / "invalid_forwarddiff.py"
    fixture.write_text("\n".join(lines) + "\n")
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("pyrefly")),
            "check",
            "--threads",
            "1",
            "--config",
            str(root / "pyproject.toml"),
            "--output-format",
            "min-text",
            str(fixture),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    for number in range(4, len(lines) + 1):
        assert f"invalid_forwarddiff.py:{number}:" in output, output
    assert "import-error" not in output, output


@pytest.mark.parametrize("k", [0, 1, 4, 32])
def test_unchanged_tangent_sharing_and_constant_snapshot(dtype, k):
    x = dual([0.5, 1.5, 2.5], dtype, k)
    original = x.derivatives.copy()
    for result in (x + 2, 2 + x, x - 2, x**1, x + np.ones((2, 1), dtype=dtype)):
        np.testing.assert_array_equal(
            result.derivatives, np.broadcast_to(original, result.derivatives.shape)
        )
        if k:
            assert np.shares_memory(result.derivatives, x.derivatives)
        with pytest.raises(ValueError):
            result.derivatives[...] = 0
        with pytest.raises(ValueError):
            result.derivatives.flags.writeable = True
        # Later arithmetic must allocate scratch without touching the shared input.
        close(
            (result * result).derivatives, 2 * result.value[..., None] * result.derivatives, dtype
        )
        np.testing.assert_array_equal(x.derivatives, original)
    values = np.arange(6, dtype=dtype).reshape(2, 3)[:, ::-1]
    snapshot = values.copy()
    constant = fd.constant(values, like=x)
    values[:] = -100
    np.testing.assert_array_equal(constant.value, snapshot)
    np.testing.assert_array_equal(constant.derivatives, np.zeros((2, 3, k), dtype=dtype))
    assert values.flags.writeable
    for buffer in (constant.value, constant.derivatives):
        assert not buffer.flags.writeable


@pytest.mark.parametrize("k", [0, 1, 4, 32])
def test_vector_layout_through_shapes_and_matmul(dtype, k):
    # Elementwise output supplies the internal spectral layout to every consumer.
    x = fd.Dual(dtype(1.3), np.linspace(0.1, 0.7, k, dtype=dtype)) * np.linspace(
        0.3, 0.8, 12, dtype=dtype
    )
    matrix = fd.reshape(x, (3, 4))
    transposed = fd.transpose(matrix)
    tensor = fd.broadcast_to(matrix, (2, 3, 4))
    operations = (
        (x, lambda a: fd.matmul(a, np.ones((12, 5), dtype=dtype))),
        (x, lambda a: fd.matmul(np.ones((5, 12), dtype=dtype), a)),
        (matrix, lambda a: fd.matmul(a, np.ones((4, 5), dtype=dtype))),
        (matrix, lambda a: fd.matmul(np.ones((5, 3), dtype=dtype), a)),
        (transposed, lambda a: fd.matmul(a, np.ones((3, 5), dtype=dtype))),
        (tensor, lambda a: fd.sum(a, (0, 2))),
        (tensor, lambda a: fd.reshape(a, (6, 4))),
        (tensor, lambda a: fd.concatenate([a, a], axis=1)),
        (tensor, lambda a: fd.stack([a, a], axis=2)),
    )
    for operand, operation in operations:
        result = operation(operand)
        close(result.value, operation(operand.value), dtype)
        for j in range(k):
            close(result.derivatives[..., j], operation(operand.derivatives[..., j]), dtype)
        assert not result.value.flags.writeable and not result.derivatives.flags.writeable
    # Named, operator and NumPy negation use the same finite-preserving rule.
    for result in (fd.negative(x), -x, np.negative(x)):
        assert isinstance(result, fd.Dual)
        np.testing.assert_array_equal(result.value, -x.value)
        np.testing.assert_array_equal(result.derivatives, -x.derivatives)


def test_finite_invariants_after_fast_paths(dtype):
    large = np.finfo(dtype).max
    x = fd.Dual(dtype(large), np.array([large], dtype=dtype))
    with np.errstate(all="raise"):
        for operation in (lambda: x + large, lambda: x - -large):
            with pytest.raises(FloatingPointError, match="value"):
                operation()
        with pytest.raises(FloatingPointError, match="tangent"):
            fd.sum(fd.broadcast_to(fd.Dual(dtype(0), np.array([large], dtype=dtype)), (2,)))
        np.testing.assert_array_equal((dtype(0) - x).derivatives, [-large])
    for operation in (
        lambda a: fd.reshape(a, (1, 1)),
        fd.transpose,
        lambda a: fd.broadcast_to(a, (2, 1)),
        lambda a: fd.stack([a, a]),
        lambda a: fd.concatenate([a, a]),
        lambda a: fd.constant(a, like=x),
        fd.negative,
    ):
        for invalid in (
            np.array([np.nan], dtype=dtype),
            np.ones(1, dtype=np.dtype(dtype).newbyteorder()),
        ):
            with pytest.raises(ValueError):
                operation(invalid)


@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("axis,keepdims", [(None, False), ((0, -1), True), (-2, False), ((), True)])
@pytest.mark.parametrize("k", [0, 1, 4])
def test_sum_product_broadcast_strides(dtype, active, axis, keepdims, k):
    rng = np.random.default_rng(512)
    a = fd.Dual(
        rng.normal(size=(2, 1, 4)).astype(dtype),
        rng.normal(size=(2, 1, 4, k)).astype(dtype),
    )[:, :, ::-1]
    b = fd.Dual(rng.normal(size=(3, 4)).astype(dtype), rng.normal(size=(3, 4, k)).astype(dtype))[
        :, ::-1
    ]
    left, right = a if active[0] else a.value, b if active[1] else b.value
    result = fd.sum_product(left, right, axis=axis, keepdims=keepdims)
    reference = fd.sum(fd.multiply(left, right), axis=axis, keepdims=keepdims)
    if not any(active):
        assert isinstance(result, np.ndarray) and isinstance(reference, np.ndarray)
        close(result, reference, dtype)
        assert result.dtype == dtype
        return
    assert isinstance(result, fd.Dual) and isinstance(reference, fd.Dual)
    close(result.value, reference.value, dtype)
    close(result.derivatives, reference.derivatives, dtype)
    assert result.value.dtype == result.derivatives.dtype == dtype
    assert result.shape == reference.shape
    for operand in (a, b):
        for output in (result.value, result.derivatives):
            assert not output.flags.writeable
            assert not np.shares_memory(output, operand.value)
            assert not np.shares_memory(output, operand.derivatives)
    av, bv = a.value, b.value
    for j in range(k):
        da = a.derivatives[..., j] if active[0] else 0
        db = b.derivatives[..., j] if active[1] else 0
        step = 0.01 if dtype == np.float32 else 1e-4
        finite = (
            np.sum((av + step * da) * (bv + step * db), axis=axis, keepdims=keepdims)
            - np.sum((av - step * da) * (bv - step * db), axis=axis, keepdims=keepdims)
        ) / (2 * step)
        np.testing.assert_allclose(result.derivatives[..., j], finite, rtol=3e-4, atol=3e-4)


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3)])
@pytest.mark.parametrize("axis", [None, ()])
@pytest.mark.parametrize("k", [0, 2])
def test_sum_product_scalar_empty(dtype, shape, axis, k):
    a = dual(np.ones(shape, dtype=np.float64), dtype, k)
    result = fd.sum_product(a, 2.0, axis=axis, keepdims=True)
    reference = fd.sum(a * 2, axis=axis, keepdims=True)
    np.testing.assert_array_equal(result.value, reference.value)
    np.testing.assert_array_equal(result.derivatives, reference.derivatives)
    assert result.value.dtype == result.derivatives.dtype == dtype
    assert fd.sum_product(2.0, 3.0).dtype == np.float64


@pytest.mark.parametrize("axis", [2, -3, (0, -2)])
def test_sum_product_invalid_axes(dtype, axis):
    with pytest.raises(ValueError):
        fd.sum_product(dual(np.ones((2, 3), dtype=np.float64), dtype), 2.0, axis=axis)


def test_contraction_errors(dtype):
    x = dual(np.ones((2, 3), dtype=np.float64), dtype)
    for operation in (fd.sum_product, fd.matmul):
        with pytest.raises(ValueError):
            operation(x, np.ones((4, 5), dtype=dtype))
        with pytest.raises(ValueError, match="counts"):
            operation(x, dual(np.ones((3, 2), dtype=np.float64), dtype, 2))
        with pytest.raises(ValueError, match="finite"):
            operation(x, np.full((3,), np.nan, dtype=dtype))
    high_rank = dual(np.ones((1,) * 32, dtype=np.float64), dtype)
    assert fd.sum_product(high_rank, 2.0).value == 2.0
    with pytest.raises(ValueError, match="32"):
        fd.sum_product(np.ones((1,) * 33, dtype=dtype), 1.0)
    large = np.finfo(dtype).max
    with np.errstate(all="raise"):
        policy = np.geterr()
        with pytest.raises(FloatingPointError, match="value"):
            fd.sum_product(np.full(2, large, dtype=dtype), 2.0)
        with pytest.raises(FloatingPointError, match="tangent"):
            fd.sum_product(fd.Dual(dtype(1), np.array([large], dtype=dtype)), 2.0)
        assert np.geterr() == policy


def decimal_exprel(x):
    # High precision avoids the cancellation that the production rule must handle.
    with localcontext() as context:
        context.prec = 110
        value = Decimal(float(x))
        if not value:
            return 1.0, 0.5
        exponential = value.exp()
        return float((exponential - 1) / value), float(
            ((value - 1) * exponential + 1) / (value * value)
        )


def test_exprel_stable_derivative(dtype):
    boundary = dtype(0.125)
    values = np.array(
        [
            -100,
            -2,
            -1,
            -boundary,
            -1e-3,
            -1e-8,
            -1e-30,
            0,
            1e-30,
            1e-8,
            1e-3,
            boundary,
            np.nextafter(boundary, dtype(1)),
            0.5,
            1,
            2,
            10,
        ],
        dtype=dtype,
    )
    x = fd.Dual(values, np.ones(values.shape + (1,), dtype=dtype))
    result = fd.exprel(x)
    reference = np.array([decimal_exprel(v) for v in values], dtype=np.float64)
    np.testing.assert_allclose(
        result.value, reference[:, 0], rtol=2e-6 if dtype == np.float32 else 2e-15
    )
    np.testing.assert_allclose(
        result.derivatives[:, 0], reference[:, 1], rtol=3e-6 if dtype == np.float32 else 2e-14
    )
    assert result.value.dtype == result.derivatives.dtype == dtype
    np.testing.assert_array_equal(result.value, fd.exprel(values))


def test_sinc_stable_derivative(dtype):
    boundary = dtype(0.125)
    values = np.array(
        [
            -10.5,
            -2,
            -1,
            -boundary,
            -1e-3,
            -1e-8,
            -1e-30,
            0,
            1e-30,
            1e-8,
            1e-3,
            boundary,
            np.nextafter(boundary, dtype(1)),
            0.5,
            1,
            2,
            10.5,
        ],
        dtype=dtype,
    )
    x = fd.Dual(values, np.ones(values.shape + (1,), dtype=dtype))
    result = fd.sinc(x)
    # Spherical Bessel j1 supplies an independent derivative reference in binary64.
    reference = (
        -np.pi
        * np.sign(values)
        * np.asarray(
            special.spherical_jn(1, np.pi * np.abs(values.astype(np.float64))), dtype=np.float64
        )
    )
    near = np.abs(values) <= 2
    np.testing.assert_allclose(
        result.derivatives[near, 0],
        reference[near],
        rtol=3e-6 if dtype == np.float32 else 2e-14,
        atol=0,
    )
    # Multiplication by pi rounds the phase in input precision away from zero.
    np.testing.assert_allclose(
        result.derivatives[~near, 0],
        reference[~near],
        rtol=3e-6 if dtype == np.float32 else 2e-14,
        atol=2 * np.finfo(dtype).eps,
    )
    assert result.value.dtype == result.derivatives.dtype == dtype
    np.testing.assert_array_equal(result.value, np.sinc(values))
    np.testing.assert_array_equal(result.value, fd.sinc(values))


@pytest.mark.parametrize("operation,at_zero", [(fd.exprel, 0.5), (fd.sinc, 0.0)])
@pytest.mark.parametrize("shape,k", [((), 0), ((), 3), ((2, 3), 2), ((0, 2), 1)])
def test_smooth_limits_representation(dtype, operation, at_zero, shape, k):
    x = dual(np.zeros(shape, dtype=np.float64), dtype, k)
    result = operation(x)
    np.testing.assert_array_equal(result.value, np.ones(shape, dtype=dtype))
    np.testing.assert_array_equal(result.derivatives, at_zero * x.derivatives)
    assert result.derivatives.shape == shape + (k,)
    assert result.value.dtype == result.derivatives.dtype == dtype
    assert operation(dtype(0)).dtype == dtype
    assert operation(0).dtype == np.float64
    assert not result.value.flags.writeable and not result.derivatives.flags.writeable
    with np.errstate(all="raise"):
        policy = np.geterr()
        operation(x)
        with pytest.raises(ValueError):
            operation(np.array([np.nan], dtype=dtype))
        assert np.geterr() == policy


def test_special_finite_support(dtype):
    large = np.finfo(dtype).max
    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError):
            fd.exprel(dtype(1000))
        with pytest.raises(FloatingPointError, match="tangent"):
            fd.exprel(fd.Dual(dtype(2), np.array([large], dtype=dtype)))
        with pytest.raises(FloatingPointError, match="tangent"):
            fd.sinc(fd.Dual(dtype(0.5), np.array([large], dtype=dtype)))
    # Negative large inputs avoid x*x overflow in the derivative.
    value = dtype(-1e15 if dtype == np.float32 else -1e150)
    result = fd.exprel(fd.Dual(value, np.ones(1, dtype=dtype)))
    np.testing.assert_allclose(
        result.derivatives, [1 / float(value) ** 2], rtol=3e-6 if dtype == np.float32 else 2e-14
    )


def contraction_model(x):
    samples = fd.reshape(x, (2, 1, 2))
    weights = np.array([[[0.5], [0.3]]], dtype=x.value.dtype if isinstance(x, fd.Dual) else x.dtype)
    projected = fd.matmul(fd.sinc(samples), weights)
    return fd.sum_product(fd.exprel(projected), projected, axis=(1, 2))


def test_new_primitive_composition(dtype):
    x = np.array([0, 0.2, -0.3, 0.4], dtype=dtype)
    value, jac = fd.jacobian(contraction_model, x)
    blocked_value, blocked_jac = fd.jacobian(contraction_model, x, block_size=1)
    np.testing.assert_array_equal(value, blocked_value)
    close(jac, blocked_jac, dtype)
    direction = np.array([0.3, -0.2, 0.7, 0.1], dtype=dtype)
    _, directions = fd.with_directional_derivatives(contraction_model)(x, direction[:, None])
    tangent = directions[..., 0]
    close(tangent, jac @ direction, dtype)
    # Each output is differentiated along the same line x + step * direction.
    evaluate = np.vectorize(
        lambda step, output: contraction_model(x + dtype(step) * direction)[output],
        otypes=[dtype],
    )
    tolerance = 2e-5 if dtype == np.float32 else 1e-10
    reference = finite_derivative(
        evaluate,
        dtype(0),
        args=(np.arange(value.size),),
        tolerances={"rtol": tolerance, "atol": tolerance},
    )
    assert np.all(reference.success), reference
    np.testing.assert_allclose(tangent, reference.df, rtol=tolerance, atol=tolerance)


def test_integer_cell_indices_select_primal_axes_and_keep_directions_last():
    grid = np.arange(24, dtype=np.float64).reshape(3, 4, 2)
    seeds = np.stack((grid * 2, -grid), axis=-1)
    sample = fd.Dual(grid, seeds)
    y = np.array([2, 0, 2], dtype=np.int64)
    x = np.array([1, 3, 1], dtype=np.int64)
    selected = sample[y, x]
    np.testing.assert_array_equal(selected.value, grid[y, x])
    np.testing.assert_array_equal(selected.derivatives, seeds[y, x])
    assert selected.derivatives.shape == (3, 2, 2)
    assert not selected.value.flags.writeable and not selected.derivatives.flags.writeable
    assert sample[y[:0], x[:0]].derivatives.shape == (0, 2, 2)
    with pytest.raises(TypeError):
        sample[np.array([True, False, True])]
