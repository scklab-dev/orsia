"""Check the shared standalone C++ rules and the Python buffer boundary."""

import os
import shlex
import subprocess
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from orsia_foundations import forwarddiff as fd
from orsia_foundations import get_include
from orsia_foundations.native import forwarddiff_native as native


def test_standalone_header_matches_python(tmp_path):
    source = Path(__file__).parent / "native" / "forwarddiff_native.cpp"
    executable = tmp_path / "forwarddiff-native"
    command = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [
            *command,
            "-std=c++17",
            "-O2",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-I",
            get_include(),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    output = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
    numbers = np.fromstring(output.stdout, sep=" ").reshape(2, 17, 2)
    for row, dtype in zip(numbers, (np.float32, np.float64), strict=True):
        x = fd.Dual(dtype(0.3), np.array([0.7], dtype=dtype))
        y = fd.Dual(dtype(1.2), np.array([-0.3], dtype=dtype))
        results = [x + y, x - y, x * y, x / y, -x]
        results.extend(
            operation(x)
            for operation in (
                fd.exp,
                fd.expm1,
                fd.log,
                fd.log1p,
                fd.sqrt,
                fd.sin,
                fd.cos,
                fd.exprel,
                fd.sinc,
            )
        )
        results.extend(
            [
                x**2.5,
                fd.exp_product(x, y, x),
                fd.weighted_exp_mean(fd.stack([x, y]), fd.stack([y, x])),
            ]
        )
        expected = np.array(
            [(float(result.value), float(result.derivatives[0])) for result in results],
            dtype=np.float64,
        )
        np.testing.assert_allclose(
            row, expected, rtol=3e-6 if dtype == np.float32 else 2e-14, atol=1e-15
        )


@pytest.mark.parametrize(
    "dtype,backend", [(np.float32, native.single), (np.float64, native.double)]
)
def test_native_buffer_rejects_bad_shapes(dtype, backend):
    value = np.ones(2, dtype=dtype)
    seed = np.ones((2, 3), dtype=dtype)
    with pytest.raises(ValueError, match="shape"):
        backend.unary_into(native.Unary.exp, value, value, seed, seed[:1].copy())
    with pytest.raises(ValueError, match="shape"):
        backend.binary_into(native.Binary.multiply, value, value[:1], seed, seed, seed.copy())
    with pytest.raises(ValueError, match="direction"):
        backend.power_into(value, 2.0, np.ones((), dtype=dtype), seed.copy())
    with pytest.raises(ValueError, match="matching"):
        backend.unary_into(native.Unary.exp, value.astype(np.int64), value, seed, seed.copy())
    other_dtype = np.float64 if dtype is np.float32 else np.float32
    with pytest.raises(ValueError, match="matching"):
        backend.binary_into(
            native.Binary.multiply, value, value, seed, seed, seed.astype(other_dtype)
        )
    with pytest.raises(ValueError, match="matching"):
        backend.power_into(value, 2.0, seed.astype(other_dtype), seed.copy())
    with pytest.raises(ValueError, match="matching"):
        backend.power_into(value.astype(value.dtype.newbyteorder("S")), 2.0, seed, seed.copy())
    output = seed.copy()
    output.flags.writeable = False
    with pytest.raises((ValueError, BufferError)):
        backend.power_into(value, 2.0, seed, output)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtype_metadata_does_not_change_native_precision(dtype):
    p = np.array([0.1, 0.2], dtype=np.dtype(dtype, metadata={"unit": "1"}))
    value, jac = fd.jacobian(fd.exp, p)
    assert value.dtype == jac.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(value, np.exp(p))
    np.testing.assert_array_equal(jac, np.diag(value))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_long_weighted_exponential_reduction(dtype):
    values = np.linspace(0.01, 1, 6401, dtype=dtype)
    x = fd.Dual(values, np.ones((len(values), 4), dtype=dtype))
    result = fd.weighted_exp_mean(x, np.ones(len(values), dtype=dtype))
    expected = np.mean(np.exp(values.astype(np.float64)))
    tolerance = 1e-6 if dtype == np.float32 else 3e-14
    np.testing.assert_allclose(result.value, expected, rtol=tolerance)
    np.testing.assert_allclose(
        result.derivatives, np.full(4, expected, dtype=np.float64), rtol=tolerance
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("operation", [fd.exp, fd.expm1])
def test_exponential_derivative_survives_value_underflow(dtype, operation):
    exponent = dtype(-100 if dtype == np.float32 else -800)
    seed = dtype(1e30 if dtype == np.float32 else 1e300)
    result = operation(fd.Dual(exponent, np.array([seed], dtype=dtype)))
    with localcontext() as context:
        context.prec = 90
        expected = float(Decimal(float(exponent)).exp() * Decimal(float(seed)))
    np.testing.assert_allclose(
        result.derivatives, [expected], rtol=2e-4 if dtype == np.float32 else 4e-12, atol=0
    )


def test_opaque_exprel_direction_is_scaled_before_slope_underflow():
    values = -np.array([1e160, 1e200, 1e300], dtype=np.float64)
    result = fd.exprel(fd.Dual(values, -values[:, None]))
    np.testing.assert_allclose(result.value, -1 / values, rtol=5e-15, atol=0)
    np.testing.assert_allclose(result.derivatives[:, 0], -1 / values, rtol=5e-15, atol=0)
