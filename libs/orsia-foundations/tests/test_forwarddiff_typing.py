"""Positive inference fixtures checked by the normal repository Pyrefly gate."""

from collections.abc import Sequence
from typing import assert_type

import numpy as np
from numpy.typing import NDArray

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray


def ordinary_and_dual(
    x: NDArray[np.float32], y: NDArray[np.float64], a: fd.Dual[np.float32], b: fd.Dual[np.float64]
) -> None:
    assert_type(fd.exp(x), NDArray[np.float32])
    assert_type(fd.exp(y), NDArray[np.float64])
    assert_type(fd.exp(a), fd.Dual[np.float32])
    assert_type(fd.exp(b), fd.Dual[np.float64])
    assert_type(fd.exp(np.float32(2)), NDArray[np.float32])
    assert_type(fd.exp(np.float64(2)), NDArray[np.float64])
    assert_type(fd.exp(2.0), NDArray[np.float64])
    assert_type(fd.multiply(x, 2.0), NDArray[np.float32])
    assert_type(fd.multiply(2.0, x), NDArray[np.float32])
    assert_type(fd.multiply(a, x), fd.Dual[np.float32])
    assert_type(fd.multiply(x, a), fd.Dual[np.float32])
    assert_type(fd.multiply(np.float64(2), b), fd.Dual[np.float64])
    assert_type(fd.add(np.float32(2), 2.0), NDArray[np.float32])
    assert_type(fd.add(2.0, np.float32(2)), NDArray[np.float32])
    assert_type(fd.multiply(np.float64(2), 2.0), NDArray[np.float64])
    assert_type(fd.multiply(a.astype(np.dtype(np.float64)), y), fd.Dual[np.float64])
    assert_type(fd.matmul(a, a), fd.Dual[np.float32])
    assert_type(a * 2.0, fd.Dual[np.float32])
    assert_type(2.0 * a, fd.Dual[np.float32])
    assert_type(a[0], fd.Dual[np.float32])
    assert_type(-b, fd.Dual[np.float64])
    assert_type(fd.sum(a), fd.Dual[np.float32])
    assert_type(fd.sum(x), NDArray[np.float32])
    assert_type(fd.reshape(a, (1, -1)), fd.Dual[np.float32])
    assert_type(fd.transpose(b), fd.Dual[np.float64])
    assert_type(fd.broadcast_to(y, (2, 2)), NDArray[np.float64])
    assert_type(fd.constant(1.0, like=a), fd.Dual[np.float32])
    assert_type(fd.power(a, 2), fd.Dual[np.float32])
    assert_type(fd.power(2.0, np.float32(2.0)), NDArray[np.float32])
    assert_type(fd.power(a, np.float32(2.0)), fd.Dual[np.float32])
    assert_type(fd.stack([a, a]), fd.Dual[np.float32])
    assert_type(fd.stack([b, b]), fd.Dual[np.float64])
    assert_type(fd.concatenate([x, x]), NDArray[np.float32])
    assert_type(fd.concatenate([y, y]), NDArray[np.float64])


def generic_collections[P: Float](
    arrays: Sequence[FloatArray[P]], duals: Sequence[fd.Dual[P]]
) -> None:
    assert_type(fd.stack(arrays), NDArray[P])
    assert_type(fd.concatenate(duals), fd.Dual[P])


def generic_model[
    T: (NDArray[np.float32], NDArray[np.float64], fd.Dual[np.float32], fd.Dual[np.float64])
](x: T) -> T:
    return fd.sin(fd.multiply(x, x))


def precision_model[P: Float](x: fd.Dual[P]) -> fd.Dual[P]:
    return fd.exp(fd.multiply(x, 2.0))


def converted_model(x: fd.Dual[np.float32]) -> fd.Dual[np.float64]:
    return x.astype(np.float64) * 2.0


def dual_assembly(x: NDArray[np.float32]) -> None:
    preserving = fd.with_directional_derivatives(precision_model)
    assert_type(
        preserving(x, x[:, None]),
        tuple[NDArray[np.float32], NDArray[np.float32]],
    )
    assert_type(
        fd.jacobian(precision_model, x),
        tuple[NDArray[np.float32], NDArray[np.float32]],
    )
    assert_type(
        fd.jacobian(converted_model, x),
        tuple[NDArray[np.float64], NDArray[np.float64]],
    )
    callback = fd.with_directional_derivatives(converted_model)
    assert_type(callback(x, x[:, None]), tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(
        fd.jacobian(generic_model, x),
        tuple[NDArray[np.float32], NDArray[np.float32]],
    )
    assert_type(
        fd.jacobian(lambda p: p[0] * p[1], x), tuple[NDArray[np.float32], NDArray[np.float32]]
    )
    assert_type(
        fd.jacobian(lambda p: p[0].astype(np.float64) * 2.0, x),
        tuple[NDArray[np.float64], NDArray[np.float64]],
    )


def scalar_derivative() -> None:
    assert_type(
        fd.derivative(precision_model, 0.0), tuple[NDArray[np.float64], NDArray[np.float64]]
    )
    assert_type(
        fd.derivative(generic_model, np.float32(0)), tuple[NDArray[np.float32], NDArray[np.float32]]
    )
    assert_type(
        fd.derivative(converted_model, np.float32(0)),
        tuple[NDArray[np.float64], NDArray[np.float64]],
    )


def precision_operator[P: Float](x: fd.Dual[P]) -> fd.Dual[P]:
    return fd.sin(2.0 * x * x)


def generic_scaled_model[
    T: (NDArray[np.float32], NDArray[np.float64], fd.Dual[np.float32], fd.Dual[np.float64])
](x: T) -> T:
    return fd.sin(fd.multiply(fd.multiply(2.0, x), x))


def generic_power[
    T: (NDArray[np.float32], NDArray[np.float64], fd.Dual[np.float32], fd.Dual[np.float64])
](x: T) -> T:
    return fd.power(x, 2.0)


def precision_power[P: Float](x: fd.Dual[P]) -> fd.Dual[P]:
    return x**2


def generic_dual_conversion[P: Float](x: fd.Dual[P]) -> fd.Dual[np.float64]:
    return x.astype(np.float64) * 2.0


def generic_array_conversion[P: Float](x: NDArray[P]) -> NDArray[np.float64]:
    return fd.multiply(x.astype(np.float64), 2.0)


def new_primitives(
    x: NDArray[np.float32], y: NDArray[np.float64], a: fd.Dual[np.float32], b: fd.Dual[np.float64]
) -> None:
    assert_type(fd.exprel(x), NDArray[np.float32])
    assert_type(fd.exprel(b), fd.Dual[np.float64])
    assert_type(fd.sinc(a), fd.Dual[np.float32])
    assert_type(fd.sinc(y), NDArray[np.float64])
    assert_type(fd.sinc(0.0), NDArray[np.float64])
    assert_type(fd.exprel(np.float32(0)), NDArray[np.float32])
    assert_type(fd.sum_product(y, y, axis=(0,), keepdims=True), NDArray[np.float64])
    assert_type(fd.sum_product(a, 2.0), fd.Dual[np.float32])
    assert_type(fd.sum_product(2.0, a), fd.Dual[np.float32])
    assert_type(fd.sum_product(x, 2.0), NDArray[np.float32])
    assert_type(fd.sum_product(x, a), fd.Dual[np.float32])
    assert_type(fd.sum_product(2.0, 3.0), NDArray[np.float64])


def generic_contraction[
    T: (NDArray[np.float32], NDArray[np.float64], fd.Dual[np.float32], fd.Dual[np.float64])
](x: T) -> T:
    return fd.sum_product(fd.sinc(x), fd.exprel(x), axis=None)


def precision_contraction[P: Float](x: fd.Dual[P]) -> fd.Dual[P]:
    return fd.sum_product(fd.exprel(x), fd.sinc(x))


def exponential_kernels(
    x: NDArray[np.float32], y: NDArray[np.float64], a: fd.Dual[np.float32], b: fd.Dual[np.float64]
) -> None:
    assert_type(fd.exp_product(x, 2.0, 3.0), NDArray[np.float32])
    assert_type(fd.exp_product(a, x, 2.0), fd.Dual[np.float32])
    assert_type(fd.exp_product(2.0, a, x), fd.Dual[np.float32])
    assert_type(fd.exp_product(2.0, x), NDArray[np.float32])
    assert_type(fd.exp_product(2.0, 3.0, x), NDArray[np.float32])
    assert_type(fd.exp_product(2.0, 3.0, np.float32(4.0)), NDArray[np.float32])
    assert_type(fd.exp_product(x, 2.0, a, x), NDArray[np.float32] | fd.Dual[np.float32])
    assert_type(fd.exp_product(2.0), NDArray[np.float64])
    assert_type(fd.weighted_exp_mean(x, a), fd.Dual[np.float32])
    assert_type(fd.weighted_exp_mean(2.0, 3.0), NDArray[np.float64])


def generic_exponential[
    T: (NDArray[np.float32], NDArray[np.float64], fd.Dual[np.float32], fd.Dual[np.float64])
](x: T) -> T:
    return fd.weighted_exp_mean(fd.exp_product(x, x, 3.0), 1.0)


def precision_exponential[P: Float](x: fd.Dual[P]) -> fd.Dual[P]:
    return fd.exp_product(x, 2.0, 3.0)


def scaled_exponential_kernels(
    x: NDArray[np.float32], y: NDArray[np.float64], a: fd.Dual[np.float32], b: fd.Dual[np.float64]
) -> None:
    assert_type(fd.affine_exp_product(x, (x,), (1.0,), (x,)), NDArray[np.float32])
    assert_type(fd.affine_exp_product(x, (x,), (1.0,), ()), NDArray[np.float32])
    assert_type(fd.affine_exp_product(y, (y,), (1.0,), (y,)), NDArray[np.float64])
    assert_type(fd.affine_exp_product(x, (a, x), (1.0, 2.0), (x,)), fd.Dual[np.float32])
    assert_type(fd.affine_exp_product(y, (b,), (1.0,), (y,)), fd.Dual[np.float64])
    assert_type(fd.affine_exp_product(x, (x,), (1.0,), (a,)), fd.Dual[np.float32])
    assert_type(fd.weighted_scaled_exp_product(x, x, x, x), NDArray[np.float32])
    assert_type(fd.weighted_scaled_exp_product(y, y, y, y), NDArray[np.float64])
    assert_type(fd.weighted_scaled_exp_product(a, x, x, x), fd.Dual[np.float32])
    assert_type(fd.weighted_scaled_exp_product(x, a, x, x), fd.Dual[np.float32])
    assert_type(fd.weighted_scaled_exp_product(b, b, y, y), fd.Dual[np.float64])


def generic_scaled_exponential[T: (NDArray[np.float64], fd.Dual[np.float64])](
    x: T, fixed: NDArray[np.float64]
) -> T:
    return fd.affine_exp_product(fixed, (x,), (1.0,), ())


def constrained_scaled_exponential[T: (NDArray[np.float64], fd.Dual[np.float64])](
    x: T, fixed: NDArray[np.float64]
) -> T:
    return fd.weighted_scaled_exp_product(x, x, fixed, fixed)
