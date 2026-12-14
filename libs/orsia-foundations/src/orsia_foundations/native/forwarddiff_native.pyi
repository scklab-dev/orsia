"""Internal typed buffer bindings for the shared C++ differentiation rules."""

from enum import Enum
from typing import Protocol

from orsia_foundations.precision import Float, FloatArray

class Unary(Enum):
    negative = 0
    exp = 1
    expm1 = 2
    log = 3
    log1p = 4
    sqrt = 5
    sin = 6
    cos = 7
    exprel = 8
    sinc = 9

class Binary(Enum):
    add = 0
    subtract = 1
    multiply = 2
    divide = 3

class Precision(Protocol):
    def unary_into(
        self,
        operation: Unary,
        input: FloatArray[Float],
        value: FloatArray[Float],
        seed: FloatArray[Float],
        output: FloatArray[Float],
    ) -> None: ...
    def binary_into(
        self,
        operation: Binary,
        left: FloatArray[Float],
        right: FloatArray[Float],
        left_seed: FloatArray[Float],
        right_seed: FloatArray[Float],
        output: FloatArray[Float],
    ) -> None: ...
    def power_into(
        self,
        input: FloatArray[Float],
        exponent: float,
        seed: FloatArray[Float],
        output: FloatArray[Float],
        odd: bool | None = None,
    ) -> None: ...
    def exp_product(
        self, values: list[FloatArray[Float]], seeds: list[FloatArray[Float]]
    ) -> tuple[FloatArray[Float], FloatArray[Float]]: ...
    def affine_exp_product(
        self,
        offset: FloatArray[Float],
        scales: list[float],
        values: list[FloatArray[Float]],
        seeds: list[FloatArray[Float]],
    ) -> tuple[FloatArray[Float], FloatArray[Float]]: ...
    def weighted_scaled_exp_product(
        self, operands: list[FloatArray[Float]]
    ) -> tuple[FloatArray[Float], FloatArray[Float]]: ...
    def weighted_exp_mean(
        self,
        input: FloatArray[Float],
        weights: FloatArray[Float],
        input_seed: FloatArray[Float],
        weight_seed: FloatArray[Float],
    ) -> tuple[FloatArray[Float], FloatArray[Float]]: ...
    def sum_product_differential(
        self,
        left: FloatArray[Float],
        right: FloatArray[Float],
        left_seed: FloatArray[Float],
        right_seed: FloatArray[Float],
    ) -> FloatArray[Float]: ...

def matmul_differential(
    a: FloatArray[Float],
    b: FloatArray[Float],
    left_seed: FloatArray[Float] | None,
    right_seed: FloatArray[Float] | None,
    shape: tuple[int, ...],
    count: int,
) -> FloatArray[Float]: ...

single: Precision
double: Precision
