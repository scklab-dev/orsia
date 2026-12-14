"""Project a declared local measurement and map-parameter error model."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_array, hstack

from orsia_foundations.covariance import propagate, propagate_bias
from orsia_foundations.precision import require_float_dtype

if TYPE_CHECKING:
    from collections.abc import Sequence

    from orsia_foundations.arrays import FloatDenseMatrix, FloatVector
    from orsia_foundations.covariance import Covariance


@dataclass(frozen=True, slots=True, eq=False)
class ParameterBlock:
    """Describe one ordered set of map parameters for a local linearization.

    Use a single block for shared parameters, with the total sensitivity to
    each parameter across all its occurrences in the processing chain.

    Attributes:
        size: Number of parameter coordinates.
        jacobian: Read-only `(output, parameter)` snapshot of partial derivatives
            in output units per parameter unit, with the input measurements held
            fixed. `None` means the derivative is unavailable, not zero.
        covariance: Optional marginal covariance on these parameter coordinates.
    """

    size: int
    jacobian: FloatDenseMatrix | None
    covariance: Covariance | None = None

    def __post_init__(self) -> None:
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 1:
            raise ValueError("a parameter block requires a positive integer size")
        if self.covariance is not None and self.covariance.shape != (self.size, self.size):
            raise ValueError("parameter covariance must match the block coordinate order")
        jac = self.jacobian
        if jac is not None:
            if jac.ndim != 2 or jac.shape[1] != self.size:
                raise ValueError("parameter Jacobian columns must match the block coordinate order")
            require_float_dtype(jac.dtype)
            if not np.isfinite(jac).all():
                raise ValueError("parameter Jacobian must be finite")
            snapshot = np.frombuffer(jac.tobytes(), dtype=jac.dtype).reshape(jac.shape)
            object.__setattr__(self, "jacobian", snapshot)


@dataclass(frozen=True, slots=True, eq=False)
class CoadditionUncertainty:
    """First-order covariances and signed bias on the selected output axis.

    Attributes:
        radiometric: Covariance in output units squared with parameters fixed.
        by_parameter_block: Individual marginal projections in block order,
            in output units squared. Only explicitly supplied marginals with
            available derivatives are projected. These terms need not be independent.
        joint: Covariance in output units squared from the explicit joint model,
            including measurement/parameter and inter-block cross terms.
        signed_bias: Read-only bias in output units from the explicit joint bias vector.

    `None` denotes an unavailable result. A projected zero is a known zero.
    """

    radiometric: Covariance | None
    by_parameter_block: tuple[Covariance | None, ...]
    joint: Covariance | None
    signed_bias: FloatVector | None


def propagate_coaddition(
    weights: FloatDenseMatrix | csr_array,
    *,
    parameter_blocks: Sequence[ParameterBlock] = (),
    native_covariance: Covariance | None = None,
    joint_covariance: Covariance | None = None,
    signed_bias: FloatVector | None = None,
) -> CoadditionUncertainty:
    """Project errors through a supplied first-order linearization on explicit axes.

    Args:
        weights: Fixed-parameter Jacobian `(output, input measurement)` as a
            float32 or float64 dense matrix or CSR array. Supply the actual
            coefficients of the complete chain on the selected outputs, e.g.
            the product of alignment and coaddition operators in processing order.
        parameter_blocks: Parameter axes in caller order, each on the same
            output rows as `weights`. An empty sequence declares no such axes.
        native_covariance: Covariance on the measurement columns of `weights`.
        joint_covariance: Alternative to `native_covariance`. On both axes, list
            measurement columns first, followed by parameters in block and then
            coordinate order. Include all cross terms. The caller establishes the
            order and units; covariance shapes alone cannot verify them.
        signed_bias: Finite bias in the same joint coordinate order and units,
            supplied independently of the covariance.

    Returns:
        The fixed-parameter, separate parameter, and joint projections when known.
        An unavailable parameter derivative leaves joint covariance and bias
        unavailable, while the supported marginal projections remain usable.
    Raises:
        ValueError: Incompatible shapes, nonfinite coefficients or biases, or both
            native and joint covariances supplied.

    Admission changes, rejected fits and stencil transitions may make this local
    model inadequate. Replaying the processing chain can capture those effects.
    """
    rows, columns = _validated_shape(weights)
    if native_covariance is not None and joint_covariance is not None:
        raise ValueError("provide measurement covariance separately or as part of the joint model")
    parameter_count = sum(block.size for block in parameter_blocks)
    if any(b.jacobian is not None and b.jacobian.shape[0] != rows for b in parameter_blocks):
        raise ValueError("parameter Jacobian rows must follow the selected output order")
    if signed_bias is not None:
        _validate_bias(signed_bias, columns + parameter_count)

    radiometric = joint = bias = None
    if joint_covariance is not None:
        # Zero parameter columns isolate the measurement marginal of the joint model.
        fixed = _append(weights, (csr_array((rows, parameter_count), dtype=weights.dtype),))
        radiometric = propagate(joint_covariance, fixed)
    elif native_covariance is not None:
        radiometric = propagate(native_covariance, weights)
    separate = tuple(_project_block(block) for block in parameter_blocks)
    jacobians = tuple(b.jacobian for b in parameter_blocks if b.jacobian is not None)
    if len(jacobians) == len(parameter_blocks) and (
        joint_covariance is not None or signed_bias is not None
    ):
        design = _append(weights, jacobians)
        if joint_covariance is not None:
            joint = propagate(joint_covariance, design)
        if signed_bias is not None:
            bias = propagate_bias(signed_bias, design)
    return CoadditionUncertainty(radiometric, separate, joint, bias)


def _project_block(block: ParameterBlock) -> Covariance | None:
    if block.covariance is None or block.jacobian is None:
        return None
    return propagate(block.covariance, block.jacobian)


def _append(
    weights: FloatDenseMatrix | csr_array, blocks: tuple[FloatDenseMatrix | csr_array, ...]
) -> FloatDenseMatrix | csr_array:
    if not blocks:
        return weights
    if isinstance(weights, csr_array) or any(isinstance(b, csr_array) for b in blocks):
        return cast(
            "csr_array", hstack(tuple(csr_array(b) for b in (weights, *blocks)), format="csr")
        )
    return np.column_stack((weights, *cast("tuple[FloatDenseMatrix, ...]", blocks)))


def _validated_shape(weights: FloatDenseMatrix | csr_array) -> tuple[int, int]:
    if not isinstance(weights, (np.ndarray, csr_array)) or weights.ndim != 2:
        raise ValueError("expected a two-dimensional dense or CSR measurement Jacobian")
    shape = weights.shape
    if shape is None or len(shape) != 2:
        raise ValueError("measurement Jacobian must declare both axes")
    require_float_dtype(weights.dtype)
    coefficients = weights.data if isinstance(weights, csr_array) else weights
    if not np.isfinite(coefficients).all():
        raise ValueError("measurement Jacobian must be finite")
    return shape[0], shape[1]


def _validate_bias(bias: FloatVector, count: int) -> None:
    require_float_dtype(bias.dtype)
    if bias.shape != (count,) or not np.isfinite(bias).all():
        raise ValueError("signed bias must be finite and match the joint coordinate order")
