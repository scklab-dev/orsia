"""Shared type annotations for Orsia's supported NumPy floating precisions."""

import numpy as np
from numpy.typing import NDArray

type Float = np.float32 | np.float64
type FloatArray[P: Float] = NDArray[P]
type FloatDType[P: Float] = type[P] | np.dtype[P]


def require_float_dtype(dtype: np.dtype[Float]) -> None:
    """Require a dtype supported by Orsia's floating-point calculations.

    Args:
        dtype: Dtype to validate before materializing arrays or running a calculation.

    Raises:
        ValueError: The dtype is not native float32 or float64.
    """
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("expected a native float32 or float64 dtype")


def require_same_float_dtype(first: FloatArray[Float], /, *others: FloatArray[Float]) -> None:
    """Check the common precision of arrays before a numerical operation.

    Args:
        first: Array defining the dtype of the operation.
        *others: Additional arrays which must have the same dtype.

    Raises:
        ValueError: The dtype is not native float32 or float64, or the arrays differ in dtype.
    """
    require_float_dtype(first.dtype)
    if any(array.dtype != first.dtype for array in others):
        raise ValueError("arrays must have the same dtype; convert explicitly before calculation")
