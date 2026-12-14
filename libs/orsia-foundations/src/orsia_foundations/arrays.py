"""Share NumPy dtypes and axis ranks across library boundaries."""

import numpy as np

from .precision import Float

type FloatVector[P: Float = Float] = np.ndarray[tuple[int], np.dtype[P]]
type Float64Vector = FloatVector[np.float64]
type FloatDenseMatrix[P: Float = Float] = np.ndarray[tuple[int, int], np.dtype[P]]
type FloatCube[P: Float = Float] = np.ndarray[tuple[int, int, int], np.dtype[P]]
type MaskVector = np.ndarray[tuple[int], np.dtype[np.bool_]]
type MaskRC = np.ndarray[tuple[int, int], np.dtype[np.bool_]]
type MaskCube = np.ndarray[tuple[int, int, int], np.dtype[np.bool_]]
type UInt8Vector = np.ndarray[tuple[int], np.dtype[np.uint8]]
type UInt8RC = np.ndarray[tuple[int, int], np.dtype[np.uint8]]
type IndexVector = np.ndarray[tuple[int], np.dtype[np.intp]]
type IndexRC = np.ndarray[tuple[int, int], np.dtype[np.intp]]
