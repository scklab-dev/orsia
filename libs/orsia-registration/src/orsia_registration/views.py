"""Prepare views and transform fitted maps back to native image coordinates."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .estimation import ImageView
from .transforms import FitRejection, TransformEstimate, check_pixel_coordinates

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, MaskRC
    from orsia_foundations.precision import Float, FloatArray

    from .transforms import ReferenceSupport


def prepare_view(
    values: FloatDenseMatrix,
    valid: MaskRC,
    *,
    crop_rc: tuple[slice, slice] | None = None,
    stride_rc: tuple[int, int] = (1, 1),
) -> tuple[ImageView, tuple[int, int], tuple[int, int]]:
    """Crop at unit step, then decimate the image and admission together.

    Returns:
        A snapshot of the view, its native origin `(row, column)`, and its
        positive integer steps in native pixels. The values retain their dtype.

    Raises:
        ValueError: Invalid image, mask, crop, stride or retained pixel value.
    """
    if values.ndim != 2 or valid.shape != values.shape or valid.dtype != np.bool_:
        raise ValueError("values and a Boolean mask must have the same 2D shape")
    _check_axes((0, 0), stride_rc)
    row, col = (slice(None), slice(None)) if crop_rc is None else crop_rc
    if any(part.step not in (None, 1) for part in (row, col)):
        raise ValueError("crop uses unit steps; specify decimation separately")
    r0, r1, _ = row.indices(values.shape[0])
    c0, c1, _ = col.indices(values.shape[1])
    rows = slice(r0, r1, stride_rc[0])
    cols = slice(c0, c1, stride_rc[1])
    return ImageView(values[rows, cols], valid[rows, cols]), (r0, c0), stride_rc


def native_estimate(
    estimate: TransformEstimate | FitRejection,
    *,
    reference_origin_rc: tuple[int, int],
    reference_stride_rc: tuple[int, int],
    moving_origin_rc: tuple[int, int],
    moving_stride_rc: tuple[int, int],
) -> TransformEstimate | FitRejection:
    """Express a complete view-space estimate on the two native pixel frames.

    Map native reference coordinates back to their view, apply the fitted map,
    then convert the result to native moving coordinates. The support follows
    the reference conversion only. The Jacobian's moving axes scale with
    the moving stride; the parameter order, units and covariance do not change.

    Returns:
        A native estimate, or the original rejection with no replacement map.

    Raises:
        ValueError: Invalid view origins or strides on a successful estimate.
    """
    if isinstance(estimate, FitRejection):
        return estimate
    _check_axes(reference_origin_rc, reference_stride_rc)
    _check_axes(moving_origin_rc, moving_stride_rc)

    def to_reference_view(rc: FloatArray[Float]) -> FloatArray[Float]:
        check_pixel_coordinates(rc)
        origin = np.asarray(reference_origin_rc, dtype=rc.dtype)
        stride = np.asarray(reference_stride_rc, dtype=rc.dtype)
        return (rc - origin) / stride

    def transform(rc: FloatArray[Float]) -> FloatArray[Float]:
        result = estimate.transform(to_reference_view(rc))
        return result * np.asarray(moving_stride_rc, dtype=result.dtype) + np.asarray(
            moving_origin_rc, dtype=result.dtype
        )

    linearization = estimate.linearization
    if linearization is not None:
        view_jacobian = linearization.coordinate_jacobian

        def jacobian(rc: FloatArray[Float]) -> FloatArray[Float]:
            value = view_jacobian(to_reference_view(rc))
            return value * np.asarray(moving_stride_rc, dtype=value.dtype)[:, None]

        linearization = replace(linearization, coordinate_jacobian=jacobian)
    return TransformEstimate(
        transform, _NativeSupport(estimate.support, to_reference_view), linearization
    )


@dataclass(frozen=True, eq=False)
class _NativeSupport:
    view: ReferenceSupport
    to_view: Callable[[FloatArray[Float]], FloatArray[Float]]

    def contains(
        self, reference_rc: FloatArray[Float]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
        return self.view.contains(self.to_view(reference_rc))


def _check_axes(origin: tuple[int, int], stride: tuple[int, int]) -> None:
    if len(origin) != 2 or any(type(value) is not int or value < 0 for value in origin):
        raise ValueError("view origins must be nonnegative integer pixel indices")
    if len(stride) != 2 or any(type(value) is not int or value < 1 for value in stride):
        raise ValueError("view strides must be positive integers")
