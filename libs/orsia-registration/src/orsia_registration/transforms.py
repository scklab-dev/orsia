"""Reference-to-moving pixel maps, geometric support and estimation results."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.precision import Float, FloatArray, require_float_dtype


class ReferenceSupport(Protocol):
    """Domain of use of a transform in its reference view, distinct from sampling validity."""

    def contains(self, reference_rc: FloatArray[Float]) -> NDArray[np.bool_]:
        """Return membership of each coordinate, with shape matching its leading axes."""
        ...


@dataclass(frozen=True, slots=True)
class PixelBounds:
    """Inclusive rectangular extent in reference pixel centres (row, column)."""

    lower_rc: tuple[float, float]
    upper_rc: tuple[float, float]

    def __post_init__(self) -> None:
        if (
            len(self.lower_rc) != 2
            or len(self.upper_rc) != 2
            or not np.isfinite((*self.lower_rc, *self.upper_rc)).all()
            or any(a > b for a, b in zip(self.lower_rc, self.upper_rc, strict=True))
        ):
            raise ValueError("expected finite ordered lower and upper (row, column) bounds")

    def contains(self, reference_rc: FloatArray[Float]) -> NDArray[np.bool_]:
        """Check inclusive bounds; a downstream sampler still checks native validity.

        Returns:
            Boolean membership for each coordinate.
        """
        check_pixel_coordinates(reference_rc)
        return np.asarray(
            np.all((reference_rc >= self.lower_rc) & (reference_rc <= self.upper_rc), axis=-1)
        )


class ImageTransform(Protocol):
    """Evaluate a complete reference-to-moving map in (row, column) pixel coordinates."""

    def __call__(self, reference_rc: FloatArray[Float]) -> FloatArray[Float]:
        """Map finite coordinates of shape (..., 2) to finite coordinates of the same shape."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Affine:
    """Nonsingular affine map with an owned, read-only (2, 3) matrix.

    Its first two columns multiply reference row and column; the last column
    adds an offset in moving pixels. The two output rows are moving row and column.
    """

    matrix: FloatArray[Float]

    def __post_init__(self) -> None:
        matrix = snapshot_float_array(self.matrix)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            raise ValueError("expected a finite affine (2, 3) matrix")
        if np.linalg.slogdet(matrix[:, :2]).sign == 0:
            raise ValueError("affine linear part must be nonsingular")
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def from_translation(cls, offset_rc: FloatArray[Float]) -> Affine:
        """Represent a translation in the affine family.

        Returns:
            An affine map with identity linear part and the given pixel offset.
        Raises:
            ValueError: The offset is not a finite pair in (row, column) order.
        """
        check_pixel_coordinates(offset_rc)
        if offset_rc.shape != (2,):
            raise ValueError("translation needs two offset coordinates")
        return cls(np.column_stack((np.eye(2, dtype=offset_rc.dtype), offset_rc)))

    def __call__(self, reference_rc: FloatArray[Float]) -> FloatArray[Float]:
        """Evaluate the affine map.

        Returns:
            Moving (row, column) coordinates of the same shape as the input.
        """
        check_pixel_coordinates(reference_rc)
        with np.errstate(over="ignore", invalid="ignore"):
            moving_rc = reference_rc @ self.matrix[:, :2].T + self.matrix[:, 2]
        check_pixel_coordinates(moving_rc)
        return moving_rc


@dataclass(frozen=True, slots=True, eq=False)
class Homography:
    """Nonsingular projective map in homogeneous (row, column, 1) coordinates.

    The (3, 3) matrix is normalized by its largest absolute entry and kept as an
    owned, read-only copy at its original precision. Evaluation divides the first
    two homogeneous output coordinates by the third and rejects a projective pole.
    """

    matrix: FloatArray[Float]

    def __post_init__(self) -> None:
        require_float_dtype(self.matrix.dtype)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise ValueError("expected a finite homography (3, 3) matrix")
        scale = np.max(np.abs(self.matrix))
        if scale == 0:
            raise ValueError("homography must be nonsingular")
        matrix = snapshot_float_array(self.matrix / scale)
        if np.linalg.slogdet(matrix).sign == 0:
            raise ValueError("homography must be nonsingular")
        object.__setattr__(self, "matrix", matrix)

    def _denominator(self, rc: FloatArray[Float]) -> FloatArray[Float]:
        w = rc @ self.matrix[2, :2] + self.matrix[2, 2]
        terms = abs(rc) @ abs(self.matrix[2, :2]) + abs(self.matrix[2, 2])
        eps = 8 * np.finfo(self.matrix.dtype).eps
        if not np.all(np.isfinite(w) & (abs(w) > eps * terms)):
            raise ValueError("homography is undefined at a projective pole")
        return np.asarray(w)

    def __call__(self, reference_rc: FloatArray[Float]) -> FloatArray[Float]:
        """Evaluate the projective map.

        Returns:
            Moving (row, column) coordinates of the same shape as the input.
        Raises:
            ValueError: The input coordinates or their projection are not finite.
        """
        check_pixel_coordinates(reference_rc)
        w = self._denominator(reference_rc)
        with np.errstate(over="ignore", invalid="ignore"):
            moving_rc = (reference_rc @ self.matrix[:2, :2].T + self.matrix[:2, 2]) / w[..., None]
        check_pixel_coordinates(moving_rc)
        return moving_rc

    def _validate_bounds(self, bounds: PixelBounds) -> None:
        r0, c0 = bounds.lower_rc
        r1, c1 = bounds.upper_rc
        corners = np.array(((r0, c0), (r0, c1), (r1, c0), (r1, c1)), dtype=np.float64)
        w = self._denominator(corners)
        if np.min(w) < 0 < np.max(w):
            raise ValueError("homography support crosses a projective pole")
        self(corners)


@dataclass(frozen=True, slots=True, eq=False)
class TransformLinearization:
    """First-order map from fitted parameters to moving pixel positions.

    The ordered names and units label both columns of the coordinate Jacobian and
    both axes of the optional (p, p) parameter covariance. The Jacobian is evaluated
    at reference coordinates of shape (..., 2) and returns (..., 2, p) in moving
    pixels per parameter unit, at the nominal map within its support. Covariance
    is a read-only copy; None means unknown, not zero.
    """

    parameter_names: tuple[str, ...]
    parameter_units: tuple[str, ...]
    coordinate_jacobian: Callable[[FloatArray[Float]], FloatArray[Float]]
    covariance: FloatArray[Float] | None = None

    def __post_init__(self) -> None:
        size = len(self.parameter_names)
        if not size or len(set(self.parameter_names)) != size or len(self.parameter_units) != size:
            raise ValueError("expected unique parameter names and one unit per parameter")
        if self.covariance is not None:
            object.__setattr__(self, "covariance", snapshot_covariance(self.covariance, size))


@dataclass(frozen=True, slots=True, eq=False)
class TransformEstimate:
    """Complete image map with reference support and optional fitted-parameter linearization.

    A Homography with PixelBounds is checked for poles over the whole rectangle.
    Providers of other support types must ensure their map is finite on that support.
    """

    transform: ImageTransform
    support: ReferenceSupport
    linearization: TransformLinearization | None = None

    def __post_init__(self) -> None:
        if isinstance(self.transform, Homography) and isinstance(self.support, PixelBounds):
            self.transform._validate_bounds(self.support)

    @property
    def covariance(self) -> FloatArray[Float] | None:
        """Parameter covariance in linearization order, or None if unknown."""
        return None if self.linearization is None else self.linearization.covariance

    @classmethod
    def from_translation(
        cls,
        offset_rc: FloatArray[Float],
        support: ReferenceSupport,
        covariance: FloatArray[Float] | None = None,
    ) -> TransformEstimate:
        """Represent an estimate constrained to translation.

        Returns:
            An affine estimate with only the two pixel offsets treated as fitted.
        """
        return cls(
            Affine.from_translation(offset_rc),
            support,
            TransformLinearization(
                ("delta_row", "delta_column"), ("pixel", "pixel"), _offset_jacobian, covariance
            ),
        )


def _offset_jacobian(rc: FloatArray[Float]) -> FloatArray[Float]:
    check_pixel_coordinates(rc)
    return np.broadcast_to(np.eye(2, dtype=rc.dtype), (*rc.shape[:-1], 2, 2))


@dataclass(frozen=True, slots=True)
class FitRejection:
    """Expected estimation failure, distinct from an invalid input contract."""

    reason: Literal[
        "insufficient_overlap",
        "ambiguous",
        "unidentifiable",
        "non_convergence",
        "covariance_unavailable",
    ]
    detail: str


def snapshot_float_array[P: Float](values: FloatArray[P]) -> FloatArray[P]:
    """Snapshot floating-point values without changing their precision.

    Returns:
        A read-only copy with the original float32 or float64 dtype.
    """
    require_float_dtype(values.dtype)
    result = values.copy()
    result.setflags(write=False)
    return result


def check_pixel_coordinates(rc: FloatArray[Float]) -> None:
    """Validate finite floating-point coordinates with a final (row, column) axis.

    Raises:
        ValueError: The coordinate array has the wrong shape or nonfinite values.
    """
    require_float_dtype(rc.dtype)
    if rc.ndim == 0 or rc.shape[-1] != 2 or not np.isfinite(rc).all():
        raise ValueError("expected finite pixel (row, column) coordinates of shape (..., 2)")


def snapshot_covariance(values: FloatArray[Float], size: int) -> FloatArray[Float]:
    """Validate a covariance for a vector of the given size.

    Returns:
        A read-only copy of the square covariance, preserving its dtype.
    Raises:
        ValueError: The matrix has the wrong shape, contains nonfinite values,
            or fails symmetry or positive semidefiniteness checks.
    """
    cov = snapshot_float_array(values)
    if cov.shape != (size, size) or not np.isfinite(cov).all():
        raise ValueError("covariance must be finite and match the number of coordinates")
    if np.any(cov.diagonal() < 0):
        raise ValueError("covariance must have nonnegative variances and be positive semidefinite")
    scale = np.max(np.abs(cov), initial=0)
    if scale:
        normal = cov.astype(np.float64) / scale
        tol = 32 * np.finfo(cov.dtype).eps
        if np.max(np.abs(normal - normal.T)) > tol:
            raise ValueError("covariance must be symmetric")
        if np.linalg.eigvalsh((normal + normal.T) / 2)[0] < -tol:
            raise ValueError("covariance must be positive semidefinite")
    return cov
