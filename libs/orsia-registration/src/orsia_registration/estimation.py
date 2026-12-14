"""Masked views and estimation on a fixed pair of pixel grids."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.precision import Float, FloatArray

from .transforms import FitRejection, TransformEstimate, snapshot_float_array


@dataclass(frozen=True, slots=True, eq=False)
class ImageView:
    """Owned read-only image and validity mask, indexed in pixel (row, column) order.

    Both arrays must have the same nonempty 2D shape. Only pixels marked valid
    must be finite. Pixel (0, 0) is the centre of the first pixel.
    """

    values: FloatArray[Float]
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        values = snapshot_float_array(self.values)
        valid = self.valid.copy()
        if values.ndim != 2 or not values.size or valid.shape != values.shape:
            raise ValueError("image and mask must have the same nonempty 2D shape")
        if valid.dtype != np.dtype(np.bool_) or not np.isfinite(values[valid]).all():
            raise ValueError("valid pixels must be finite and validity must be boolean")
        valid.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid", valid)


class CoregistrationMethod(Protocol):
    """Estimate a full pixel map on one pair, optionally guided by a previous estimate."""

    def estimate(
        self, reference: ImageView, moving: ImageView, *, initial: TransformEstimate | None = None
    ) -> TransformEstimate | FitRejection:
        """Estimate or report an expected failure without changing the inputs."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class RegistrationSequence:
    """Use several estimators as one method, retaining only the latest complete map."""

    methods: tuple[CoregistrationMethod, ...]

    def __post_init__(self) -> None:
        if not self.methods:
            raise ValueError("a registration sequence needs at least one estimator")

    def estimate(
        self,
        reference: ImageView,
        moving: ImageView,
        *,
        initial: TransformEstimate | None = None,
    ) -> TransformEstimate | FitRejection:
        """Run successive estimates on the same views without intermediate resampling.

        Returns:
            The final estimate or the first failure, without implicit fallback.
        """
        result: TransformEstimate | None = initial
        for method in self.methods:
            stage = method.estimate(reference, moving, initial=result)
            if isinstance(stage, FitRejection):
                return stage
            result = stage
        assert result is not None
        return result
