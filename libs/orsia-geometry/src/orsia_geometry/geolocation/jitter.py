"""Sample platform rotation errors independently of instrument exposure times."""

from dataclasses import dataclass, field
from math import ceil, isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from orsia_foundations.time import TimeInterval, validate_times

if TYPE_CHECKING:
    from datetime import datetime

    from numpy.random import Generator

    from orsia_foundations.arrays import Float64Vector, FloatCube, FloatDenseMatrix


@dataclass(frozen=True, slots=True, eq=False)
class JitterHistory:
    """One shared realization of platform jitter, with linear rotation-vector interpolation.

    Attributes:
        epoch: UTC origin of elapsed SI seconds.
        times_s: Read-only float64 (K,) snapshot of strictly increasing knot times.
        rotvec_rad: Read-only float64 (K, 3) snapshot of rotation vectors in nominal
            platform axes. Supply continuous components without angle wrapping.
        validity: Closed span of the knots. A single knot defines one instant.

    Raises:
        ValueError: Invalid epoch, knots, shape, dtype or nonfinite values.
    """

    epoch: datetime
    times_s: Float64Vector
    rotvec_rad: FloatDenseMatrix[np.float64]
    validity: TimeInterval = field(init=False)

    def __post_init__(self) -> None:
        times = self.times_s
        validate_times(times)
        if not times.size or np.any(times[1:] <= times[:-1]):
            raise ValueError("jitter requires strictly increasing knot times")
        vectors = self.rotvec_rad
        if (
            vectors.shape != (times.size, 3)
            or vectors.dtype != np.float64
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("rotvec_rad requires finite float64 (K, 3) rotation vectors")
        object.__setattr__(self, "validity", TimeInterval(self.epoch, times[0], times[-1]))
        for name in ("times_s", "rotvec_rad"):
            snapshot = getattr(self, name).copy()
            snapshot.flags.writeable = False
            object.__setattr__(self, name, snapshot)

    def evaluate(self, times_s: Float64Vector) -> FloatCube[np.float64]:
        """Evaluate rotations from perturbed to nominal platform axes.

        Args:
            times_s: Float64 (N,) elapsed SI seconds at this epoch, in any order.
        Returns:
            Fresh float64 (N, 3, 3) rotation matrices in query order.
        Raises:
            ValueError: Invalid times or extrapolation.
        """
        validate_times(times_s, self.validity)
        vectors = np.column_stack([np.interp(times_s, self.times_s, v) for v in self.rotvec_rad.T])
        return Rotation.from_rotvec(vectors).as_matrix()


@dataclass(frozen=True, slots=True)
class GaussianJitter:
    """Draw independent zero-mean Gaussian rotation vectors at equally spaced knots.

    Attributes:
        sigma_rad: Standard deviations at knots about platform X, Y and Z in radians.
            Linear interpolation reduces variance between knots.
        max_step_s: Positive maximum knot spacing in SI seconds.
    """

    sigma_rad: tuple[float, float, float]
    max_step_s: float

    def __post_init__(self) -> None:
        if len(self.sigma_rad) != 3 or not all(0 <= v < np.inf for v in self.sigma_rad):
            raise ValueError("sigma_rad requires three finite nonnegative deviations")
        if not 0 < self.max_step_s < np.inf:
            raise ValueError("max_step_s must be finite and positive")

    def sample(self, validity: TimeInterval, rng: Generator) -> JitterHistory:
        """Draw a complete history before scheduling any instrument.

        Args:
            validity: Closed interval, including both endpoints.
            rng: NumPy generator advanced only during sampling.
        Returns:
            Reusable rotation errors on the smallest uniform grid meeting the step limit.
        Raises:
            ValueError: The requested grid cannot be represented.
        """
        steps = (validity.stop_s - validity.start_s) / self.max_step_s
        if not isfinite(steps):
            raise ValueError("unrepresentable jitter grid")
        count = ceil(steps) + 1
        times = np.linspace(validity.start_s, validity.stop_s, count, dtype=np.float64)
        vectors = rng.normal(scale=self.sigma_rad, size=(count, 3))
        return JitterHistory(validity.epoch, times, vectors)
