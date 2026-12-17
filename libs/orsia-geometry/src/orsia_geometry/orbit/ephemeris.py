"""Evaluate one sampled, interpolable GCRS arc without extrapolation."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np

from orsia_foundations.time import TimeInterval, validate_times
from orsia_geometry.frames import CartesianStates

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, eq=False)
class Ephemeris:
    """One continuous arc of position and velocity, sampled at increasing GCRS times.

    The caller warrants that the arc is interpolable and chooses sample spacing
    for the intended error budget. The immutable state batch is retained as-is.
    """

    frame: ClassVar[Literal["GCRS"]] = "GCRS"
    samples: CartesianStates
    validity: TimeInterval = field(init=False)

    def __post_init__(self) -> None:
        times = self.samples.times_s
        if self.samples.frame != "GCRS" or times.size < 2 or np.any(times[1:] <= times[:-1]):
            raise ValueError("ephemeris requires at least two strictly increasing GCRS samples")
        if not np.isfinite(times[-1] - times[0]):
            raise ValueError("ephemeris arc duration must be representable")
        object.__setattr__(self, "validity", TimeInterval(self.samples.epoch, times[0], times[-1]))

    def __call__(self, times_s: NDArray[np.float64]) -> CartesianStates:
        """Interpolate using cubic Hermite polynomials.

        Returns:
            GCRS positions and differentiated velocities in query order.
        """
        validate_times(times_s, self.validity)
        times = self.samples.times_s
        lower = np.clip(np.searchsorted(times, times_s, side="right") - 1, 0, times.size - 2)
        upper = lower + 1
        dt = (times[upper] - times[lower])[:, None]
        u = (times_s - times[lower])[:, None] / dt
        p0, p1 = self.samples.positions_m[lower], self.samples.positions_m[upper]
        v0, v1 = self.samples.velocities_m_s[lower], self.samples.velocities_m_s[upper]
        delta = (p1 - p0) / dt
        # Evaluate in local coordinates so the derivative does not subtract large positions.
        a, b = 3 * delta - 2 * v0 - v1, v0 + v1 - 2 * delta
        positions = p0 + (times_s - times[lower])[:, None] * (v0 + u * (a + u * b))
        velocities = v0 + u * (2 * a + 3 * u * b)
        # Return exact snapshots at all nodes, including the final one.
        last = times_s == times[-1]
        positions[last] = self.samples.positions_m[-1]
        velocities[last] = self.samples.velocities_m_s[-1]
        return CartesianStates(self.validity.epoch, "GCRS", times_s, positions, velocities)
