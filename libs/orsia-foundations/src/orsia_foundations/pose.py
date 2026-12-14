"""Share optical frame identity and the interface of a dated pupil pose."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from .time import TimeInterval

type Vector3 = np.ndarray[tuple[int], np.dtype[np.float64]]
type Rotation3 = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type EarthFrame = Literal["ITRF"]


@dataclass(frozen=True, slots=True, eq=False)
class OpticalFrame:
    """Three oriented optical axes; share the same instance to declare a common frame."""

    axes: tuple[str, str, str]

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        if len(axes) != 3 or any(not isinstance(axis, str) or not axis for axis in axes):
            raise ValueError("an optical frame must describe its three oriented axes")
        object.__setattr__(self, "axes", axes)


class PoseTrack(Protocol):
    """Evaluate a pupil pose on a closed interval with one UTC epoch."""

    @property
    def validity(self) -> TimeInterval:
        """Closed interval in elapsed SI seconds, with its UTC epoch."""
        ...

    @property
    def optical_frame(self) -> OpticalFrame:
        """Input frame of the rotations from optical to terrestrial axes."""
        ...

    @property
    def earth_frame(self) -> EarthFrame:
        """Terrestrial frame of the returned origin and rotated directions."""
        ...

    def at(self, t_s: float) -> tuple[Vector3, Rotation3]:
        """Evaluate the pose at elapsed SI seconds from the declared epoch.

        Returns:
            Origin in metres `(3,)` and proper optical-to-earth rotation `(3, 3)`, both float64.
        """
        ...
