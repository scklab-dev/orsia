"""Define the dated pose of the entrance pupil in ITRF."""

from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from .time import TimeInterval

type Vector3 = np.ndarray[tuple[int], np.dtype[np.float64]]
type Rotation3 = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type EarthFrame = Literal["ITRF"]


class PoseTrack(Protocol):
    """Evaluate a pupil pose on a closed interval with one UTC epoch.

    Optical axes are right-handed. +z points towards the scene along the optical
    axis. In the ideal focal plane +x follows increasing columns and +y increasing
    rows. Each rotation maps these axes into ITRF for the chosen camera mount.
    """

    @property
    def validity(self) -> TimeInterval:
        """Closed interval in elapsed SI seconds, with its UTC epoch."""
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
