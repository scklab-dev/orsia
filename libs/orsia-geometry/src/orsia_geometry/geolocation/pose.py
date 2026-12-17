"""Evaluate optical origins and axes directly in ITRF or compose a fixed platform mount."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.time import validate_times
from orsia_geometry.earth.geodetic import from_geocentric, to_geocentric
from orsia_geometry.frames import frame_rotations, transform_states
from orsia_geometry.geolocation.pointing import AlongTrackScan, Nadir, StareAt, platform_attitude

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from orsia_foundations.arrays import Float64Vector, FloatCube, FloatDenseMatrix
    from orsia_foundations.pose import EarthFrame, PoseTrack, Rotation3, Vector3
    from orsia_foundations.time import TimeInterval
    from orsia_geometry.frames import CartesianStates, Frame
    from orsia_geometry.geolocation.agility import PlatformAgility
    from orsia_geometry.geolocation.jitter import JitterHistory


type PoseAt = Callable[[Float64Vector], tuple[FloatDenseMatrix[np.float64], FloatCube[np.float64]]]
type AttitudeAt = Callable[[Float64Vector], FloatCube[np.float64]]


@dataclass(frozen=True, slots=True, eq=False)
class OpticalMount:
    """Fixed platform-frame offset in metres and proper rotation from optical to platform axes.

    Both inputs are held as read-only float64 snapshots.
    """

    offset_p_m: Vector3
    optical_to_platform: Rotation3

    def __post_init__(self) -> None:
        _validate_vectors(self.offset_p_m, (3,), "mount offset")
        _validate_rotations(self.optical_to_platform, (3, 3))
        for name in ("offset_p_m", "optical_to_platform"):
            value = getattr(self, name).copy()
            value.flags.writeable = False
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True, eq=False)
class OpticalPoseModel:
    """One evaluable optical pose in ITRF over a closed interval of elapsed SI seconds.

    `pose_at` accepts an arbitrary float64 (N,) batch at `validity.epoch`, returning
    geocentric origins in metres (N, 3) and optical-to-ITRF rotations (N, 3, 3).
    Keep the callback's configuration stable while using the model.
    """

    validity: TimeInterval
    pose_at: PoseAt

    @property
    def earth_frame(self) -> EarthFrame:
        """Terrestrial frame of the pose origins and rotated directions."""
        return "ITRF"

    def at(self, t_s: float) -> tuple[Vector3, Rotation3]:
        """Evaluate one pose at elapsed SI seconds from `validity.epoch`.

        Returns:
            Pupil origin in metres and the proper optical-to-ITRF rotation.
        """
        origins, rotations = self.evaluate(np.array([t_s], dtype=np.float64))
        return origins[0], rotations[0]

    def evaluate(
        self, times_s: Float64Vector
    ) -> tuple[FloatDenseMatrix[np.float64], FloatCube[np.float64]]:
        """Evaluate at finite supported times.

        Returns:
            Origins and rotations in query order, including repeats.
        """
        validate_times(times_s, self.validity)
        if not times_s.size:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3, 3), dtype=np.float64)
        origins, rotations = self.pose_at(times_s.copy())
        _validate_vectors(origins, (times_s.size, 3), "optical origins")
        _validate_rotations(rotations, (times_s.size, 3, 3))
        return origins, rotations


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Platform:
    """Share a trajectory, orientation and optional jitter across fixed mounts.

    Attributes:
        trajectory: Stable callable returning Cartesian states in query order for
            float64 (N,) elapsed SI seconds. Scans can request auxiliary times.
        validity: Closed interval at a UTC epoch. Defaults to trajectory.validity.
        frame: Trajectory axes, ITRF, GCRS or TEME. Defaults to trajectory.frame.
        pointing: Law that derives nominal platform axes from terrestrial states.
        attitude: Stable callback returning proper float64 (N, 3, 3) rotations from
            platform to trajectory axes at the requested times. Supply exactly one
            of pointing and attitude.
        agility: Optional limits and motion model for command verification.
        jitter: Optional shared rotation errors in platform axes over validity.

    Raises:
        ValueError: Missing support, invalid frame, orientation selection, scan
            reference time or jitter coverage.
    """

    trajectory: Callable[[Float64Vector], CartesianStates]
    validity: TimeInterval
    frame: Frame
    pointing: Nadir | StareAt | AlongTrackScan | None
    attitude: AttitudeAt | None
    jitter: JitterHistory | None
    agility: PlatformAgility | None

    def __init__(
        self,
        trajectory: Callable[[Float64Vector], CartesianStates],
        *,
        validity: TimeInterval | None = None,
        frame: Frame | None = None,
        pointing: Nadir | StareAt | AlongTrackScan | None = None,
        attitude: AttitudeAt | None = None,
        jitter: JitterHistory | None = None,
        agility: PlatformAgility | None = None,
    ) -> None:
        if validity is None:
            validity = getattr(trajectory, "validity", None)
        if validity is None:
            raise ValueError("supply validity for a trajectory without time support")
        if frame is None:
            frame = getattr(trajectory, "frame", None)
        if frame not in ("ITRF", "GCRS", "TEME"):
            raise ValueError("supply a supported platform trajectory frame")
        if (attitude is None) == (pointing is None):
            raise ValueError("supply exactly one of attitude and pointing")
        if pointing is not None and not isinstance(pointing, (Nadir, StareAt, AlongTrackScan)):
            raise ValueError("unsupported pointing law")
        if isinstance(pointing, AlongTrackScan) and not validity.contains_time(
            pointing.reference_time_s
        ):
            raise ValueError("reference_time_s must lie in the platform validity interval")
        if jitter is not None and not jitter.validity.contains(validity):
            raise ValueError("jitter must cover platform validity")
        object.__setattr__(self, "trajectory", trajectory)
        object.__setattr__(self, "validity", validity)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "pointing", pointing)
        object.__setattr__(self, "attitude", attitude)
        object.__setattr__(self, "jitter", jitter)
        object.__setattr__(self, "agility", agility)

    def _states_at(self, times_s: Float64Vector) -> CartesianStates:
        states = self.trajectory(times_s.copy())
        if (
            states.epoch != self.validity.epoch
            or states.frame != self.frame
            or not np.array_equal(states.times_s, times_s)
        ):
            raise ValueError(
                "trajectory states must match the platform epoch, frame and query times"
            )
        if self.pointing is not None and self.frame != "ITRF":
            return transform_states(states, to_frame="ITRF", validity=self.validity)
        return states

    def optical_pose(self, mount: OpticalMount) -> OpticalPoseModel:
        """Apply a fixed optical mount to the realized platform motion.

        Args:
            mount: Pupil offset and optical orientation in platform axes.
        Returns:
            An ITRF pose on platform validity. Evaluation rejects inconsistent
            states, invalid rotations and undefined pointing with ValueError.
            Non-ITRF trajectories require Earth orientation coverage.
        """

        def compose(
            times_s: Float64Vector,
        ) -> tuple[FloatDenseMatrix[np.float64], FloatCube[np.float64]]:
            states = self._states_at(times_s)
            if self.pointing is not None:
                platform = platform_attitude(self.pointing, states, self._states_at)
            else:
                assert self.attitude is not None
                platform = self.attitude(times_s.copy())
                _validate_rotations(platform, (times_s.size, 3, 3))
            if self.jitter is not None:
                platform = platform @ self.jitter.evaluate(times_s)
            origin = states.positions_m + platform @ mount.offset_p_m
            rotation = platform @ mount.optical_to_platform
            if states.frame == "ITRF":
                return origin, rotation
            terrestrial = frame_rotations(
                times_s, validity=self.validity, from_frame=self.frame, to_frame="ITRF"
            )
            return np.einsum("nij,nj->ni", terrestrial, origin), terrestrial @ rotation

        return OpticalPoseModel(self.validity, compose)


def nadir_motion(pose_track: PoseTrack, interval: TimeInterval) -> tuple[float, float]:
    """Estimate pupil height and ground speed at the midpoint of a smooth passage.

    Args:
        pose_track: ITRF pupil poses. Only the origins determine the nadir trace.
        interval: Positive-duration interval within the pose validity at the same epoch.

    Returns:
        WGS84 ellipsoidal height in metres and nadir speed in m/s. Project the origins
        up to 0.05 s either side of the midpoint along the ellipsoid normals. Divide
        the chord between the zero-height points by the elapsed time. The estimate
        assumes negligible curvature and speed change over this short interval.

    Raises:
        ValueError: Invalid interval, unresolved time difference, or a sampled origin
            outside the supported geocentric radius range of 6e6 to 1e9 metres.
    """
    if pose_track.earth_frame != "ITRF" or not pose_track.validity.contains(interval):
        raise ValueError("nadir motion requires ITRF poses covering the interval")
    start, stop = interval.start_s, interval.stop_s
    mid = start / 2 + stop / 2
    before, after = max(start, mid - 0.05), min(stop, mid + 0.05)
    if not before < after:
        raise ValueError("nadir motion requires a resolvable positive time interval")
    positions = np.stack([pose_track.at(t)[0] for t in (before, mid, after)])
    radii = np.linalg.norm(positions, axis=1)
    if not np.all((6e6 <= radii) & (radii <= 1e9)):
        raise ValueError("pupil positions outside the supported geocentric radius range")
    llh = from_geocentric(positions)
    ground = to_geocentric(llh[::2, 0], llh[::2, 1], np.float64(0))
    speed = np.linalg.norm(ground[1] - ground[0]) / (after - before)
    return float(llh[1, 2]), float(speed)


def _optical_poses(
    pose_model: OpticalPoseModel, times_s: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    dates, inverse = np.unique(times_s, return_inverse=True)
    origins, rotations = pose_model.evaluate(dates)
    return origins[inverse], rotations[inverse]


def _validate_vectors(value: NDArray[np.float64], shape: tuple[int, ...], name: str) -> None:
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.float64
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} must be a finite float64 array of shape {shape}")


def _validate_rotations(rotations: NDArray[np.float64], shape: tuple[int, ...]) -> None:
    _validate_vectors(rotations, shape, "attitude rotations")
    if not np.allclose(
        rotations.swapaxes(-2, -1) @ rotations, np.eye(3, dtype=np.float64), atol=1e-10, rtol=0
    ) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-10, rtol=0):
        raise ValueError("attitude must be a proper rotation")
