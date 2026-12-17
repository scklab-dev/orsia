"""Dated Cartesian states and geocentric frame transformations."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.time import TimeInterval, validate_times, validate_utc_epoch

if TYPE_CHECKING:
    from datetime import datetime

    from numpy.typing import NDArray
    from satkit import frame as SatKitFrame


type Frame = Literal["GCRS", "ITRF", "TEME"]


@dataclass(frozen=True, slots=True, eq=False)
class CartesianStates:
    """One frame and UTC epoch for a batch of already computed Cartesian states.

    The float64 arrays are read-only snapshots, with shapes (N,) for elapsed SI
    seconds and (N, 3) for positions in metres and coordinate velocities in m/s.
    No interpolation, time ordering or uniqueness is implied.
    """

    epoch: datetime
    frame: Frame
    times_s: NDArray[np.float64]
    positions_m: NDArray[np.float64]
    velocities_m_s: NDArray[np.float64]

    def __post_init__(self) -> None:
        validate_utc_epoch(self.epoch)
        _validate_frame(self.frame)
        validate_times(self.times_s)
        for name in ("times_s", "positions_m", "velocities_m_s"):
            value = getattr(self, name)
            if name != "times_s" and (
                not isinstance(value, np.ndarray)
                or value.dtype != np.float64
                or value.shape != (self.times_s.size, 3)
                or not np.isfinite(value).all()
            ):
                raise ValueError(
                    "positions and velocities must be finite float64 arrays of shape (N, 3)"
                )
            snapshot = value.copy()
            snapshot.flags.writeable = False
            object.__setattr__(self, name, snapshot)


def frame_rotations(
    times_s: NDArray[np.float64],
    *,
    validity: TimeInterval,
    from_frame: Frame = "GCRS",
    to_frame: Frame = "ITRF",
) -> NDArray[np.float64]:
    """Return source-to-target column-vector rotations (N, 3, 3) in query order.

    Times are elapsed SI seconds from `validity.epoch`. Identity and empty
    requests need no Earth orientation data. For other requests, check
    `orsia_geometry.orbital_data.eop_coverage` to avoid fallback values.

    Returns:
        Owned float64 source-to-target rotations of shape (N, 3, 3).
    Raises:
        ValueError: Invalid time support or frame.
    """
    validate_times(times_s, validity)
    _validate_frame(from_frame)
    _validate_frame(to_frame)
    if from_frame == to_frame or not times_s.size:
        return np.broadcast_to(np.eye(3, dtype=np.float64), (times_s.size, 3, 3)).copy()
    from satkit import duration, frametransform, time

    epoch = time.from_datetime(validity.epoch)
    instants = [epoch + duration(seconds=float(t)) for t in times_s]
    rotations = frametransform.rotation(
        _satkit_frame(from_frame), _satkit_frame(to_frame), instants
    )
    return np.stack([q.to_rotation_matrix() for q in rotations])


def transform_states(
    states: CartesianStates,
    *,
    to_frame: Frame,
    validity: TimeInterval,
) -> CartesianStates:
    """Transform geocentric positions and velocities at the state dates.

    Input times must lie in the declared validity. The transform includes the Earth-spin
    velocity term for transformations between ITRF and inertial frames. This is
    not a full time derivative of the rotation, and no shifted dates are sampled.

    Returns:
        Target-frame state snapshots in input order.
    Raises:
        ValueError: Incompatible state epoch, support or frame, or non-finite output.
    """
    if states.epoch != validity.epoch:
        raise ValueError("state and transformation validity must share the same epoch")
    validate_times(states.times_s, validity)
    _validate_frame(to_frame)
    if to_frame == states.frame or not states.times_s.size:
        return CartesianStates(
            states.epoch, to_frame, states.times_s, states.positions_m, states.velocities_m_s
        )
    from satkit import duration, frametransform, time

    epoch = time.from_datetime(states.epoch)
    source, target = _satkit_frame(states.frame), _satkit_frame(to_frame)
    position = np.empty_like(states.positions_m)
    velocity = np.empty_like(states.velocities_m_s)
    for i, t in enumerate(states.times_s):
        position[i], velocity[i] = frametransform.transform_state(
            source,
            target,
            epoch + duration(seconds=float(t)),
            states.positions_m[i],
            states.velocities_m_s[i],
        )
    return CartesianStates(states.epoch, to_frame, states.times_s, position, velocity)


def transform_rays(
    times_s: NDArray[np.float64],
    origins_m: NDArray[np.float64],
    directions: NDArray[np.float64],
    *,
    validity: TimeInterval,
    from_frame: Frame = "GCRS",
    to_frame: Frame = "ITRF",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Express existing dated rays in another Earth-centred frame.

    Each origin and unit direction receives the same dated column-vector rotation.
    Distinct flattened dates are evaluated internally, then the original leading
    axes, order and repetitions are restored. Ray coordinates need no velocity
    derivative or shifted auxiliary dates.

    Args:
        times_s: Finite elapsed SI seconds, exactly matching the ray leading axes (...).
        origins_m: Borrowed finite (...,3) source-frame x/y/z origins in metres.
        directions: Matching finite unit (...,3) source-frame directions, with
            absolute norm tolerance 1e-10. Inputs remain unchanged.
        validity: Closed accepted interval and reference epoch.
        from_frame: GCRS, ITRF or TEME source axes.
        to_frame: GCRS, ITRF or TEME destination axes.

    Returns:
        Independent owned writable float64 origins in metres and unit directions,
        both (...,3) in to_frame. Scalar and empty leading axes are preserved.
        Non-identity transformations use Earth orientation data.

    Raises:
        ValueError: Ray shapes, finite values, direction norms, epoch, frames or
            time support are invalid.
    """
    if (
        origins_m.ndim < 1
        or origins_m.shape[-1] != 3
        or directions.shape != origins_m.shape
        or times_s.shape != origins_m.shape[:-1]
        or not np.isfinite(origins_m).all()
        or not np.isfinite(directions).all()
        or not np.allclose(np.linalg.norm(directions, axis=-1), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError(
            "rays need matching finite (...,3) origins/unit directions and (...) times"
        )
    dates, inverse = np.unique(times_s.reshape(-1), return_inverse=True)
    rotations = frame_rotations(
        dates,
        validity=validity,
        from_frame=from_frame,
        to_frame=to_frame,
    )[inverse].reshape((*times_s.shape, 3, 3))
    return (
        np.einsum("...ij,...j->...i", rotations, origins_m),
        np.einsum("...ij,...j->...i", rotations, directions),
    )


def _validate_frame(frame: Frame) -> None:
    if frame not in ("GCRS", "ITRF", "TEME"):
        raise ValueError("supported frames are GCRS, ITRF and TEME")


def _satkit_frame(name: Frame) -> SatKitFrame:
    # Keep direct terrestrial geometry independent of SatKit.
    from satkit import frame

    return {"GCRS": frame.GCRF, "TEME": frame.TEME, "ITRF": frame.ITRF}[name]
