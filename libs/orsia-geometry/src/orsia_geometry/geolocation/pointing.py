"""Point platform axes in ITRF using the WGS84 nadir track of the platform origin."""

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from orsia_geometry.earth.ellipsoid import WGS84_FLATTENING, WGS84_SEMIMAJOR_AXIS_M
from orsia_geometry.earth.geodetic import from_geocentric, to_geocentric

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from orsia_foundations.arrays import Float64Vector, FloatCube, FloatDenseMatrix
    from orsia_foundations.pose import Vector3
    from orsia_geometry.frames import CartesianStates


@dataclass(frozen=True, slots=True)
class Nadir:
    """Point platform +Z down the local WGS84 ellipsoid normal."""


@dataclass(frozen=True, slots=True, eq=False)
class StareAt:
    """Point a fixed platform ray at a terrestrial position without testing visibility.

    The default ray starts at the platform origin and follows +Z. All vectors
    are read-only float64 snapshots of shape (3,).

    Attributes:
        site_itrf_m: ITRF (x, y, z) position in metres.
        origin_p_m: Ray origin in platform axes, in metres.
        direction_p: Unit ray direction in platform axes.
    """

    site_itrf_m: Vector3
    origin_p_m: Vector3 = field(kw_only=True, default_factory=lambda: np.zeros(3, dtype=np.float64))
    direction_p: Vector3 = field(
        kw_only=True, default_factory=lambda: np.array([0, 0, 1], dtype=np.float64)
    )

    def __post_init__(self) -> None:
        for name in ("site_itrf_m", "origin_p_m", "direction_p"):
            value = getattr(self, name)
            if value.shape != (3,) or value.dtype != np.float64 or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite float64 vector of shape (3,)")
            snapshot = value.copy()
            snapshot.flags.writeable = False
            object.__setattr__(self, name, snapshot)
        if not np.isclose(np.linalg.norm(self.direction_p), 1, atol=1e-10, rtol=0):
            raise ValueError("direction_p must be a unit ray")


@dataclass(frozen=True, slots=True)
class AlongTrackScan:
    """Point platform +Z at the WGS84 nadir point for a rescaled time.

    At time t, use the nadir point at r + speed_ratio * (t - r), where r is
    reference_time_s. Ground speed scales relative to the track at that rescaled time.

    Attributes:
        speed_ratio: Dimensionless track rate in [0, 1]. Zero holds the reference
            point fixed and one follows the current nadir.
        reference_time_s: Nadir crossing time in elapsed SI seconds from the pose
            epoch, within the closed pose validity interval.
    """

    speed_ratio: float
    reference_time_s: float

    def __post_init__(self) -> None:
        if not 0 <= self.speed_ratio <= 1:
            raise ValueError("speed_ratio must be in [0, 1]")
        if not isfinite(self.reference_time_s):
            raise ValueError("reference_time_s must be finite")


def platform_attitude(
    law: Nadir | StareAt | AlongTrackScan,
    states: CartesianStates,
    trajectory_itrf: Callable[[Float64Vector], CartesianStates],
) -> FloatCube[np.float64]:
    """Construct platform-to-ITRF rotations for a batch of terrestrial states.

    Args:
        law: Target selection. Align the projected platform +X with the projected
            nadir velocity in the plane normal to the platform-to-target vector.
        states: Platform ITRF states at the exposure times, in query order.
        trajectory_itrf: Same trajectory evaluated at auxiliary scan times.

    Returns:
        Owned float64 (N, 3, 3) rotations with the platform axes as columns.

    Raises:
        ValueError: Unsupported position or undefined pointing or track direction.
    """
    llh = _platform_coordinates(states.positions_m)
    along = nadir_velocity(llh, states.velocities_m_s)
    if isinstance(law, StareAt):
        target = law.site_itrf_m
    else:
        if isinstance(law, AlongTrackScan) and law.speed_ratio != 1:
            r = law.reference_time_s
            dates = r + law.speed_ratio * (states.times_s - r)
            if not np.array_equal(dates, states.times_s):
                llh = _platform_coordinates(trajectory_itrf(dates).positions_m)
        target = to_geocentric(llh[:, 0], llh[:, 1], np.float64(0))
    delta = target - states.positions_m
    z = _unit(delta, states.positions_m, "target direction")
    y = _unit(np.cross(z, along), states.velocities_m_s, "projected nadir velocity")
    axes = np.stack((np.cross(y, z), y, z), axis=-1)
    if isinstance(law, StareAt):
        return axes @ _target_axes(law, np.linalg.norm(delta, axis=1))
    return axes


def _target_axes(law: StareAt, distance: Float64Vector) -> FloatCube[np.float64]:
    # Intersect the mounted ray with the sphere of possible target positions
    # in platform axes. Starting inside gives a unique forward intersection.
    offset = law.origin_p_m
    if np.any(distance <= np.linalg.norm(offset)):
        raise ValueError("site distance must exceed the pupil offset")
    ray = law.direction_p / np.linalg.norm(law.direction_p)
    lateral = offset - (offset @ ray) * ray
    depth = np.sqrt(distance**2 - lateral @ lateral)
    z = (lateral + depth[:, None] * ray) / distance[:, None]
    y = _unit(np.cross(z, np.array([1, 0, 0], dtype=np.float64)), z, "projected platform X")
    return np.stack((np.cross(y, z), y, z), axis=1)


def _platform_coordinates(positions: FloatDenseMatrix[np.float64]) -> NDArray[np.float64]:
    radii = np.linalg.norm(positions, axis=1)
    if not np.all((6e6 <= radii) & (radii <= 1e9)):
        raise ValueError("platform positions outside the supported geocentric radius range")
    llh = from_geocentric(positions)
    if np.any(llh[:, 2] <= 0):
        raise ValueError("pointing requires a platform above the WGS84 ellipsoid")
    return llh


def nadir_velocity(
    llh: NDArray[np.float64], velocity: FloatDenseMatrix[np.float64]
) -> NDArray[np.float64]:
    """Project ITRF `velocity` onto WGS84 at geodetic `llh` (rad, rad, m).

    Returns:
        Owned float64 (N,3) ITRF nadir velocities in m/s in input order.
    """
    # The platform and its footpoint share angular rates. Scale the east and
    # north components separately because the two curvature radii differ.
    lat, lon, height = llh.T
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    north = np.column_stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))
    e2 = WGS84_FLATTENING * (2 - WGS84_FLATTENING)
    w = 1 - e2 * np.sin(lat) ** 2
    prime = WGS84_SEMIMAJOR_AXIS_M / np.sqrt(w)
    meridian = prime * (1 - e2) / w
    ve = np.sum(velocity * east, axis=1) * prime / (prime + height)
    vn = np.sum(velocity * north, axis=1) * meridian / (meridian + height)
    return ve[:, None] * east + vn[:, None] * north


def _unit(
    vectors: NDArray[np.float64], source: NDArray[np.float64], name: str
) -> NDArray[np.float64]:
    # Do not amplify roundoff from subtraction or projection into an arbitrary axis.
    resolution = 16 * np.finfo(np.float64).eps * np.linalg.norm(source, axis=1, keepdims=True)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > resolution)):
        raise ValueError(f"undefined {name} for platform pointing")
    return vectors / norm
