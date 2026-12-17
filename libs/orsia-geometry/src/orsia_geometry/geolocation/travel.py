"""Measure projected distances and date cumulative ground travel on WGS84."""

from bisect import bisect_left
from math import dist, isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from orsia_geometry.earth.ellipsoid import WGS84_SEMIAXES_M, intersect_ellipsoid
from orsia_geometry.earth.geodetic import from_geocentric
from orsia_geometry.frames import transform_states

from .pointing import nadir_velocity

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import FloatDenseMatrix
    from orsia_foundations.pose import PoseTrack, Vector3
    from orsia_foundations.time import TimeInterval

    from .pose import OpticalMount, Platform


# Resolve distances above the roundoff of Earth-centred float64 coordinates.
_DISTANCE_EPS_M = 1e-8


def ground_travel_clock(
    pose_track: PoseTrack, direction_i: Vector3, interval: TimeInterval
) -> Callable[[float], float]:
    """Find when a fixed optical direction reaches each ground travel distance.

    Args:
        pose_track: Smooth ITRF pupil poses above WGS84. Keep this track stable:
            the clock reuses it to refine arrivals between sampled times.
        direction_i: Float64 unit vector (3,) in optical axes towards the scene.
            The clock takes a copy and requires a hit throughout the interval.
        interval: Closed interval of finite positive duration within the track,
            in elapsed SI seconds from the same UTC epoch.

    Returns:
        A callable accepting a finite nonnegative distance in metres from the
        start. It returns the first arrival in elapsed seconds, the start for
        zero and positive infinity for an unreached distance. Travel includes
        resolved reversals. Samples within 10 nm of a target count as arrivals.

    Raises:
        ValueError: Invalid interval, pose, direction or intersection, or total
            travel at most 10 nm. Queries also reject invalid distances and
            invalid poses or intersections encountered during refinement.
    """
    if pose_track.earth_frame != "ITRF" or not pose_track.validity.contains(interval):
        raise ValueError("a scan requires ITRF poses covering the interval")
    if not 0 < interval.stop_s - interval.start_s < np.inf:
        raise ValueError("a scan requires a finite positive time interval")
    rays = _directions(direction_i)

    def point(t: float) -> Vector3:
        return _ground(pose_track, t, rays)[0]

    start, stop = interval.start_s, interval.stop_s
    times = [start]
    points = [point(start)]
    travel = [0.0]
    max_span = min(0.05, (stop - start) / 16)

    def append_segment(end: float, right: Vector3) -> None:
        begin, left = times[-1], points[-1]
        mid = begin + (end - begin) / 2
        chord = dist(left, right)
        excess = 0.0
        if begin < mid < end:
            middle = point(mid)
            excess = dist(left, middle) + dist(middle, right) - chord
            if end - begin > max_span or excess > max(_DISTANCE_EPS_M, 1e-10 * chord):
                append_segment(mid, middle)
                append_segment(end, right)
                return
        times.append(end)
        points.append(right)
        # Halving a smooth segment divides the leading arc-length error by four.
        # Without this correction, a scan ending exactly on a step loses a frame.
        travel.append(travel[-1] + (chord + 4 * excess / 3))

    append_segment(stop, point(stop))
    if travel[-1] <= _DISTANCE_EPS_M:
        raise ValueError("scan requires resolvable ground motion")

    def arrival(distance_m: float) -> float:
        if not isfinite(distance_m) or distance_m < 0:
            raise ValueError("ground distance must be finite and nonnegative")
        i = bisect_left(travel, distance_m - _DISTANCE_EPS_M)
        if i == len(travel):
            return np.inf
        if travel[i] <= distance_m + _DISTANCE_EPS_M:
            return times[i]
        left = points[i - 1]
        chord = dist(left, points[i])
        correction = travel[i] - travel[i - 1] - chord

        def residual(t: float) -> float:
            partial = dist(left, point(t))
            # The local arc correction is cubic in the distance from the left end.
            return travel[i - 1] + (partial + correction * (partial / chord) ** 3) - distance_m

        return brentq(residual, times[i - 1], times[i], xtol=1e-13)

    return arrival


def projected_separation_m(
    pose_track: PoseTrack, left_i: Vector3, right_i: Vector3, time_s: float
) -> float:
    """Measure the straight-line separation of two simultaneous WGS84 contacts.

    Args:
        pose_track: ITRF pupil poses above the WGS84 ellipsoid.
        left_i: First float64 unit vector (3,) in optical axes, borrowed for this call.
        right_i: Second float64 unit vector (3,) in the same axes, borrowed for this call.
        time_s: Elapsed SI seconds from the track's UTC epoch, within its validity.

    Returns:
        ITRF chord length in metres, zero for coincident contacts.

    Raises:
        ValueError: Invalid time, pose or direction, or either ray misses WGS84.
    """
    if pose_track.earth_frame != "ITRF" or not pose_track.validity.contains_time(time_s):
        raise ValueError("projected separation requires an ITRF pose covering the requested time")
    left, right = _ground(pose_track, time_s, _directions(left_i, right_i))
    return dist(left, right)


def ground_speeds(
    platform: Platform,
    mount: OpticalMount,
    direction_i: Vector3,
    time_s: float,
    rate_p_rad_s: tuple[float, float, float],
) -> tuple[float, float] | None:
    """Differentiate first contact and nadir position at elapsed `time_s`.

    Use a fixed optical `direction_i` with `mount` on `platform`. Supply the
    angular velocity `rate_p_rad_s` relative to ITRF in platform axes.

    Returns:
        Ray and nadir speeds in ITRF m/s, or None for a miss or grazing contact.
    Raises:
        ValueError: Invalid state, time, direction or angular velocity.
    """
    origin, rotation = platform.optical_pose(mount).at(time_s)
    direction = rotation @ _directions(direction_i)[0]
    hit, points = intersect_ellipsoid(origin[None, :], direction[None, :])
    if not hit[0]:
        return None
    normal = points[0] / np.square(WGS84_SEMIAXES_M)
    normal /= np.linalg.norm(normal)
    incidence = normal @ direction
    if abs(incidence) <= np.sqrt(np.finfo(np.float64).eps):
        return None
    states = platform.trajectory(np.array([time_s], dtype=np.float64))
    if states.frame != "ITRF":
        states = transform_states(states, to_frame="ITRF", validity=platform.validity)
    nadir = nadir_velocity(from_geocentric(states.positions_m), states.velocities_m_s)[0]
    omega = rotation @ mount.optical_to_platform.T @ np.array(rate_p_rad_s, dtype=np.float64)
    if not np.isfinite(omega).all():
        raise ValueError("nonfinite terrestrial angular rate")
    # At fixed slant range the contact moves as a rigid point. Solve for
    # range rate by requiring the resulting velocity to lie in the tangent plane.
    rigid = states.velocities_m_s[0] + np.cross(omega, points[0] - states.positions_m[0])
    velocity = rigid - direction * ((normal @ rigid) / incidence)
    return float(np.linalg.norm(velocity)), float(np.linalg.norm(nadir))


def _directions(*vectors: Vector3) -> FloatDenseMatrix[np.float64]:
    # intersect_ellipsoid checks finite unit length after rotation to ITRF.
    if any(v.shape != (3,) or v.dtype != np.float64 for v in vectors):
        raise ValueError("optical directions must be float64 vectors of shape (3,)")
    return np.stack(vectors)


def _ground(
    track: PoseTrack, t: float, rays: FloatDenseMatrix[np.float64]
) -> FloatDenseMatrix[np.float64]:
    origin, rotation = track.at(t)
    if np.linalg.norm(origin / WGS84_SEMIAXES_M) <= 1:
        raise ValueError("scan pupil must be above WGS84")
    hit, points = intersect_ellipsoid(np.broadcast_to(origin, rays.shape), rays @ rotation.T)
    if not hit.all():
        raise ValueError("scan rays must intersect WGS84")
    return points
