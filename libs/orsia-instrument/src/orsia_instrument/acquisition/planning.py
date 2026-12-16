"""Plan detector acquisitions from predicted optical motion over WGS84."""

from bisect import bisect_left
from math import dist, isfinite, ulp
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from orsia_geometry.earth.ellipsoid import WGS84_SEMIAXES_M, intersect_ellipsoid

from ..optics.filter_based import FilterBasedImager
from ..optics.slit import SlitOptics
from .scheduling import AcquisitionPlan, schedule_frames

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from orsia_foundations.arrays import FloatDenseMatrix
    from orsia_foundations.pose import PoseTrack, Vector3
    from orsia_foundations.time import TimeInterval

    from ..camera.model import GenericCamera
    from ..optics.model import OpticalInstrument


# Resolve distances above the roundoff of Earth-centred float64 coordinates.
_DISTANCE_EPS_M = 1e-8


def plan_scan(
    instrument: GenericCamera[OpticalInstrument],
    *,
    pose_track: PoseTrack,
    along_track_gsd_m: float | None = None,
    along_track_gap_m: float = 0.0,
    exposure_s: float | None = None,
    scan_interval: TimeInterval | None = None,
    pixels: Iterable[tuple[int, int]] | Callable[[int], Iterable[tuple[int, int]]] | None = None,
) -> AcquisitionPlan:
    """Start each frame after the predicted central sight travels one ground step.

    Args:
        instrument: Single-detector filter imager or slit spectrometer.
        pose_track: Smooth predicted optical poses in ITRF above WGS84. The
            central sight must intersect the ellipsoid throughout the scan.
        along_track_gsd_m: Positive distance between starts in metres. Defaults
            to one projected column pitch or slit row pitch at each start.
        along_track_gap_m: Distance without integration in metres, from zero
            inclusive to the current step exclusive. Use zero with fixed exposure.
        exposure_s: Positive fixed integration in seconds. By default integrate
            until the sight has travelled the step minus the gap.
        scan_interval: Positive interval within the pose validity at its UTC
            epoch. Defaults to the full validity. Its start is the first reset.
        pixels: Distinct physical (row, column) pairs or a selection function of
            zero-based frame index, as in `regular_frames`. None reads all pixels.

    Returns:
        Open-shutter plan containing only complete exposures, possibly none.
        Travel sums curvature-corrected ITRF chords, including travel after a reversal.

    Raises:
        TypeError: Unsupported optical model or nonintegral pixel index.
        ValueError: Invalid interval, ground motion, distances, camera layout,
            pixels or timing, including overlap with the next frame start.
    """
    interval = pose_track.validity if scan_interval is None else scan_interval
    if pose_track.earth_frame != "ITRF" or not pose_track.validity.contains(interval):
        raise ValueError("a scan requires ITRF poses covering the interval")
    if not 0 < interval.stop_s - interval.start_s < np.inf:
        raise ValueError("a scan requires a finite positive time interval")
    if exposure_s is not None and (not 0 < exposure_s < np.inf or along_track_gap_m != 0):
        raise ValueError("fixed exposure_s must be finite and positive with zero along_track_gap_m")

    rays = _field_rays(instrument)
    travel = _travel_clock(pose_track, rays[:1], interval)
    bounds = _scan_frames(
        pose_track, rays, interval, travel, along_track_gsd_m, along_track_gap_m, exposure_s
    )
    detector = schedule_frames(instrument.fpa.placement().detector, bounds, pixels)
    return AcquisitionPlan(epoch=interval.epoch, detector=detector)


def _field_rays(camera: GenericCamera[OpticalInstrument]) -> FloatDenseMatrix[np.float64]:
    """Locate the field in the objective focal plane.

    Returns:
        Centre ray and two rays half a transverse pitch either side.
    Raises:
        TypeError: The camera has no supported scan geometry.
    """
    placement = camera.fpa.placement()
    dx, dy = placement.detector.pitch_xy_m
    optics = camera.instrument
    if isinstance(optics, FilterBasedImager):
        rows, cols = placement.detector.shape_rc
        x0, y0 = placement.origin_xy_m
        x, y = x0 + (cols - 1) * dx / 2, y0 + (rows - 1) * dy / 2
        hx, hy = dx / 2, 0.0
    elif isinstance(optics, SlitOptics):
        x = sum(optics.slit_x_bounds_m) / 2
        y = sum(optics.slit_y_bounds_m) / 2
        hx, hy = 0.0, dy / (2 * abs(optics.magnification_xy[1]))
    else:
        raise TypeError("plan_scan requires a filter imager or slit spectrometer")
    f = camera.entrance.focal_length_m
    rays = np.array([(x, y, f), (x - hx, y - hy, f), (x + hx, y + hy, f)], dtype=np.float64)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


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


def _travel_clock(
    track: PoseTrack, centre: FloatDenseMatrix[np.float64], interval: TimeInterval
) -> Callable[[float], float]:
    """Bracket first arrivals on an adaptive polyline, then solve within one chord.

    Returns:
        First arrival time in seconds for a distance in metres, infinity if unreached.
    Raises:
        ValueError: The trace has no resolvable ground motion.
    """

    def point(t: float) -> Vector3:
        return _ground(track, t, centre)[0]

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

    def arrival(target: float) -> float:
        i = bisect_left(travel, target - _DISTANCE_EPS_M)
        if i == len(travel):
            return np.inf
        if travel[i] <= target + _DISTANCE_EPS_M:
            return times[i]
        left = points[i - 1]
        chord = dist(left, points[i])
        correction = travel[i] - travel[i - 1] - chord

        def residual(t: float) -> float:
            partial = dist(left, point(t))
            # The local arc correction is cubic in the distance from the left end.
            return travel[i - 1] + (partial + correction * (partial / chord) ** 3) - target

        return brentq(residual, times[i - 1], times[i], xtol=1e-13)

    return arrival


def _scan_frames(
    track: PoseTrack,
    rays: FloatDenseMatrix[np.float64],
    interval: TimeInterval,
    arrival: Callable[[float], float],
    step_m: float | None,
    gap_m: float,
    exposure_s: float | None,
) -> Iterator[tuple[float, float]]:
    start = interval.start_s
    travelled = 0.0
    while start < interval.stop_s:
        step = step_m
        if step is None:
            left, right = _ground(track, start, rays[1:])
            step = dist(left, right)
        if not (isfinite(step) and 0 <= gap_m < step):
            raise ValueError("require finite 0 <= along_track_gap_m < along_track_gsd_m")
        travelled += step
        following = arrival(travelled)
        if following <= start:
            raise ValueError("ground step is too small to resolve frame starts")
        if exposure_s is None:
            read = following if not gap_m else arrival(travelled - gap_m)
        else:
            read = start + exposure_s
            limit = min(following, interval.stop_s)
            if abs(read - limit) <= max(1e-13, 4 * ulp(limit)):
                read = limit
            if read > following:
                raise ValueError("fixed exposure would overlap the next frame start")
        if read > interval.stop_s:
            break
        yield start, read
        start = following
