"""Plan detector acquisitions from predicted optical motion over WGS84."""

from math import isfinite, ulp
from typing import TYPE_CHECKING

import numpy as np

from orsia_geometry.geolocation.travel import ground_travel_clock, projected_separation_m

from ..optics.filter_based import FilterBasedImager
from ..optics.slit import SlitOptics
from .scheduling import AcquisitionPlan, schedule_frames

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from orsia_foundations.arrays import FloatDenseMatrix
    from orsia_foundations.pose import PoseTrack
    from orsia_foundations.time import TimeInterval

    from ..camera.model import GenericCamera
    from ..optics.model import OpticalInstrument


def plan_scan(
    instrument: GenericCamera[OpticalInstrument],
    *,
    pose_track: PoseTrack,
    along_track_gsd_m: float | None = None,
    along_track_gap_m: float = 0.0,
    exposure_s: float | None = None,
    scan_interval: TimeInterval | None = None,
    reference_ray: tuple[float, float, float] | None = None,
    pixels: Iterable[tuple[int, int]] | Callable[[int], Iterable[tuple[int, int]]] | None = None,
) -> AcquisitionPlan:
    """Start each frame after the predicted central sight travels one ground step.

    Args:
        instrument: Camera with one or more detectors.
        reference_ray: Optical unit direction for explicit ground steps. Omit
            for the central sight of a single filter imager or slit spectrometer.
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
    if exposure_s is not None and (not 0 < exposure_s < np.inf or along_track_gap_m != 0):
        raise ValueError("fixed exposure_s must be finite and positive with zero along_track_gap_m")

    if reference_ray is not None and along_track_gsd_m is None:
        raise ValueError("a reference ray requires an explicit ground step")
    rays = field_rays(instrument, reference_ray)
    arrival = ground_travel_clock(pose_track, rays[0], interval)
    bounds = _scan_frames(
        pose_track, rays, interval, arrival, along_track_gsd_m, along_track_gap_m, exposure_s
    )
    detector = schedule_frames(instrument.fpa, bounds, pixels)
    return AcquisitionPlan(epoch=interval.epoch, detector=detector)


def field_rays(
    camera: GenericCamera[OpticalInstrument],
    reference_ray: tuple[float, float, float] | None = None,
) -> FloatDenseMatrix[np.float64]:
    """Locate the field in the objective focal plane.

    Returns:
        Explicit `reference_ray` alone, or the centre of `camera` and two
        rays half a transverse pitch either side.
    Raises:
        TypeError: The camera has no supported scan geometry.
        ValueError: Invalid reference direction or ambiguous detector.
    """
    if reference_ray is not None:
        ray = np.array([reference_ray], dtype=np.float64)
        if ray.shape != (1, 3) or not np.isclose(np.linalg.norm(ray), 1, rtol=1e-12, atol=0):
            raise ValueError("require an optical unit reference ray")
        return ray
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
            step = projected_separation_m(track, rays[1], rays[2], start)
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
