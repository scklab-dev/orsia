"""Plan detector acquisitions from nominal ground sampling and dated poses."""

from math import isclose, isfinite
from typing import TYPE_CHECKING

from orsia_geometry.geolocation.pose import nadir_motion

from ..optics.filter_based import FilterBasedImager
from ..optics.slit import SlitOptics
from .scheduling import AcquisitionPlan, regular_frames

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from orsia_foundations.pose import PoseTrack
    from orsia_foundations.time import TimeInterval

    from ..camera.model import GenericCamera
    from ..optics.model import OpticalInstrument


def plan_scan(
    instrument: GenericCamera[OpticalInstrument],
    *,
    pose_track: PoseTrack,
    along_track_gsd_m: float,
    across_track_gsd_m: float | None = None,
    along_track_gap_m: float = 0.0,
    scan_interval: TimeInterval | None = None,
    pixels: Iterable[tuple[int, int]] | Callable[[int], Iterable[tuple[int, int]]] | None = None,
) -> AcquisitionPlan:
    """Plan one simultaneous exposure per frame at a constant nominal nadir cadence.

    Use the WGS84 nadir speed and pupil height at the scan midpoint. Pointing does
    not change the schedule. Actual ground spacing and coverage can vary with pose.

    Args:
        instrument: Single-detector camera. The nominal across-track axis follows
            columns for filter imagers and rows along the slit for slit spectrometers.
        pose_track: Smooth ITRF pupil track above the ellipsoid.
        along_track_gsd_m: Positive nominal distance between frame starts in metres.
        across_track_gsd_m: Positive centre pitch in metres at nadir. Omit to use
            the pitch projected onto the tangent plane to relative tolerance 1e-9.
        along_track_gap_m: Distance travelled without integration between frames,
            in metres from zero inclusive to the along-track pitch exclusive.
        scan_interval: Interval to acquire within the pose validity, at the same
            epoch. Defaults to the full validity. The first reset ends at its start.
        pixels: Distinct physical (row, column) pairs or a selection function of
            zero-based frame index, as in `regular_frames`. None reads all pixels.

    Returns:
        Plan at the pose epoch with an open shutter. The period is the along-track
        pitch divided by nadir speed. The exposure covers the pitch minus the gap
        at that speed. Only complete exposures contribute, possibly none.

    Raises:
        TypeError: Unsupported optical model or nonintegral pixel index.
        ValueError: Invalid interval, motion, distances, camera layout or pixel
            selection, incompatible pitch, or unrepresentable schedule.
    """
    interval = pose_track.validity if scan_interval is None else scan_interval
    exposure, period = scan_cadence(
        instrument,
        pose_track=pose_track,
        scan_interval=interval,
        along_track_gsd_m=along_track_gsd_m,
        across_track_gsd_m=across_track_gsd_m,
        along_track_gap_m=along_track_gap_m,
    )
    schedule = regular_frames(
        instrument.fpa.placement().detector,
        start_s=interval.start_s,
        stop_s=interval.stop_s,
        exposure_duration_s=exposure,
        frame_period_s=period,
        pixels=pixels,
    )
    return AcquisitionPlan(epoch=interval.epoch, detector=schedule)


def scan_cadence(
    instrument: GenericCamera[OpticalInstrument],
    *,
    pose_track: PoseTrack,
    along_track_gsd_m: float,
    across_track_gsd_m: float | None = None,
    along_track_gap_m: float = 0.0,
    scan_interval: TimeInterval | None = None,
) -> tuple[float, float]:
    """Set frame timing from nominal nadir distances without resolving pixels.

    Use the same camera, pose track, ground distances in metres, gap and
    optional UTC interval as `plan_scan`. Evaluate motion at the midpoint.

    Returns:
        Exposure duration and frame period in seconds for the frame mode.
    Raises:
        TypeError: Unsupported optical model.
        ValueError: Invalid interval, motion, distances or detector pitch.
    """
    if not (isfinite(along_track_gsd_m) and 0 <= along_track_gap_m < along_track_gsd_m):
        raise ValueError("require finite 0 <= along_track_gap_m < along_track_gsd_m")
    if across_track_gsd_m is not None and not (
        isfinite(across_track_gsd_m) and across_track_gsd_m > 0
    ):
        raise ValueError("across_track_gsd_m must be finite and positive")

    interval = pose_track.validity if scan_interval is None else scan_interval
    height_m, speed_m_s = nadir_motion(pose_track, interval)
    if height_m <= 0 or not (isfinite(speed_m_s) and speed_m_s > 0):
        raise ValueError("a scan requires positive height and finite positive nadir speed")

    detector = instrument.fpa.placement().detector
    optics = instrument.instrument
    if isinstance(optics, FilterBasedImager):
        pitch_m = detector.pitch_xy_m[0]
    elif isinstance(optics, SlitOptics):
        pitch_m = detector.pitch_xy_m[1] / abs(optics.magnification_xy[1])
    else:
        raise TypeError("plan_scan requires a filter imager or slit spectrometer")
    projected_m = height_m * pitch_m / instrument.entrance.focal_length_m
    if across_track_gsd_m is not None and not isclose(
        across_track_gsd_m, projected_m, rel_tol=1e-9
    ):
        raise ValueError(f"across_track_gsd_m must match the nadir pitch of {projected_m} m")

    return (along_track_gsd_m - along_track_gap_m) / speed_m_s, along_track_gsd_m / speed_m_s
