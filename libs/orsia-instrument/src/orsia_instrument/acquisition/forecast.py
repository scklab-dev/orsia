"""Predict a complete detector sequence and assess retained reads without radiance."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.time import TimeInterval
from orsia_geometry.geolocation.agility import check_platform
from orsia_geometry.geolocation.target import GroundPoint

from ..level1.channels import resolve_channels
from ..selection import SelectionRules
from .assessment import assess, coverage, visibility
from .planning import plan_scan
from .scheduling import AcquisitionPlan, DetectorSchedule, ShutterSchedule, regular_frames

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from orsia_geometry.earth.terrain import TerrainSurface
    from orsia_geometry.geolocation.agility import PlatformCheck, PlatformState
    from orsia_geometry.geolocation.pose import OpticalPoseModel, Platform
    from orsia_geometry.remap.grids.affine import RasterGrid
    from orsia_geometry.sights import FootprintDiscretization

    from ..instruments.base import MountedInstrument
    from ..products import Channel
    from .assessment import Assessment, ReadGeometry

_DEFAULT_RULES = SelectionRules()


@dataclass(frozen=True, slots=True, kw_only=True)
class AcquisitionMode:
    """Define a complete nominal command and permitted adjustments.

    Attributes:
        sequence: Closed time support at the platform epoch, positive duration.
        period_s: Fixed period in seconds. Omit for ground travel or a schedule.
        exposure_s: Integration in seconds. Required with a period.
        reference_ray: Optical unit direction for ground triggering or speed checks.
        along_track_gsd_m: Ground step in metres. Defaults to projected pitch.
        along_track_gap_m: End gap in metres for travel-based exposures.
        pixels: Fixed selection or deterministic law of original frame index.
        shutter: Openings in elapsed seconds at the sequence epoch.
        schedule: Explicit cycles instead of generated frames, including delayed reads.
        allow_start: Permit translating this sequence in a search.
        allow_pointing: Permit replacing the platform law in a search.
    """

    sequence: TimeInterval
    period_s: float | None = None
    exposure_s: float | None = None
    reference_ray: tuple[float, float, float] | None = None
    along_track_gsd_m: float | None = None
    along_track_gap_m: float = 0
    pixels: tuple[tuple[int, int], ...] | Callable[[int], Iterable[tuple[int, int]]] | None = None
    shutter: ShutterSchedule = ShutterSchedule()
    schedule: DetectorSchedule | None = None
    allow_start: bool = True
    allow_pointing: bool = True

    def __post_init__(self):
        if self.sequence is None or self.sequence.stop_s <= self.sequence.start_s:
            raise ValueError("require a positive sequence with an origin")
        if self.schedule is not None and (
            self.period_s is not None or self.exposure_s is not None or self.pixels is not None
        ):
            raise ValueError("explicit cycles replace generated frames")
        if self.period_s is not None or self.schedule is not None:
            if self.along_track_gsd_m is not None or self.along_track_gap_m != 0:
                raise ValueError("incompatible ground trigger")
        if self.period_s is not None and (
            self.exposure_s is None or not 0 < self.exposure_s <= self.period_s < np.inf
        ):
            raise ValueError("require 0 < exposure <= period")
        if self.pixels is not None and not callable(self.pixels):
            object.__setattr__(self, "pixels", tuple(self.pixels))


@dataclass(frozen=True, slots=True, eq=False)
class PredictedAcquisition:
    """Retain a nominal command for repeated evaluations.

    Attributes:
        mounted: Instrument on a jitter-free platform.
        mode: Complete sequence definition.
        pose: Nominal optical poses in ITRF.
        plan: Original identifiers and shutter for retained cycles.
        channels: Optical states in resolved order.
        integrations: Span from first reset end to last collection stop, or None.
        platform_check: Maneuver and tracking decision.
    """

    mounted: MountedInstrument
    mode: AcquisitionMode
    pose: OpticalPoseModel
    plan: AcquisitionPlan
    channels: tuple[Channel, ...]
    integrations: TimeInterval | None
    platform_check: PlatformCheck

    def _evaluation(self, through_s, realized):
        if through_s is not None and not isfinite(through_s):
            raise ValueError("require finite read cutoff")
        cutoff = np.inf if through_s is None else through_s
        if realized is None:
            return self, cutoff
        if self.integrations is not None and not realized.validity.contains(self.integrations):
            raise ValueError("realized platform must cover collection times")
        return replace(self, pose=realized.optical_pose(self.mounted.mount)), cutoff

    def visibility(
        self,
        target: GroundPoint,
        *,
        through_s: float | None = None,
        dem: TerrainSurface | None = None,
        realized: Platform | None = None,
    ) -> ReadGeometry:
        """Test `target` on `dem` (default ellipsoid) with nominal or `realized` motion.

        Returns:
            Read hits through inclusive elapsed `through_s` seconds, default all.
        Raises:
            ValueError: Invalid cutoff or motion support.
        """
        acquisition, cutoff = self._evaluation(through_s, realized)
        return visibility(acquisition, target, cutoff, dem)

    def coverage(
        self,
        *,
        grid: RasterGrid,
        cells: tuple[tuple[int, int], ...],
        sampling: FootprintDiscretization,
        through_s: float | None = None,
        dem: TerrainSurface | None = None,
        realized: Platform | None = None,
    ) -> ReadGeometry:
        """Project onto independent `grid` cells with footprint `sampling`.

        Use `dem` or the ellipsoid, and `realized` or nominal motion.
        Returns:
            Intersections for `cells` and unions through inclusive elapsed
            `through_s` seconds, default all.
        Raises:
            ValueError: Invalid cells, cutoff or motion support.
        """
        acquisition, cutoff = self._evaluation(through_s, realized)
        return coverage(acquisition, grid, cells, sampling, cutoff, dem)

    def assess(
        self,
        target: GroundPoint | tuple[tuple[int, int], ...] | None = None,
        *,
        through_s: float | None = None,
        dem: TerrainSurface | None = None,
        rules: SelectionRules = _DEFAULT_RULES,
        realized: Platform | None = None,
    ) -> Assessment:
        """Evaluate `target` point or product cells with selection `rules`.

        Omit `target` for the whole product. Use `dem` or the ellipsoid and
        `realized` or nominal motion without retiming.
        Returns:
            Component support through inclusive elapsed `through_s` seconds, default all.
        Raises:
            ValueError: Invalid support, cutoff, calibration or cell request.
        """
        acquisition, cutoff = self._evaluation(through_s, realized)
        swath = self.mounted.instrument.swath
        if target is None:
            if swath is None:
                return assess(acquisition, None, cutoff, rules)
            target = tuple(
                (r, c) for r in range(swath.grid.shape[0]) for c in range(swath.grid.shape[1])
            )
        if isinstance(target, GroundPoint):
            geometry = visibility(acquisition, target, cutoff, dem)
        else:
            if swath is None:
                raise ValueError("cell measurements require a swath; use coverage for native views")
            geometry = coverage(acquisition, swath.grid, target, swath.sampling, cutoff, dem)
        return assess(acquisition, geometry, cutoff, rules)


def predict_acquisition(
    mounted: MountedInstrument,
    mode: AcquisitionMode,
    interval: TimeInterval | None,
    initial: PlatformState | None,
) -> PredictedAcquisition:
    """Resolve `mode` on `mounted` before filtering by `interval` and checking `initial`.

    Returns:
        Prediction with an empty plan for a disjoint search (None interval).
    Raises:
        ValueError: Incompatible timing or detector addresses.
    """
    instrument = mounted.instrument
    mounted = replace(mounted, platform=replace(mounted.platform, jitter=None))
    seq = mode.sequence
    if not mounted.platform.validity.contains(seq) or (
        interval is not None and not seq.contains(interval)
    ):
        raise ValueError("require passage within sequence within platform support")
    pose = mounted.pose
    full = _schedule(instrument, pose, mode)
    cycles = tuple(
        c
        for c in full.cycles
        if interval is not None
        and interval.start_s <= c.reset_end_s
        and c.light_stop_s <= interval.stop_s
    )
    plan = AcquisitionPlan(
        epoch=seq.epoch, detector=DetectorSchedule(cycles=cycles), shutter=mode.shutter
    )
    channels = resolve_channels(instrument, instrument.camera, plan.resolve())
    span = (
        TimeInterval(
            seq.epoch, min(c.reset_end_s for c in cycles), max(c.light_stop_s for c in cycles)
        )
        if cycles
        else None
    )
    return PredictedAcquisition(
        mounted, mode, pose, plan, channels, span, check_platform(mounted.platform, initial, span)
    )


def _schedule(instrument, pose, mode):
    seq = mode.sequence
    if mode.schedule is not None:
        for c in mode.schedule.cycles:
            detector = instrument.fpa.placement(c.pixel.detector_id).detector
            if not seq.start_s <= c.reset_end_s <= c.light_stop_s <= seq.stop_s:
                raise ValueError("cycle outside detector or sequence")
            detector.validate_pixel(c.pixel.rc)
        return mode.schedule
    if mode.period_s is not None:
        return regular_frames(
            instrument.fpa,
            seq.start_s,
            seq.stop_s,
            mode.exposure_s,
            frame_period_s=mode.period_s,
            pixels=mode.pixels,
        )
    return plan_scan(
        instrument.camera,
        pose_track=pose,
        scan_interval=seq,
        reference_ray=mode.reference_ray,
        along_track_gsd_m=mode.along_track_gsd_m,
        along_track_gap_m=mode.along_track_gap_m,
        exposure_s=mode.exposure_s,
        pixels=mode.pixels,
    ).detector
