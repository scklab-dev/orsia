"""Select a feasible sequence of observations from a finite command set."""

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from orsia_foundations.time import TimeInterval
from orsia_geometry.geolocation.agility import check_platform

from .objectives import evaluate

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from orsia_geometry.earth.terrain import TerrainSurface
    from orsia_geometry.geolocation.agility import PlatformState
    from orsia_geometry.geolocation.pointing import AlongTrackScan, Nadir, StareAt
    from orsia_geometry.geolocation.pose import Platform
    from orsia_geometry.remap.grids.affine import RasterGrid
    from orsia_geometry.scenes import Scene

    from ..instruments.base import MountedInstrument
    from .forecast import AcquisitionMode, PredictedAcquisition
    from .objectives import (
        CoverageRequest,
        MeasurementRequest,
        SiteRequest,
        SpeedProfile,
        VisibilityRequest,
    )


@dataclass(frozen=True, slots=True)
class ScanCommand:
    """One permitted candidate on the common orbit.

    Attributes:
        mode: Complete detector command at the tested departure.
        pointing: Optional platform law replacing the nominal one.
        grid: Optional local scan grid for this departure and pointing.
    """

    mode: AcquisitionMode
    pointing: Nadir | StareAt | AlongTrackScan | None = None
    grid: RasterGrid | None = None


@dataclass(frozen=True, slots=True)
class SiteReport:
    """Best observation of the chosen sequence for one request.

    Attributes:
        scan: Retained prediction, absent for an unsatisfied site.
        scene: Bounds, local edges and signed offsets in metres.
        read_ids: Unique supporting reads in resolved command order.
        reason: Decision for an unsatisfied site, otherwise None.
    """

    scan: PredictedAcquisition | None
    scene: Scene | None
    read_ids: tuple[int, ...]
    reason: str | None = None

    @property
    def satisfied(self) -> bool:
        """Whether the chosen sequence contains an admitted observation."""
        return self.scan is not None

    @property
    def cost(self) -> float:
        """Normalized scene offsets, zero for other objectives."""
        return 0.0 if self.scene is None else self.scene.cost

    @property
    def along_error_m(self) -> float | None:
        """Signed longitudinal offset, if satisfied."""
        return None if self.scene is None else self.scene.along_error_m

    @property
    def across_error_m(self) -> float | None:
        """Signed transverse offset, if satisfied."""
        return None if self.scene is None else self.scene.across_error_m


@dataclass(frozen=True, slots=True)
class OrbitPlan:
    """Best complete sequence found on the explored commands.

    Attributes:
        scans: Accepted predictions in order of first integration.
        reports: One report per requested identifier.
        phases: Ordered platform laws including slews and idle time through orbit end.
        explored: Commands in stable order of nominal sequence start.
        status: Passed only if a complete path exists, including the idle case.
    """

    scans: tuple[PredictedAcquisition, ...]
    reports: Mapping[str, SiteReport]
    phases: tuple[tuple[TimeInterval, Platform], ...]
    explored: tuple[ScanCommand, ...]
    status: str


@dataclass(frozen=True, slots=True, kw_only=True)
class OrbitPlanner:
    """Compare supplied candidate scans on a common trajectory.

    Attributes:
        mounted: Common instrument and nominal return law at orbit end.
        initial_platform_state: Available state at orbit start.
        stop_s: Orbit end, elapsed SI seconds at the platform epoch.
        commands: Finite candidates in generation order.
        speeds: Stable model for each prediction and requested slowdown.
        dem: Optional terrain for point visibility and footprints.
    """

    mounted: MountedInstrument
    initial_platform_state: PlatformState
    stop_s: float
    commands: tuple[ScanCommand, ...]
    speeds: Callable[[PredictedAcquisition, float], SpeedProfile | None] | None = None
    dem: TerrainSurface | None = None

    def __post_init__(self):
        initial = self.initial_platform_state
        if not self.mounted.platform.validity.contains(
            TimeInterval(initial.epoch, initial.time_s, self.stop_s)
        ):
            raise ValueError("orbit outside platform validity")

    def plan_orbit(
        self,
        *,
        requests: Mapping[
            str, VisibilityRequest | CoverageRequest | MeasurementRequest | SiteRequest
        ],
    ) -> OrbitPlan:
        """Maximize distinct satisfied `requests`, then minimize normalized offsets.

        Returns:
            Best complete sequence among the supplied commands, or a failed or
            unverified plan if even the idle path cannot be established.
        Raises:
            ValueError: Incompatible commands or timing.
        """
        commands = tuple(sorted(self.commands, key=lambda c: c.mode.sequence.start_s))
        candidates = []
        reasons = dict.fromkeys(requests, "failed: no qualifying observation")
        for command in commands:
            (scan, admitted), failures = _evaluate(self, command, requests)
            if scan.integrations is not None and scan.integrations.stop_s <= self.stop_s:
                candidates.append((scan, admitted))
            for key, reason in failures.items():
                _diagnose(reasons, key, reason)
        candidates.sort(key=lambda pair: pair[0].integrations.start_s)
        best = None
        rank = None
        status = "failed"
        for scans, reports, end in _branches(
            self, candidates, self.initial_platform_state, reasons, {}
        ):
            if end.status != "passed":
                if end.status == "unverified":
                    status = "unverified"
                for key in reports:
                    _diagnose(reasons, key, f"{end.status}: orbit end: {end.reason}")
                continue
            for key in reports:
                reasons[key] = "excluded by sequence choice"
            score = (-len(reports), sum(r.cost for r in reports.values()))
            if rank is None or score < rank:
                rank = score
                best = scans, reports, end
        if best is None:
            scans, reports, phases = (), {}, ()
        else:
            scans, reports, end = best
            phases = tuple(p for scan in scans for p in scan.platform_check.phases) + end.phases
            status = "passed"
        results = {
            key: reports.get(key, SiteReport(None, None, (), reason))
            for key, reason in reasons.items()
        }
        return OrbitPlan(scans, MappingProxyType(results), phases, commands, status)


def _diagnose(reasons, key, reason):
    if reasons[key].startswith("failed"):
        reasons[key] = reason


def _reserve_pixels(scan, busy):
    # A delayed read constrains the next reset, not the next platform slew.
    start = scan.integrations.start_s
    pending = {pixel: end for pixel, end in busy.items() if end > start}
    for cycle in scan.plan.detector.cycles:
        pixel = cycle.pixel
        if pixel in busy and busy[pixel] > cycle.reset_end_s:
            return None
        # Cycles within a scan are already validated, but can be in any order.
        end = cycle.reads[-1].read_time_s
        if end > scan.integrations.stop_s:
            pending[pixel] = end
    return pending


def _branches(planner, candidates, state, reasons, busy):
    if not candidates:
        end = TimeInterval(state.epoch, planner.stop_s, planner.stop_s)
        yield (), {}, check_platform(planner.mounted.platform, state, end)
        return
    scan, admitted = candidates[0]
    rest = candidates[1:]
    yield from _branches(planner, rest, state, reasons, busy)
    pending = _reserve_pixels(scan, busy)
    if pending is None:
        return
    check = check_platform(scan.mounted.platform, state, scan.integrations)
    if check.status != "passed":
        for key in admitted:
            _diagnose(reasons, key, f"{check.status}: {check.reason}")
        return
    accepted = replace(scan, platform_check=check)
    for tail, reports, end in _branches(planner, rest, check.final_state, reasons, pending):
        updated = reports.copy()
        for key, report in admitted.items():
            if key not in updated or report.cost <= updated[key].cost:
                updated[key] = replace(report, scan=accepted)
        yield (accepted, *tail), updated, end


def _evaluate(planner, command, requests):
    mounted = planner.mounted
    if command.grid is not None:
        if mounted.instrument.swath is None:
            raise ValueError("a product grid override requires a swath")
        swath = replace(mounted.instrument.swath, grid=command.grid)
        mounted = replace(mounted, instrument=replace(mounted.instrument, swath=swath))
    if command.pointing is not None:
        if not command.mode.allow_pointing:
            raise ValueError("pointing adjustment forbidden")
        mounted = replace(
            mounted, platform=replace(mounted.platform, pointing=command.pointing, attitude=None)
        )
    scan = mounted.predict_acquisition(mode=command.mode, interval=command.mode.sequence)
    admitted = {}
    failures = {}
    for key, request in requests.items():
        result = evaluate(scan, request, planner.dem, planner.speeds)
        if result.status == "passed":
            admitted[key] = SiteReport(scan, result.scene, result.read_ids)
        else:
            failures[key] = f"{result.status}: {result.reason}"
    return (scan, admitted), failures
