"""Compare a finite set of departures and platform laws without retiming a result."""

from dataclasses import dataclass, replace
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING, TypedDict, Unpack

from orsia_foundations.time import TimeInterval

from .forecast import predict_acquisition
from .objectives import evaluate
from .scheduling import DetectorSchedule

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_geometry.earth.terrain import TerrainSurface
    from orsia_geometry.geolocation.agility import PlatformState
    from orsia_geometry.geolocation.pointing import AlongTrackScan, Nadir, StareAt
    from orsia_geometry.scenes import Scene

    from ..instruments.base import MountedInstrument
    from .assessment import Assessment, ReadGeometry
    from .forecast import AcquisitionMode, PredictedAcquisition
    from .objectives import (
        CoverageRequest,
        MeasurementRequest,
        SiteRequest,
        SpeedProfile,
        VisibilityRequest,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Adjustments:
    """Permitted departures and pointing commands for a passage.

    Attributes:
        start: Closed departure window. Omission fixes the nominal start.
        platform_pointing: Laws in exploration order, or None for nominal motion.
    """

    start: TimeInterval | None = None
    platform_pointing: tuple[Nadir | StareAt | AlongTrackScan, ...] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    """One evaluated command.

    Attributes:
        acquisition: Prediction with the tested departure and pointing.
        report: Computable measurement evidence even for infeasible motion.
        reason: First rejection or missing guarantee, if any.
        read_ids: Reads satisfying the objective before motion checks.
        scene: Best continuous scene, if requested and found.
    """

    acquisition: PredictedAcquisition
    report: Assessment | ReadGeometry
    reason: str | None
    read_ids: tuple[int, ...]
    scene: Scene | None


@dataclass(frozen=True, slots=True)
class ObservationSearch:
    """Partition of the tested commands, in exploration order within each group.

    Attributes:
        solutions: Feasible commands satisfying all targets.
        rejected: Established violations.
        unverified: Inconclusive evidence.
        departures_s: Tested starts in elapsed SI seconds, excluding unsupported sequences.
    """

    solutions: tuple[Observation, ...]
    rejected: tuple[Observation, ...]
    unverified: tuple[Observation, ...]
    departures_s: tuple[float, ...]


class _Evaluation(TypedDict, total=False):
    speeds: Callable[[PredictedAcquisition, float], SpeedProfile | None] | None
    dem: TerrainSurface | None


_FIXED = Adjustments()


def find_observations(
    mounted: MountedInstrument,
    target: VisibilityRequest | CoverageRequest | MeasurementRequest | SiteRequest,
    *,
    mode: AcquisitionMode,
    interval: TimeInterval,
    initial_platform_state: PlatformState | None = None,
    allow: Adjustments = _FIXED,
    starts_s: tuple[float, ...] | None = None,
    **evaluation: Unpack[_Evaluation],
) -> ObservationSearch:
    """Compare departures in `starts_s` and laws in `allow` for `mounted`.

    Translate `mode` from its origin, intersect with `interval`, and assess
    `target` using the optional `dem` and `speeds` in `evaluation`. Each attempt
    uses the same `initial_platform_state`. Omitted starts use the nominal start.

    Returns:
        Partition by feasibility in ascending start and supplied law order.
    Raises:
        ValueError: Invalid epoch, forbidden change or invalid prediction.
    """
    starts = _departures(mode, allow, starts_s)
    if allow.platform_pointing is not None and not mode.allow_pointing:
        raise ValueError("pointing adjustment forbidden")
    laws = (None,) if allow.platform_pointing is None else allow.platform_pointing
    groups = {"passed": [], "failed": [], "unverified": []}
    explored = []
    for start in starts:
        shifted = shift_mode(mode, start)
        passage = shifted.sequence.intersection(interval)
        if not mounted.platform.validity.contains(shifted.sequence):
            continue
        explored.append(start)
        for law in laws:
            candidate = (
                mounted
                if law is None
                else replace(
                    mounted, platform=replace(mounted.platform, pointing=law, attitude=None)
                )
            )
            acquisition = predict_acquisition(candidate, shifted, passage, initial_platform_state)
            result = evaluate(acquisition, target, evaluation.get("dem"), evaluation.get("speeds"))
            check = acquisition.platform_check
            decision = check if check.status == "failed" or result.status == "passed" else result
            groups[decision.status].append(
                Observation(
                    acquisition, result.report, decision.reason, result.read_ids, result.scene
                )
            )
    return ObservationSearch(
        tuple(groups["passed"]),
        tuple(groups["failed"]),
        tuple(groups["unverified"]),
        tuple(explored),
    )


def shift_mode(mode: AcquisitionMode, start_s: float) -> AcquisitionMode:
    """Translate `mode` and all relative commands to elapsed `start_s`.

    Returns:
        Equivalent sequence with the original epoch and identifiers.
    Raises:
        ValueError: The mode prohibits translation or the timing is invalid.
    """
    seq = mode.sequence
    if start_s == seq.start_s:
        return mode
    if not mode.allow_start or not isfinite(start_s):
        raise ValueError("invalid or forbidden departure")
    delta = Decimal(str(start_s)) - Decimal(str(seq.start_s))

    def move(t):
        return float(Decimal(str(t)) + delta)

    shutter = mode.shutter
    if shutter.bounds_s is not None:
        bounds = shutter.bounds_s.copy()
        for i, row in enumerate(bounds):
            bounds[i] = [move(t) for t in row]
        shutter = replace(shutter, bounds_s=bounds)
    schedule = mode.schedule
    if schedule is not None:
        cycles = []
        for c in schedule.cycles:
            reads = tuple(replace(r, read_time_s=move(r.read_time_s)) for r in c.reads)
            cycles.append(
                replace(
                    c,
                    reads=reads,
                    reset_end_s=move(c.reset_end_s),
                    collection_stop_s=move(c.light_stop_s),
                )
            )
        schedule = DetectorSchedule(cycles=tuple(cycles))
    return replace(
        mode,
        sequence=TimeInterval(seq.epoch, start_s, move(seq.stop_s)),
        schedule=schedule,
        shutter=shutter,
    )


def _departures(mode, allow, starts):
    nominal = mode.sequence.start_s
    if starts is None:
        starts = (nominal,)
    if allow.start is not None and allow.start.epoch != mode.sequence.epoch:
        raise ValueError("departure epoch mismatch")
    if len(set(starts)) != len(starts) or not all(map(isfinite, starts)):
        raise ValueError("require distinct finite departures")
    for t in starts:
        permitted = t == nominal if allow.start is None else allow.start.contains_time(t)
        if not permitted:
            raise ValueError("departure outside permitted window")
    return sorted(starts)
