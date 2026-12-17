"""Apply the same observation objectives to candidate departures and orbit paths."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from orsia_geometry.geolocation.status import GeolocationStatus
from orsia_geometry.geolocation.target import GroundPoint
from orsia_geometry.geolocation.travel import ground_speeds
from orsia_geometry.scenes import continuous_scenes

from ..level1.formation import coverage_groups
from ..selection import SelectionRejection, SelectionRules
from .assessment import Assessment
from .planning import field_rays

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_geometry.remap.grids.affine import RasterGrid
    from orsia_geometry.scenes import Scene
    from orsia_geometry.sights import FootprintDiscretization

    from .assessment import ReadGeometry


@dataclass(frozen=True, slots=True)
class VisibilityRequest:
    """Require at least one sampled geometric hit.

    Attributes:
        point: WGS84 target.
    """

    point: GroundPoint


@dataclass(frozen=True, slots=True, eq=False)
class CoverageRequest:
    """Require a union of native views on a study grid.

    Attributes:
        grid: Independent projected metric grid.
        cells: Distinct zero-based row and column pairs.
        sampling: Angular and temporal footprint discretization.
        minimum_coverage: Inclusive fraction per cell.
    """

    grid: RasterGrid
    cells: tuple[tuple[int, int], ...]
    sampling: FootprintDiscretization
    minimum_coverage: float

    def __post_init__(self):
        if not self.cells or not 0 < self.minimum_coverage <= 1:
            raise ValueError("require cells and coverage in (0,1]")


@dataclass(frozen=True, slots=True)
class MeasurementRequest:
    """Require a measurement on a point or each requested product cell.

    Attributes:
        target: WGS84 point or zero-based swath cell addresses.
        rules: Selection including any sufficient subset of required labels.
    """

    target: GroundPoint | tuple[tuple[int, int], ...]
    rules: SelectionRules = SelectionRules()


@dataclass(frozen=True, slots=True)
class SiteRequest:
    """Required scan support at one WGS84 site.

    Attributes:
        site: Geodetic point.
        slowdown: Optional positive divisor of the instantaneous nadir speed.
        tolerance_m_s: Required absolute speed tolerance with slowdown.
        rules: Component selection for a registered product.
        coverage: Independent native coverage instead of a registered product.
        length_m: Continuous length in metres, or None for a square in samples.
        along_margin_pct: Inclusive longitudinal error as percent of scene length.
        across_margin_pct: Inclusive transverse error as percent of local width.
    """

    site: GroundPoint
    slowdown: float | None = None
    length_m: float | None = None
    along_margin_pct: float = 10
    across_margin_pct: float = 10

    tolerance_m_s: float | None = None
    rules: SelectionRules = SelectionRules()
    coverage: CoverageRequest | None = None

    def __post_init__(self):
        if self.coverage is not None and self.rules != SelectionRules():
            raise ValueError("native coverage has no product components")
        if (self.slowdown is None) != (self.tolerance_m_s is None) or (
            self.tolerance_m_s is not None and not 0 <= self.tolerance_m_s < float("inf")
        ):
            raise ValueError("require a finite nonnegative tolerance with slowdown")
        if (self.slowdown is not None and not 0 < self.slowdown < float("inf")) or (
            self.length_m is not None and not 0 < self.length_m < float("inf")
        ):
            raise ValueError("require positive finite slowdown and length")
        if not all(isfinite(x) and x >= 0 for x in (self.along_margin_pct, self.across_margin_pct)):
            raise ValueError("require finite nonnegative margins")


@dataclass(frozen=True, slots=True)
class SpeedProfile:
    """Simultaneous WGS84 speeds for a specific scan and slowdown.

    Attributes:
        rate_p_rad_s: At elapsed SI seconds, return angular velocity of the
            platform relative to ITRF, in platform axes (rad/s).
        times_s: Interior regime boundaries, extrema or samples of speed error.
        exhaustive: Model guarantees all extrema of absolute speed error.
        error_bound_m_s: Optional guaranteed upper bound over the complete scan.
    """

    rate_p_rad_s: Callable[[float], tuple[float, float, float]]
    times_s: tuple[float, ...] = ()
    exhaustive: bool = False
    error_bound_m_s: float | None = None

    def __post_init__(self):
        if self.error_bound_m_s is not None and not 0 <= self.error_bound_m_s < float("inf"):
            raise ValueError("invalid absolute speed error bound")


@dataclass(frozen=True, slots=True, eq=False)
class Decision:
    """Evidence for one objective before platform feasibility checks.

    Attributes:
        report: Read geometry or measurement assessment.
        status: Passed, failed or unverified.
        reason: First rejection or missing guarantee.
        read_ids: Admitted native reads in command order.
        scene: Best continuous scene if requested and found.
    """

    report: Assessment | ReadGeometry
    status: str
    reason: str | None = None
    read_ids: tuple[int, ...] = ()
    scene: Scene | None = None


def evaluate(scan, request, dem, speeds) -> Decision:
    """Test `request` against `scan` using terrain `dem` and optional `speeds`.

    Returns:
        Evidence independent of the transition into the scan.
    Raises:
        ValueError: Incompatible objective or speed model.
    """
    if isinstance(request, VisibilityRequest):
        report = scan.visibility(request.point, dem=dem)
        if report.read_ids:
            return Decision(report, "passed", read_ids=report.read_ids)
        return _failure(report, True)
    if isinstance(request, CoverageRequest):
        report, groups = _covered(scan, request, dem)
        if len(groups) == len(request.cells):
            return Decision(report, "passed", read_ids=report.read_ids)
        return _failure(report, False)
    if isinstance(request, MeasurementRequest):
        report = scan.assess(request.target, rules=request.rules, dem=dem)
        point = isinstance(request.target, GroundPoint)
        groups = _admitted(scan, report, request.rules, point)
        if groups and (point or len(groups) == len(request.target)):
            indices = {i for parts in groups.values() for part in parts for i in part}
            ids = tuple(r.read_id for r in report.contributions if r.index in indices)
            return Decision(report, "passed", read_ids=ids)
        return _failure(report, point)
    return _scene(scan, request, dem, speeds)


def _failure(report, point):
    if point:
        samples = [sample for r in report.contributions for sample in r.samples]
        if any(code == GeolocationStatus.INDETERMINATE for _, code, _ in samples):
            return Decision(report, "unverified", "missing geometry")
        if samples and not any(hit for _, _, hit in samples):
            return Decision(report, "unverified", "point visibility between samples unknown")
    elif any(area is None for r in report.contributions for _, area in r.cells):
        return Decision(report, "unverified", "missing geometry")
    if isinstance(report, Assessment):
        missing = dict.fromkeys(
            f"{c.label}: {c.status.name}"
            for m in report.measurements
            for c in m.components
            if c.status
        )
        if missing:
            return Decision(report, "failed", "; ".join(missing))
        return Decision(report, "failed", "no measurement satisfies selection and support")
    return Decision(report, "failed", "insufficient native coverage")


def _covered(scan, request, dem):
    report = scan.coverage(
        grid=request.grid, cells=request.cells, sampling=request.sampling, dem=dem
    )
    groups = {
        r * request.grid.shape[1] + c: [[]]
        for (r, c), fraction in report.fractions
        if fraction is not None and fraction >= request.minimum_coverage
    }
    for read in report.contributions:
        for (r, c), fraction in read.cells:
            key = r * request.grid.shape[1] + c
            if fraction and key in groups:
                groups[key][0].append(read.index)
    return report, groups


def _admitted(scan, report, rules, point):
    if isinstance(report.selection, SelectionRejection):
        return {}
    positions = {r.read_id: r.index for r in report.contributions}
    selected = {}
    for row in report.selection.rows:
        if not rules.required and not row.measurement.complete:
            continue
        if rules.required and row.component.label not in rules.required:
            continue
        group = [positions[i] for i in row.component.read_ids]
        parts = selected.setdefault(row.measurement_index, [])
        parts.extend(coverage_groups(scan.mounted.instrument, group))
    if point:
        return selected
    swath = scan.mounted.instrument.swath
    groups = {}
    for i, parts in selected.items():
        r, c = report.measurements[i].element
        cell = r * swath.grid.shape[1] + c
        if report.overlaps.common(cell, parts) >= swath.minimum_coverage:
            groups[cell] = parts
    return groups


def _scene(scan, request, dem, speeds):
    if request.coverage is not None:
        grid = request.coverage.grid
        report, groups = _covered(scan, request.coverage, dem)
    else:
        swath = scan.mounted.instrument.swath
        if swath is None:
            raise ValueError("supply native coverage for a scene without a swath")
        grid = swath.grid
        report = scan.assess(dem=dem, rules=request.rules)
        groups = _admitted(scan, report, request.rules, False)
    if not groups:
        return _failure(report, False)
    available = continuous_scenes(
        grid,
        report.overlaps,
        groups,
        request.site,
        request.length_m,
        along_margin_pct=request.along_margin_pct,
        across_margin_pct=request.across_margin_pct,
    )
    scene = min(available, key=lambda s: s.cost, default=None)
    if scene is None:
        failure = _failure(report, False)
        if failure.status == "unverified":
            return failure
        return Decision(report, "failed", "no continuous centred scene")
    if request.slowdown is not None:
        problem = _speed_error(scan, request, speeds)
        if problem:
            return Decision(report, *problem)
    ids = scan.plan.resolve().read_ids
    return Decision(
        report, "passed", read_ids=tuple(int(ids[i]) for i in scene.positions), scene=scene
    )


def _speed_error(scan, request, speeds):
    slowdown = request.slowdown
    profile = speeds(scan, slowdown) if speeds else None
    if profile is None:
        return "unverified", "missing speed model"
    span = scan.integrations
    ray_i = field_rays(scan.mounted.camera, scan.mode.reference_ray)[0]
    missing = False
    for t in (span.start_s, *profile.times_s, span.stop_s):
        if not span.contains_time(t):
            raise ValueError("speed sample outside integration span")
        measured = ground_speeds(
            scan.mounted.platform, scan.mounted.mount, ray_i, t, profile.rate_p_rad_s(t)
        )
        if measured is None:
            missing = True
            continue
        ray, nadir = measured
        if not all(isfinite(v) and v >= 0 for v in (ray, nadir)):
            raise ValueError("invalid ground speed")
        error = abs(ray - nadir / slowdown)
        if error > request.tolerance_m_s:
            return "failed", f"speed error {error} m/s at {t} s exceeds {request.tolerance_m_s}"
    if missing:
        return "unverified", "missing ray contact"
    if profile.error_bound_m_s is not None and profile.error_bound_m_s <= request.tolerance_m_s:
        return None
    return None if profile.exhaustive else ("unverified", "missing speed extrema")
