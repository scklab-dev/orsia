"""Relate scheduled native increments to point visibility and registered measurements."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from orsia_geometry.footprints import CellIntersections, CoverageStatus
from orsia_geometry.geolocation.detector import field_visibility
from orsia_geometry.geolocation.status import GeolocationStatus
from orsia_geometry.terrain import Wgs84Terrain

from ..level1.channels import resolve_channels
from ..level1.correction import forecast_inputs
from ..level1.formation import calibrate_support, form_rows, locate_support
from ..selection import PlannedComponent, PlannedMeasurement, select_components
from .reads import MeasurementStatus as Status
from .scheduling import _merged_windows

if TYPE_CHECKING:
    from orsia_foundations.image import PixelAddress

    from ..products import Channel
    from ..selection import ComponentSelection, SelectionRejection


@dataclass(frozen=True, slots=True)
class Contribution:
    """One scene read in the resolved schedule.

    Attributes:
        index: Position before any role or availability filter.
        read_id: Stable command identifier.
        pixel: Detector and native address.
        channel: Optical state.
        windows: Useful (start seconds, stop seconds, transmission) triples.
        pending: Read time after the assessment cutoff.
        samples: Point samples (seconds, projection status, inside an angular field).
        cells: Positive footprint fractions by requested cell, including pending
            footprints. Omitted cells have zero overlap. None denotes unknown geometry.
    """

    index: int
    read_id: int
    pixel: PixelAddress
    channel: Channel
    windows: tuple[tuple[float, float, float], ...]
    pending: bool
    samples: tuple[tuple[float, GeolocationStatus, bool], ...] = ()
    cells: tuple[tuple[tuple[int, int], float | None], ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class Assessment:
    """Geometric evidence and planned values for one request.

    Attributes:
        contributions: All scene reads in command order, including pending reads.
        measurements: Product order, before selection.
        selection: Result of applying the requested rules.
        overlaps: Retained metric contours and projection statuses for swath cells.
    """

    contributions: tuple[Contribution, ...]
    measurements: tuple[PlannedMeasurement, ...]
    selection: ComponentSelection | SelectionRejection
    overlaps: CellIntersections | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ReadGeometry:
    """Native evidence, independent of calibration and product formation.

    Attributes:
        contributions: Scene increments, in command order.
        overlaps: Native intersections for grid requests only.
        fractions: Cell and union fraction through the cutoff, None if unknown.
    """

    contributions: tuple[Contribution, ...]
    overlaps: CellIntersections | None = None
    fractions: tuple[tuple[tuple[int, int], float | None], ...] = ()

    @property
    def read_ids(self) -> tuple[int, ...]:
        """Reads with a point hit or positive area in at least one requested cell."""
        return tuple(
            r.read_id
            for r in self.contributions
            if not r.pending
            and (any(hit for _, _, hit in r.samples) or any(area for _, area in r.cells))
        )


def visibility(acquisition, target, cutoff, dem):
    """Test `target` on `dem` through `cutoff` seconds of `acquisition`.

    Returns:
        Scene reads with point hits at quadrature nodes.
    """
    t = acquisition.plan.resolve()
    nodes = np.polynomial.legendre.leggauss(
        acquisition.mounted.instrument.time_samples_per_exposure
    )[0]
    return ReadGeometry(
        tuple(
            replace(read, samples=_project(read, target, acquisition.pose, nodes, dem))
            for read in _scene(acquisition, t, cutoff)
        )
    )


def coverage(acquisition, grid, cells, sampling, cutoff, dem):
    """Clip `acquisition` footprints on `dem` with `sampling` to `grid` and `cells`.

    Returns:
        Per-read intersections and union fractions through `cutoff` seconds.
    Raises:
        ValueError: Invalid or repeated cell.
    """
    _validate_cells(grid, cells)
    t = acquisition.plan.resolve()
    scene = tuple(_scene(acquisition, t, cutoff))
    if not scene:
        return ReadGeometry((), None, tuple((rc, 0.0) for rc in sorted(cells)))
    _, footprints = locate_support(
        t,
        acquisition.channels,
        acquisition.pose,
        Wgs84Terrain("ellipsoid" if dem is None else dem),
        sampling,
    )
    overlap = CellIntersections(footprints, grid)
    positions = {r.index for r in scene}
    available = {r.index for r in scene if not r.pending}
    unknown = {i for i in positions if overlap.status[i] != CoverageStatus.COMPLETE}
    fractions = {i: [] for i in positions}
    unions = []
    for rc in sorted(cells):
        cell = rc[0] * grid.shape[1] + rc[1]
        areas = overlap.fractions(cell)
        for i in (areas.keys() & positions) | unknown:
            fractions[i].append((rc, areas.get(i)))
        known = overlap.common(cell, [sorted(areas.keys() & available)])
        unions.append((rc, None if known < 1 and unknown & available else known))
    return ReadGeometry(
        tuple(replace(r, cells=tuple(fractions[r.index])) for r in scene), overlap, tuple(unions)
    )


def assess(acquisition, geometry, cutoff, rules):
    """Evaluate `acquisition` on `geometry` through `cutoff` with selection `rules`.

    Returns:
        Calibrated component support, without simulating a scene or telemetry.
    Raises:
        ValueError: Incompatible calibration or onboard groups.
    """
    instrument = acquisition.mounted.instrument
    t = acquisition.plan.resolve()
    native = geometry is None
    if native:
        geometry = ReadGeometry(tuple(_scene(acquisition, t, cutoff)))
    if not geometry.contributions:
        return Assessment((), (), select_components((), rules=rules))
    camera = instrument.spectral_responses.camera or instrument.camera
    channels = (
        resolve_channels(instrument, camera, t)
        if camera is not instrument.camera
        else acquisition.channels
    )
    if channels != acquisition.channels:
        raise ValueError("calibrated geometry differs from the predicted optical states")
    statuses = (
        {r.index: _visibility(r) for r in geometry.contributions}
        if not native and geometry.overlaps is None
        else {}
    )
    axis = forecast_inputs(instrument, t, channels, statuses, cutoff)
    response = camera.acquisition(
        t, acquisition.pose, time_samples_per_exposure=instrument.time_samples_per_exposure
    )
    sensitivity, _, basis = calibrate_support(instrument, axis, response)
    cells = tuple(r * instrument.swath.grid.shape[1] + c for (r, c), _ in geometry.fractions)
    measures = []
    for element, start, closed, rows, common, ok in form_rows(
        instrument, axis, sensitivity, camera.instrument, basis, geometry.overlaps, cells
    ):
        components = []
        for row in rows:
            positions = sorted(j for i in row.weights for j in axis.samples[i].indices)
            ids = tuple(int(t.read_ids[j]) for j in positions)
            components.append(PlannedComponent(row.label, row.status, row.coverage, row.sigma, ids))
        measures.append(PlannedMeasurement(element, start, tuple(components), closed, common, ok))
    result = tuple(measures)
    return Assessment(
        geometry.contributions, result, select_components(result, rules=rules), geometry.overlaps
    )


def _scene(acquisition, t, cutoff):
    cal = acquisition.mounted.instrument.detector_calibration
    excluded = set(cal.dark_ids) | set(cal.reference_ids)
    windows = t.increment_windows()
    for i, channel in enumerate(acquisition.channels):
        if t.read_ids[i] not in excluded:
            weights = None if windows.transmittance is None else windows.transmittance[i]
            openings = tuple(_merged_windows(windows.bounds_s[i], weights))
            yield Contribution(
                i,
                int(t.read_ids[i]),
                t.pixels.at(i),
                channel,
                openings,
                bool(t.accumulation_bounds_s[i, 1] > cutoff),
            )


def _project(read, target, pose, nodes, dem):
    if read.pending or not read.windows:
        return ()
    segments = []
    for a, b, _ in read.windows:
        edges = (a, *(t for t in read.channel.time_knots_s if a < t < b), b)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            segments.append(lo + (hi - lo) / 2 * (1 + nodes))
    times = np.concatenate(segments)
    codes = field_visibility(
        np.radians(target.lat_deg),
        np.radians(target.lon_deg),
        times,
        pose_model=pose,
        fields=read.channel.fields,
        surface="ellipsoid" if dem is None else dem,
    )
    return tuple(
        (float(t), GeolocationStatus(code), bool(code == GeolocationStatus.OK))
        for t, code in zip(times, codes, strict=True)
    )


def _visibility(read):
    if read.pending:
        return Status.MISSING_READ
    if not read.windows:
        return Status.NO_OPENING
    if any(hit for _, _, hit in read.samples):
        return Status.VALID
    if any(code == GeolocationStatus.INDETERMINATE for _, code, _ in read.samples):
        return Status.INVALID_GEOMETRY
    return Status.NO_CONTRIBUTION


def _validate_cells(grid, target):
    rows, cols = grid.shape
    if len(set(target)) != len(target) or any(
        not (
            isinstance(r, (int, np.integer))
            and isinstance(c, (int, np.integer))
            and 0 <= r < rows
            and 0 <= c < cols
        )
        for r, c in target
    ):
        raise ValueError("require distinct cells within the grid")
