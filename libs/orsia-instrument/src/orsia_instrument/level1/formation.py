"""Associate, calibrate and reconstruct native samples on the instrument support."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import lil_array

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.time import TimeInterval
from orsia_geometry.footprints import CellIntersections, CoverageStatus
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_geometry.sights import locate_centers, locate_footprints

from ..acquisition.read_charge import _coefficient_vector
from ..acquisition.reads import MeasurementStatus as Status
from ..acquisition.scheduling import _increment_starts
from ..products import L1B, EffectiveResponse, Measurement, RadianceComponent
from .channels import Viewing, resolve_channels

if TYPE_CHECKING:
    from ..acquisition.scheduling import ReadSchedule
    from ..products import Channel


@dataclass(frozen=True, slots=True)
class SampleSupport:
    """Input to formation without a signal or a noise model.

    Attributes:
        channel: Optical coordinates shared by the sample.
        indices: Native positions in the resolved schedule.
        status: Availability before spectral calibration.
        role: Scene, dark or reference.
        divisor: Relative weighted exposure in seconds for rate samples, else one.
    """

    channel: Channel
    indices: tuple[int, ...]
    status: Status
    role: str
    divisor: float


@dataclass(frozen=True, slots=True, eq=False)
class FormationInputs:
    """Sample support in downlink order.

    Attributes:
        timing: Borrowed native schedule.
        samples: Optical states and availability after downlink grouping.
        through_s: Inclusive read watermark in elapsed seconds.
    """

    timing: ReadSchedule
    samples: tuple[SampleSupport, ...]
    through_s: float


@dataclass(frozen=True, slots=True)
class Row:
    """Signed L1A weights and admission status for one L1B component."""

    label: str
    weights: dict[int, float]
    status: Status = Status.VALID
    coverage: float | None = None
    sigma: float | None = None


class _Flat:
    def spectrum(self, ray, t_s, lambda_nm):
        return np.ones_like(lambda_nm)


def form_product(instrument, l1a, navigation) -> L1B:
    """Apply `instrument` rules to `l1a`, using reconstructed `navigation`.

    Returns:
        Radiances and a stand-alone optical response with identical signed processing.
    Raises:
        ValueError: Incompatible configuration, calibration, support or missing navigation.
    """
    t = l1a.timing
    spectral = instrument.spectral_responses
    camera = spectral.camera or instrument.camera
    channels = _restart_channels(instrument, l1a, camera)
    swath = instrument.swath
    centers, footprints = locate_support(
        t, channels, navigation, instrument.surface, None if swath is None else swath.sampling
    )
    pose = navigation if navigation is not None else _local_pose(t)
    acquisition = camera.acquisition(
        t,
        pose,
        time_samples_per_exposure=instrument.time_samples_per_exposure,
    )
    axis = FormationInputs(
        t,
        tuple(
            SampleSupport(s.channel, s.indices, s.status, s.role, s.divisor) for s in l1a.samples
        ),
        l1a.through_s,
    )
    sensitivity, projection, basis = calibrate_support(instrument, axis, acquisition)
    rows = []
    measurements = []
    overlaps = None if footprints is None else CellIntersections(footprints, swath.grid)
    for element, start, closed, formed, common, ok in form_rows(
        instrument, axis, sensitivity, camera.instrument, basis, overlaps
    ):
        rows.extend(formed)
        components = tuple(_component(row, l1a.samples) for row in formed)
        measurements.append(Measurement(element, start, components, closed, common, ok))
    weights = _matrix(rows, len(l1a.samples))
    unit = "W m^-2 sr^-1" + (
        " (m^-1)^-1" if basis is not None else "" if instrument.modulated else " nm^-1"
    )
    response = EffectiveResponse(
        acquisition,
        weights @ projection,
        channels,
        centers,
        footprints,
        None if swath is None else swath.grid,
        None if basis is None else instrument.reconstruction.resolution_m_inv,
        unit,
    )
    errors = l1a.errors.project(weights)
    if instrument.modulated and basis is None and spectral.scale_errors is not None:
        derivative = _scale_derivative(spectral.scales, l1a.samples, rows)
        errors = errors.include(spectral.scale_errors.project(derivative))
    result = L1B(tuple(measurements), unit, response, errors)
    if spectral.errors is not None:
        result = replace(result, errors=result.errors.include(spectral.errors(result)))
    return result


def _restart_channels(instrument, l1a, camera):
    t = l1a.timing
    if instrument.configuration != l1a.configuration or l1a.unit != (
        "e-/s" if instrument.modulated else "e-"
    ):
        raise ValueError("incompatible L1A configuration")
    if not len(t.read_ids):
        raise ValueError("cannot form a measurement without scheduled reads")
    channels = resolve_channels(instrument, camera, t)
    indices = [i for sample in l1a.samples for i in sample.indices]
    if sorted(indices) != list(range(len(channels))) or any(not s.indices for s in l1a.samples):
        raise ValueError("L1A samples do not partition the scheduled reads")
    if any(channels[i] != s.channel for s in l1a.samples for i in s.indices):
        raise ValueError("changed geometry or optical state requires L1A reprocessing")
    return channels


def _scale_derivative(scales, samples, rows):
    # Each admitted term is proportional to 1/K, including signed port pairs.
    columns = {band: i for i, band in enumerate(scales)}
    derivative = lil_array((len(rows), len(columns)), dtype=np.float64)
    for j, row in enumerate(rows):
        if not row.weights:
            continue
        band = samples[next(iter(row.weights))].channel.band
        value = sum(weight * samples[i].signal for i, weight in row.weights.items())
        # Retain exact zeros: zero derivative and absent response differ.
        derivative.rows[j] = [columns[band]]
        derivative.data[j] = [-value / scales[band]]
    return derivative.tocsr()


def _local_pose(t):
    interval = TimeInterval(
        t.epoch, t.accumulation_bounds_s[:, 0].min(), t.accumulation_bounds_s[:, 1].max()
    )

    def identity(times):
        return np.zeros((len(times), 3), dtype=np.float64), np.tile(
            np.eye(3, dtype=np.float64), (len(times), 1, 1)
        )

    return OpticalPoseModel(interval, identity)


def locate_support(t, channels, navigation, surface, sampling):
    """Project `channels` on `surface` with `navigation` and incremental timing `t`.

    Returns:
        Centres and optional footprints at `sampling` resolution in read order.
    Raises:
        ValueError: A swath lacks navigation.
    """
    if navigation is None:
        if sampling is not None:
            raise ValueError("a swath requires reconstructed navigation")
        return None, None
    fields = defaultdict(list)
    starts = _increment_starts(t)
    for i, ch in enumerate(channels):
        p = t.pixels.at(i)
        fields[p.detector, p.row, p.col].append((starts[i], ch))
    for entries in fields.values():
        entries.sort(key=lambda item: item[0])
    viewing = Viewing(fields)
    windows = t.increment_windows()
    bounds = windows.bounds_s
    lengths = bounds[:, :, 1] - bounds[:, :, 0]
    if windows.transmittance is not None:
        lengths *= windows.transmittance
    times = (starts + t.accumulation_bounds_s[:, 1]) / 2
    np.divide(
        (bounds.mean(axis=2) * lengths).sum(axis=1),
        lengths.sum(axis=1),
        out=times,
        where=lengths.sum(axis=1) > 0,
    )
    centers = locate_centers(t.pixels, times, viewing, navigation, surface, epoch_utc=t.epoch)
    if sampling is None:
        return centers, None
    return centers, locate_footprints(
        t.pixels, windows, viewing, navigation, surface, sampling, epoch_utc=t.epoch
    )


def planned_coverage(instrument, timing, navigation):
    """Project `instrument` bands for `timing` and predicted `navigation`.

    Returns:
        Common area fractions in grid order.
    """
    channels = resolve_channels(instrument, instrument.camera, timing)
    grid = instrument.swath.grid
    _, footprints = locate_support(
        timing, channels, navigation, instrument.surface, instrument.swath.sampling
    )
    overlaps = CellIntersections(footprints, grid)
    result = np.zeros(prod(grid.shape), dtype=np.float64)
    cal = instrument.detector_calibration
    excluded = set(cal.dark_ids) | set(cal.reference_ids)
    for cell in range(result.size):
        by_band = {band: [] for band in instrument.bands}
        for i in overlaps.fractions(cell):
            if timing.read_ids[i] not in excluded:
                by_band[channels[i].band].append(i)
        result[cell] = overlaps.common(cell, list(by_band.values()))
    return result.reshape(grid.shape)


def _increments(axis):
    t = axis.timing
    w = lil_array((len(axis.samples), len(t.read_ids)), dtype=np.float64)
    for row, s in enumerate(axis.samples):
        for i in s.indices:
            w[row, i] = 1.0
            if t._previous_read[i] >= 0:
                w[row, t._previous_read[i]] = -1.0
    return w.tocsr()


def _calibrate(axis, acquisition, increments, spectral, instrument):
    flat = increments @ acquisition.charge(_Flat()).electrons
    if instrument.modulated:
        scale = np.array(
            [(spectral.scales or {}).get(s.channel.band, np.nan) for s in axis.samples],
            dtype=np.float64,
        )
        divisor = np.array([s.divisor for s in axis.samples], dtype=np.float64)
        scale[~np.isfinite(flat)] = np.nan
        if instrument.reconstruction is not None:
            scale[np.isfinite(flat)] = 1.0
        factor = np.divide(1.0, divisor, out=np.zeros_like(divisor), where=divisor > 0)
    else:
        scale = flat.copy()
        if spectral.sensitivity is not None:
            law = _coefficient_vector(axis.timing, spectral.sensitivity)
            law[law <= 0] = np.nan
            scale = np.array([law[list(s.indices)].sum() for s in axis.samples], dtype=np.float64)
        scale[~(flat > 0)] = np.nan
        factor = np.divide(scale, flat, out=np.zeros_like(flat), where=flat > 0)
    scale[~np.isfinite(scale) | (scale <= 0)] = np.nan
    return scale, increments.multiply(factor[:, None]).tocsr()


def calibrate_support(instrument, axis, acquisition):
    """Calibrate the sample `axis` with the `instrument` response of `acquisition`.

    Returns:
        Sensitivity, projection from cumulative reads, and optional spectral basis.
    """
    increments = _increments(axis)
    sensitivity, projection = _calibrate(
        axis, acquisition, increments, instrument.spectral_responses, instrument
    )
    return sensitivity, projection, _basis(instrument, acquisition, projection)


def form_rows(instrument, axis, sensitivity, optics, basis, overlaps=None, cells=None):
    """Form calibrated rows from sample support alone.

    Args:
        instrument: Product definition.
        axis: Read timing and sample availability.
        sensitivity: Calibration scale per sample.
        optics: Estimated optical model.
        basis: Optional calibrated spectral response.
        overlaps: Native footprint intersections for a registered product.
        cells: Requested row-major cells or None for the full product.
    Yields:
        Element, cycle start in seconds, closure, rows, common area and admission.
        Without intersections a swath uses a single point with unit hit weights.
    """
    for element, indices, cell, area in _cycles(instrument, axis, overlaps, cells):
        formed = instrument._rows(axis, indices, sensitivity, optics, basis, area)
        common = None
        ok = True
        if overlaps is not None:
            if not formed:
                formed = [Row("unregistered", {}, Status.REGISTRATION_FAILED)]
            formed, common = _coverage(formed, axis, instrument, overlaps, cell)
            ok = common is not None and common >= instrument.swath.minimum_coverage
        start, closed = _span(axis, indices)
        yield element, start, closed, formed, common, ok


def _cycles(instrument, axis, overlap, cells):
    t = axis.timing
    indices = [i for i, s in enumerate(axis.samples) if s.role == "scene"]
    if instrument.swath is not None:
        if overlap is None:
            hits = [i for i in indices if axis.samples[i].status != Status.NO_CONTRIBUTION]
            yield (), hits, None, dict.fromkeys(hits, 1.0)
            return
        yield from _registered(instrument.swath.grid, axis, indices, overlap, cells)
        return
    groups = defaultdict(list)
    for i in indices:
        sample = axis.samples[i]
        j = sample.indices[0]
        pixel = t.pixels.at(j)
        start = _increment_start(t, j)
        cycle, element = instrument._cycle(start, pixel, sample.channel)
        if len(instrument.fpa.placements) > 1:
            placement = next(
                k
                for k, p in enumerate(instrument.fpa.placements)
                if p.detector.detector_id == pixel.detector
            )
            element = (placement, *element)
        groups[cycle, element].append(i)
    for (_, element), members in groups.items():
        yield element, members, None, None


def _registered(grid, axis, indices, overlap, cells):
    by_read = {axis.samples[i].indices[0]: i for i in indices}
    unknown = {
        i
        for i in indices
        if any(overlap.status[j] != CoverageStatus.COMPLETE for j in axis.samples[i].indices)
    }
    for cell in range(prod(grid.shape)) if cells is None else cells:
        fractions = overlap.fractions(cell)
        area = {}
        for j in fractions.keys() & by_read.keys():
            i = by_read[j]
            fraction = min(fractions.get(k, 0.0) for k in axis.samples[i].indices)
            if fraction > 0:
                area[i] = fraction
        # Keep potential sources for the availability test. No coefficient
        # involving an unknown area may survive the coverage check.
        for i in unknown:
            area[i] = 1.0
        yield divmod(cell, grid.shape[1]), sorted(area), cell, area


def _increment_start(t, j):
    prev = t._previous_read[j]
    return t.accumulation_bounds_s[prev, 1] if prev >= 0 else t.accumulation_bounds_s[j, 0]


def _span(axis, indices):
    t = axis.timing
    reads = [j for i in indices for j in axis.samples[i].indices]
    start = min((_increment_start(t, i) for i in reads), default=t.accumulation_bounds_s[0, 0])
    end = max((t.accumulation_bounds_s[i, 1] for i in reads), default=None)
    if end is None:
        end = t.accumulation_bounds_s[:, 1].max()
    return float(start), bool(axis.through_s >= end)


def _component(row, samples):
    value = sum(w * samples[i].signal for i, w in row.weights.items()) if row.weights else np.nan
    return RadianceComponent(row.label, value, row.status, row.coverage, row.sigma)


def _matrix(rows, n):
    weights = lil_array((len(rows), n), dtype=np.float64)
    for j, row in enumerate(rows):
        for i, w in row.weights.items():
            weights[j, i] = w
    return weights.tocsr()


def reason_for(sample, scale):
    """Check `sample` at its calibration `scale`.

    Returns:
        The sample status or an invalid sensitivity flag.
    """
    if sample.status:
        return sample.status
    return Status.VALID if np.isfinite(scale) else Status.INVALID_SENSITIVITY


def single(axis, i, scale, label):
    """Calibrate `axis` sample `i` using its `scale`.

    Returns:
        One row with the supplied `label`.
    """
    status = reason_for(axis.samples[i], scale[i])
    return Row(label, {i: 1 / scale[i]} if not status else {}, status)


def coverage_groups(instrument, positions):
    """Partition native `positions` for one component of `instrument`.

    Returns:
        Groups to intersect after taking the union within each group. Each
        modulation state of a reconstruction must cover the same region.
    """
    return [[j] for j in positions] if instrument.reconstruction is not None else [positions]


def _coverage(rows, axis, instrument, overlaps, cell):
    groups = []
    certain = []
    admitted = []
    for row in rows:
        group = [j for i in row.weights for j in axis.samples[i].indices]
        required = coverage_groups(instrument, group)
        groups.extend(required)
        coverage = overlaps.common(cell, required)
        if any(overlaps.status[j] != CoverageStatus.COMPLETE for j in group):
            coverage = None
            row = replace(row, weights={}, status=Status.INVALID_GEOMETRY)
        else:
            certain.extend(required)
            if row.weights and coverage < instrument.swath.minimum_coverage:
                row = replace(row, weights={}, status=Status.INCOMPLETE_SUPPORT)
            if not row.weights and row.status == Status.NO_CONTRIBUTION:
                row = replace(row, status=Status.REGISTRATION_FAILED)
        admitted.append(replace(row, coverage=coverage))
    common = overlaps.common(cell, groups)
    if len(certain) < len(groups) and common < (overlaps.common(cell, certain) if certain else 1.0):
        common = None
    return admitted, common


def coadd(axis, indices, scale, area, label):
    """Combine `axis` sample `indices` using overlap `area` and calibration `scale`.

    Returns:
        One row with the supplied `label`, excluding invalid samples from both sums.
    """
    use = [i for i in indices if not reason_for(axis.samples[i], scale[i])]
    if not use:
        status = (
            reason_for(axis.samples[indices[0]], scale[indices[0]])
            if indices
            else Status.NO_CONTRIBUTION
        )
        return Row(label, {}, status)
    denominator = sum(area[i] * scale[i] for i in use)
    return Row(label, {i: area[i] / denominator for i in use})


def _basis(instrument, acquisition, projection):
    if instrument.reconstruction is None:
        return None
    # Per m^-1 density is 100 times smaller than per cm^-1 density.
    sigma = np.array(instrument.reconstruction.wavenumbers_m_inv, dtype=np.float64)
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, sigma / 100.0)
    return projection @ acquisition.prepare_spectral_response(grid).coefficients * 100.0


def reconstruct(config, axis, indices, scale, basis, *, ambiguous=False):
    """Invert `basis` on `axis` sample `indices` with `scale` and reconstruction `config`.

    Returns:
        One row per wavenumber, flagged if `ambiguous`, invalid or rank deficient.
    """
    sigma = config.wavenumbers_m_inv
    missing = [Row(str(s), {}, Status.RECONSTRUCTION_FAILED, sigma=s) for s in sigma]
    if ambiguous:
        return [replace(row, status=Status.AMBIGUOUS) for row in missing]
    if len(indices) < len(sigma):
        return missing
    for i in indices:
        reason = reason_for(axis.samples[i], scale[i])
        if reason:
            return [replace(row, status=reason) for row in missing]
    design = basis[indices]
    window = (
        np.ones(len(indices), dtype=np.float64)
        if config.window is None
        else np.array(config.window, dtype=np.float64)
    )
    if window.shape != (len(indices),) or not np.isfinite(design).all():
        return missing
    matrix = window[:, None] * design
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular[-1] <= config.rcond * singular[0]:
        return missing
    inverse = np.linalg.pinv(matrix, rcond=config.rcond) * window
    return [
        Row(str(s), dict(zip(indices, row, strict=True)), sigma=s)
        for s, row in zip(sigma, inverse, strict=True)
    ]
