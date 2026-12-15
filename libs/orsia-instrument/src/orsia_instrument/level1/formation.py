"""Associate, calibrate and reconstruct native samples on the instrument support."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod

import numpy as np
from scipy.sparse import lil_array

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows
from orsia_geometry.footprints import CellIntersections
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_geometry.sights import locate_centers, locate_footprints

from ..acquisition.read_charge import _coefficient_vector
from ..acquisition.reads import MeasurementStatus as Status
from ..products import L1B, EffectiveResponse, Measurement, RadianceComponent
from .channels import Viewing, resolve_channels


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
    centers, footprints = _locate(t, channels, navigation, instrument.surface, swath)
    pose = navigation if navigation is not None else _local_pose(t)
    acquisition = camera.acquisition(
        t,
        pose,
        time_samples_per_exposure=instrument.time_samples_per_exposure,
    )
    increments = _increments(l1a)
    sensitivity, projection = _calibrate(l1a, acquisition, increments, spectral, instrument)
    basis = _basis(instrument, acquisition, projection)
    rows = []
    measurements = []
    for element, indices, overlaps, cell, area in _cycles(instrument, l1a, footprints):
        formed = instrument._rows(l1a, indices, sensitivity, camera.instrument, basis, area)
        common = None
        if overlaps is not None:
            if not formed:
                formed = [Row("unregistered", {}, Status.REGISTRATION_FAILED)]
            formed, common = _coverage(formed, l1a, instrument, overlaps, cell)
        measurement = _measurement(l1a, element, indices, formed, common, swath)
        rows.extend(formed)
        measurements.append(measurement)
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


def _windows(t):
    bounds = t.windows.bounds_s.copy()
    prev = t._previous_read
    starts = np.where(prev >= 0, t.accumulation_bounds_s[prev, 1], t.accumulation_bounds_s[:, 0])
    np.maximum(bounds, starts[:, None, None], out=bounds)
    transmission = t.windows.transmittance
    if transmission is not None:
        transmission = np.where(bounds[:, :, 0] == bounds[:, :, 1], 0.0, transmission)
    return OpticalWindows(bounds, transmission)


def _locate(t, channels, navigation, surface, swath):
    if navigation is None:
        if swath is not None:
            raise ValueError("a swath requires reconstructed navigation")
        return None, None
    fields = {}
    for i, ch in enumerate(channels):
        p = t.pixels.at(i)
        fields[p.detector, p.row, p.col] = ch
    viewing = Viewing(fields)
    windows = _windows(t)
    bounds = windows.bounds_s
    lengths = bounds[:, :, 1] - bounds[:, :, 0]
    if windows.transmittance is not None:
        lengths *= windows.transmittance
    times = t.accumulation_bounds_s.mean(axis=1)
    np.divide(
        (bounds.mean(axis=2) * lengths).sum(axis=1),
        lengths.sum(axis=1),
        out=times,
        where=lengths.sum(axis=1) > 0,
    )
    centers = locate_centers(t.pixels, times, viewing, navigation, surface, epoch_utc=t.epoch)
    if swath is None:
        return centers, None
    return centers, locate_footprints(
        t.pixels, windows, viewing, navigation, surface, swath.sampling, epoch_utc=t.epoch
    )


def planned_coverage(instrument, timing, navigation):
    """Project `instrument` bands for `timing` and predicted `navigation`.

    Returns:
        Common area fractions in grid order.
    """
    channels = resolve_channels(instrument, instrument.camera, timing)
    grid = instrument.swath.grid
    _, footprints = _locate(timing, channels, navigation, instrument.surface, instrument.swath)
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


def _increments(l1a):
    t = l1a.timing
    w = lil_array((len(l1a.samples), len(t.read_ids)), dtype=np.float64)
    for row, s in enumerate(l1a.samples):
        for i in s.indices:
            w[row, i] = 1.0
            if t._previous_read[i] >= 0:
                w[row, t._previous_read[i]] = -1.0
    return w.tocsr()


def _calibrate(l1a, acquisition, increments, spectral, instrument):
    flat = increments @ acquisition.charge(_Flat()).electrons
    if instrument.modulated:
        scale = np.array(
            [(spectral.scales or {}).get(s.channel.band, np.nan) for s in l1a.samples],
            dtype=np.float64,
        )
        divisor = np.array([s.divisor for s in l1a.samples], dtype=np.float64)
        scale[~np.isfinite(flat)] = np.nan
        if instrument.reconstruction is not None:
            scale[np.isfinite(flat)] = 1.0
        factor = np.divide(1.0, divisor, out=np.zeros_like(divisor), where=divisor > 0)
    else:
        scale = flat.copy()
        if spectral.sensitivity is not None:
            law = _coefficient_vector(l1a.timing, spectral.sensitivity)
            law[law <= 0] = np.nan
            scale = np.array([law[list(s.indices)].sum() for s in l1a.samples], dtype=np.float64)
        scale[~(flat > 0)] = np.nan
        factor = np.divide(scale, flat, out=np.zeros_like(flat), where=flat > 0)
    scale[~np.isfinite(scale) | (scale <= 0)] = np.nan
    return scale, increments.multiply(factor[:, None]).tocsr()


def _cycles(instrument, l1a, footprints):
    t = l1a.timing
    indices = [i for i, s in enumerate(l1a.samples) if s.role == "scene"]
    if footprints is not None:
        grid = instrument.swath.grid
        overlap = CellIntersections(footprints, grid)
        by_read = {l1a.samples[i].indices[0]: i for i in indices}
        for cell in range(prod(grid.shape)):
            fractions = overlap.fractions(cell)
            area = {}
            for j in fractions.keys() & by_read.keys():
                i = by_read[j]
                fraction = min(fractions.get(k, 0.0) for k in l1a.samples[i].indices)
                if fraction > 0:
                    area[i] = fraction
            yield divmod(cell, grid.shape[1]), sorted(area), overlap, cell, area
        return
    groups = defaultdict(list)
    for i in indices:
        sample = l1a.samples[i]
        j = sample.indices[0]
        pixel = t.pixels.at(j)
        start = _increment_start(t, j)
        groups[instrument._cycle(start, pixel, sample.channel)].append(i)
    for (_, element), members in groups.items():
        yield element, members, None, None, None


def _increment_start(t, j):
    prev = t._previous_read[j]
    return t.accumulation_bounds_s[prev, 1] if prev >= 0 else t.accumulation_bounds_s[j, 0]


def _measurement(l1a, element, indices, rows, common, swath):
    t = l1a.timing
    reads = [j for i in indices for j in l1a.samples[i].indices]
    start = min((_increment_start(t, i) for i in reads), default=t.accumulation_bounds_s[0, 0])
    end = max((t.accumulation_bounds_s[i, 1] for i in reads), default=None)
    if end is None:
        end = t.accumulation_bounds_s[:, 1].max()
    components = []
    for row in rows:
        value = (
            sum(w * l1a.samples[i].signal for i, w in row.weights.items())
            if row.weights
            else np.nan
        )
        components.append(RadianceComponent(row.label, value, row.status, row.coverage, row.sigma))
    return Measurement(
        element,
        float(start),
        tuple(components),
        bool(l1a.through_s >= end),
        common,
        common is None or common >= swath.minimum_coverage,
    )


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
    if not sample.valid:
        return sample.status
    return Status.VALID if np.isfinite(scale) else Status.INVALID_SENSITIVITY


def single(l1a, i, scale, label):
    """Calibrate `l1a` sample `i` using its `scale`.

    Returns:
        One row with the supplied `label`.
    """
    status = reason_for(l1a.samples[i], scale[i])
    return Row(label, {i: 1 / scale[i]} if not status else {}, status)


def _coverage(rows, l1a, instrument, overlaps, cell):
    groups = []
    admitted = []
    for row in rows:
        group = [j for i in row.weights for j in l1a.samples[i].indices]
        # A reconstruction requires common support across all modulation states.
        required = [[j] for j in group] if instrument.reconstruction is not None else [group]
        groups.extend(required)
        coverage = overlaps.common(cell, required)
        if row.weights and coverage < instrument.swath.minimum_coverage:
            row = replace(row, weights={}, status=Status.INCOMPLETE_SUPPORT)
        if not row.weights and row.status == Status.NO_CONTRIBUTION:
            row = replace(row, status=Status.REGISTRATION_FAILED)
        admitted.append(replace(row, coverage=coverage))
    return admitted, overlaps.common(cell, groups)


def coadd(l1a, indices, scale, area, label):
    """Combine `l1a` sample `indices` using overlap `area` and calibration `scale`.

    Returns:
        One row with the supplied `label`, excluding invalid samples from both sums.
    """
    use = [i for i in indices if not reason_for(l1a.samples[i], scale[i])]
    if not use:
        status = (
            reason_for(l1a.samples[indices[0]], scale[indices[0]])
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


def reconstruct(config, l1a, indices, scale, basis, *, ambiguous=False):
    """Invert `basis` on `l1a` sample `indices` with `scale` and reconstruction `config`.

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
        reason = reason_for(l1a.samples[i], scale[i])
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
