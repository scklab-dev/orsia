"""Correct a complete scheduled DN axis and estimate its joint errors."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy.sparse import csr_array, lil_array

from ..acquisition.read_charge import _coefficient_vector, cumulative_charge, dark_increments
from ..acquisition.reads import DetectorReads, ReadFlag
from ..acquisition.reads import MeasurementStatus as Status
from ..errors import JointErrors
from ..products import L1A, Sample
from .channels import resolve_channels
from .formation import FormationInputs, SampleSupport

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..acquisition.read_charge import ScalarLaw
    from ..acquisition.scheduling import ReadSchedule
    from ..products import L0


@dataclass(frozen=True, slots=True, eq=False)
class DetectorCalibration:
    """Linear L1A calibration on the scheduled read axis.

    Attributes:
        gain_e_per_dn: Conversion gain in electrons per DN.
        offset_dn: Electronic offset in DN per physical read.
        dark_rate_e_s: Mean dark rate per physical increment in electrons/s.
        background_e: Other additive background per increment in electrons.
        relative: Positive relative sensitivity excluding optical modulation.
        dark_ids: Counters for dark references.
        reference_ids: Other calibration counters excluded from scene formation.
        subtract_dark: Optional matched dark counter for each scene read ID.
        errors: Optional additional calibration and geometry errors in sample order.
    """

    gain_e_per_dn: ScalarLaw
    offset_dn: ScalarLaw
    dark_rate_e_s: ScalarLaw
    background_e: ScalarLaw = 0.0
    relative: ScalarLaw = 1.0
    dark_ids: tuple[int, ...] = ()
    reference_ids: tuple[int, ...] = ()
    subtract_dark: tuple[tuple[int, int], ...] = ()
    errors: Callable[[ReadSchedule, tuple[Sample, ...]], JointErrors] | None = None


class NoiseModel(Protocol):
    """Estimate detector errors without access to the simulation or random draws."""

    def estimate(
        self,
        l0: L0,
        samples: tuple[Sample, ...],
        detector_calibration: DetectorCalibration,
        corrections: csr_array,
    ) -> JointErrors:
        """Return corrected errors using the signed DN-to-sample `corrections`."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class DetectorNoise:
    """Estimate independent shot and read noise plus characterized electronics.

    Attributes:
        read_rms_e: Independent read standard deviation in electrons per read.
        photon_shot: Estimate Poisson noise from inferred nonnegative photocharge.
        dark_shot: Include the calibrated dark Poisson mean.
        electronics: Optional correlated bias and covariance in transmitted DN.
    """

    read_rms_e: ScalarLaw
    photon_shot: bool = True
    dark_shot: bool = True
    electronics: JointErrors | None = None

    def estimate(
        self,
        l0: L0,
        samples: tuple[Sample, ...],
        detector_calibration: DetectorCalibration,
        corrections: csr_array,
    ) -> JointErrors:
        """Estimate signal errors from received counts and the applied corrections.

        Returns:
            Joint errors in `samples` order, including shared reset and reference noise.
        Raises:
            ValueError: Negative read RMS or incompatible noise axis.
        """
        t = l0.reads.timing
        cal = detector_calibration
        gain = _coefficient_vector(t, cal.gain_e_per_dn)
        offset = _coefficient_vector(t, cal.offset_dn)
        dark = cumulative_charge(t, dark_increments(t, cal.dark_rate_e_s))
        rms = _coefficient_vector(t, self.read_rms_e)
        if np.any(rms < 0):
            raise ValueError("negative read noise")
        variance = rms**2
        for group in _groups(t, l0.sums):
            if len(group) > 1:
                i = group[0]
                gain[i] *= l0.scale
                offset[i] = offset[list(group)].sum() / l0.scale
                dark[i] = dark[list(group)].sum()
                variance[i] = variance[list(group)].sum()
        # Lost reads retain their timing, but their DN contain no charge information.
        received = l0.reads.received
        charge = (l0.reads.dn[received] - offset[received]) * gain[received]
        shot = dark * self.dark_shot
        shot[received] += np.maximum(0, charge - dark[received]) * self.photon_shot
        covariance = _read_covariance(t, gain, variance, shot)
        errors = JointErrors(np.zeros(len(gain), dtype=np.float64), covariance)
        if self.electronics is not None:
            errors = errors.include(self.electronics)
        return errors.project(corrections)


def correct(instrument, l0, plan) -> L1A:
    """Compare decoded `l0` to `plan` and apply `instrument` corrections.

    Returns:
        Restartable L1A in command order.
    Raises:
        ValueError: Incompatible configuration, timing or error axis.
    """
    command = plan.resolve()
    if not _matches(l0.reads.timing, command):
        l0 = _align(l0, command)
    timing = l0.reads.timing
    if (
        instrument.configuration != l0.configuration
        or l0.sums != instrument.sums
        or l0.scale != instrument.scale
    ):
        raise ValueError("configuration or timing differs from command")
    channels = resolve_channels(instrument, instrument.camera, timing)
    cal = instrument.detector_calibration
    groups = _groups(timing, l0.sums)
    samples, corrections = _samples(l0, cal, groups, channels, instrument.modulated)
    model = instrument.noise_model
    errors = (
        JointErrors(np.full(len(samples), np.nan, dtype=np.float64))
        if model is None
        else model.estimate(l0, samples, cal, corrections)
    )
    if cal.errors is not None:
        errors = errors.include(cal.errors(timing, samples))
    if errors.bias.size != len(samples):
        raise ValueError("wrong noise model axis")
    return L1A(
        l0.configuration,
        timing,
        l0.through_s,
        samples,
        "e-/s" if instrument.modulated else "e-",
        errors,
    )


def _matches(t, command):
    return (
        t.epoch == command.epoch
        and np.array_equal(t.read_ids, command.read_ids)
        and np.array_equal(t.accumulation_bounds_s, command.accumulation_bounds_s)
        and np.array_equal(t.collection_stop_s, command.collection_stop_s)
        and np.array_equal(t.windows.bounds_s, command.windows.bounds_s)
        and np.array_equal(t.windows.transmittance, command.windows.transmittance)
        and all(t.pixels.at(i) == command.pixels.at(i) for i in range(len(t.read_ids)))
    )


def _groups(t, sums):
    lookup = {key: i for i, key in enumerate(t.read_ids)}
    assigned = set()
    groups = {}
    for counters in sums:
        if (
            len(counters) < 2
            or not set(counters) <= lookup.keys()
            or len(set(counters) - assigned) != len(counters)
        ):
            raise ValueError("invalid onboard group")
        assigned.update(counters)
        group = tuple(lookup[k] for k in counters)
        if any(t._previous_read[i] >= 0 or i in t._previous_read for i in group):
            raise ValueError("onboard sums require independent reset cycles")
        groups[group[0]] = group
    return tuple(
        groups.get(i, (i,)) for i, k in enumerate(t.read_ids) if k not in assigned or i in groups
    )


def _references(t, cal, groups):
    keys = set(t.read_ids)
    auxiliary = set(cal.dark_ids) | set(cal.reference_ids)
    if not auxiliary <= keys or set(cal.dark_ids).intersection(cal.reference_ids):
        raise ValueError("invalid or conflicting reference counters")
    refs = dict(cal.subtract_dark)
    if (
        len(refs) != len(cal.subtract_dark)
        or not refs.keys() <= keys - auxiliary
        or not set(refs.values()) <= set(cal.dark_ids)
    ):
        raise ValueError("invalid dark reference assignment")
    for group in groups:
        if len(group) > 1 and (auxiliary | refs.keys()).intersection(t.read_ids[list(group)]):
            raise ValueError("onboard sums cannot contain reference corrections")
    return refs


def _samples(l0, cal, groups, channels, modulated):
    t = l0.reads.timing
    gain = _coefficient_vector(t, cal.gain_e_per_dn)
    w = lil_array((len(groups), len(gain)), dtype=np.float64)
    samples = []
    corrections = _sample_terms(t, cal, groups, channels, gain, modulated, l0.scale)
    for row, (group, role, terms, constant, divisor, offset, duration) in enumerate(corrections):
        i = group[0]
        if any(l0.reads.received[j] for j in group[1:]):
            raise ValueError("incompatible onboard sum")
        status = _status(l0, channels, group, terms, duration, role)
        signal = np.nan
        if status == Status.VALID:
            signal = _signal(l0.reads, terms, gain, offset, constant, divisor)
            if np.isfinite(signal):
                for j, weight in terms.items():
                    w[row, j] = weight * gain[j] / divisor
            else:
                status = Status.MISSING_CALIBRATION
        samples.append(Sample(channels[i], signal, status, role, group, divisor))
    return tuple(samples), w.tocsr()


def _sample_terms(t, cal, groups, channels, gain, modulated, scale):
    offset = _coefficient_vector(t, cal.offset_dn)
    dark = dark_increments(t, cal.dark_rate_e_s)
    background = _coefficient_vector(t, cal.background_e)
    relative = _coefficient_vector(t, cal.relative) if modulated else np.ones_like(gain)
    duration = _durations(t)
    relative[relative <= 0] = np.nan
    references = _references(t, cal, groups)
    lookup = {k: i for i, k in enumerate(t.read_ids)}
    for group in groups:
        i = group[0]
        key = t.read_ids[i]
        role = (
            "dark" if key in cal.dark_ids else "reference" if key in cal.reference_ids else "scene"
        )
        _check_group(t, channels, group, gain)
        terms = {i: scale if len(group) > 1 else 1.0}
        prev = t._previous_read[i]
        if prev >= 0:
            terms[prev] = -1.0
        constant = -(dark[list(group)] + background[list(group)]).sum()
        if key in references:
            ref = lookup[references[key]]
            if (
                prev >= 0
                or t._previous_read[ref] >= 0
                or not np.isclose(
                    t.accumulation_durations_s[ref],
                    t.accumulation_durations_s[i],
                    atol=0.0,
                    rtol=1e-12,
                )
            ):
                raise ValueError("require an independent matching dark reference")
            terms[ref] = -1.0
            constant = -background[i]
        divisor = float((duration[list(group)] * relative[list(group)]).sum()) if modulated else 1.0
        if len(group) > 1:
            constant -= gain[i] * offset[list(group[1:])].sum()
        yield group, role, terms, constant, divisor, offset, duration


def _calibrated(terms, gain, offset, constant, divisor):
    return (
        0 < divisor < np.inf
        and np.isfinite(constant)
        and all(0 < gain[j] < np.inf and np.isfinite(offset[j]) for j in terms)
    )


def _signal(reads, terms, gain, offset, constant, divisor):
    if not _calibrated(terms, gain, offset, constant, divisor):
        return np.nan
    for j, w in terms.items():
        constant += gain[j] * (w * reads.dn[j] - np.sign(w) * offset[j])
    return float(constant / divisor)


def _status(l0, channels, group, terms, duration, role):
    for j in terms:
        if l0.reads.flags[j] & ReadFlag.MODEL_UNAVAILABLE:
            return Status.SOURCE_GAP
        if not l0.reads.received[j]:
            return Status.MISSING_READ
        if l0.reads.flags[j] & (
            ReadFlag.SATURATED_WELL | ReadFlag.ADC_LOW_CLIP | ReadFlag.ADC_HIGH_CLIP
        ):
            return Status.SATURATED
    for i in group:
        ch = channels[i]
        reason = _optical_status(ch, duration[i], role)
        if reason:
            return reason
        if l0.states[i] is None:
            return Status.UNKNOWN_STATE
        if l0.states[i] != (ch.band, ch.port, ch.opd_m):
            return Status.STATE_MISMATCH
    return Status.VALID


def _durations(t):
    duration = np.diff(t.windows.bounds_s, axis=2)[:, :, 0]
    if t.windows.transmittance is not None:
        duration *= t.windows.transmittance
    total = duration.sum(axis=1)
    prev = t._previous_read
    return total - np.where(prev < 0, 0, total[prev])


def _check_group(t, channels, group, gain):
    """Check pixel, optical state and gain for a downlink group on schedule t.

    Raises:
        ValueError: Members of the sum cannot share a calibrated sample.
    """
    i = group[0]
    if len(group) > 1 and (
        any(
            channels[j] != channels[i] or gain[j] != gain[i] or t.pixels.at(j) != t.pixels.at(i)
            for j in group
        )
    ):
        raise ValueError("incompatible onboard sum")


def _read_covariance(t, gain, variance, shot):
    # Only non-destructive reads in the same reset cycle share shot noise.
    covariance = lil_array((gain.size, gain.size), dtype=np.float64)
    gain[gain <= 0] = np.nan
    for i in t._read_order:
        j = t._previous_read[i]
        if j >= 0:
            shot[i] = max(shot[j], shot[i])
        covariance[i, i] = (variance[i] + shot[i]) / gain[i] ** 2
        while j >= 0:
            covariance[i, j] = covariance[j, i] = shot[j] / (gain[i] * gain[j])
            j = t._previous_read[j]
    return covariance.tocsr()


def _align(l0, command):
    reads = l0.reads
    lookup = {key: i for i, key in enumerate(command.read_ids)}
    if not set(reads.timing.read_ids) <= lookup.keys():
        raise ValueError("uncommanded read ID")
    order = np.array([lookup[k] for k in reads.timing.read_ids], dtype=np.int64)
    if not _matches(reads.timing, command.select(order)):
        raise ValueError("timing or address differs from command")
    n = len(command.read_ids)
    dn = np.zeros(n, dtype=np.uint32)
    received = np.zeros(n, dtype=np.bool_)
    flags = np.zeros(n, dtype=np.uint32)
    dn[order], received[order], flags[order] = reads.dn, reads.received, reads.flags
    states = [None] * n
    for j, state in zip(order, l0.states, strict=True):
        states[j] = state
    return replace(l0, reads=DetectorReads(command, dn, received, flags), states=tuple(states))


def _optical_status(ch, duration, role):
    """Check channel `ch` for an increment of `duration` seconds and sample `role`.

    Returns:
        Availability before telemetry and calibration checks.
    """
    if role == "scene" and duration <= 0:
        return Status.NO_OPENING
    if ch.field is None:
        return Status.INVALID_GEOMETRY
    if ch.port and ch.fringe_m is None and ch.opd_m is None:
        return Status.AMBIGUOUS
    return Status.VALID


def forecast_inputs(instrument, t, channels, statuses, cutoff):
    """Resolve nominal downlink support of `instrument` for schedule `t`.

    Returns:
        Sample support with `channels`, point `statuses` and read `cutoff` in seconds.
    Raises:
        ValueError: Incompatible grouping or detector calibration.
    """
    cal = instrument.detector_calibration
    groups = _groups(t, instrument.sums)
    gain = _coefficient_vector(t, cal.gain_e_per_dn)
    corrections = _sample_terms(
        t, cal, groups, channels, gain, instrument.modulated, instrument.scale
    )
    samples = []
    for group, role, terms, constant, divisor, offset, duration in corrections:
        if any(t.accumulation_bounds_s[j, 1] > cutoff for j in (*group, *terms)):
            status = Status.MISSING_READ
        elif not _calibrated(terms, gain, offset, constant, divisor):
            status = Status.MISSING_CALIBRATION
        else:
            status = Status.VALID
            for j in group:
                status = _optical_status(channels[j], duration[j], role) or statuses.get(
                    j, Status.VALID
                )
                if status:
                    break
        samples.append(SampleSupport(channels[group[0]], group, status, role, divisor))
    return FormationInputs(t, tuple(samples), cutoff)
