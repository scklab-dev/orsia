"""Simulate native detector reads with linear electronics."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..acquisition.read_charge import cumulative_charge, dark_increments, evaluate_scalar
from ..acquisition.reads import DetectorReads, ReadFlag
from .optical_charge import prepare_native_optics
from .thermal import ImagerThermalModel, optical_background

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.random import Generator

    from orsia_foundations.arrays import Float64Vector
    from orsia_foundations.pose import PoseTrack
    from orsia_foundations.radiometry import PupilRadiance

    from ..acquisition.read_charge import ScalarLaw
    from ..acquisition.scheduling import ReadSchedule
    from ..camera.components import FocalPlaneArray
    from ..camera.model import GenericCamera
    from ..optics.model import OpticalInstrument
    from .optical_charge import NativeOptics
    from .thermal import ThermalModel


@dataclass(frozen=True, slots=True, eq=False)
class AcquisitionNoise:
    """Select physical draws, independently of the L1 error model.

    Attributes:
        photon_shot: Draw photoelectrons per increment including optical background.
        dark_shot: Draw dark electrons independently per increment.
        independent_read: Draw Gaussian noise using `read_noise_e_rms`.
        correlated_read: Optional joint sampler in electrons on the schedule axis.
        jitter: Optional whole-track perturbation, sampled once before integration.
    """

    photon_shot: bool = False
    dark_shot: bool = False
    independent_read: bool = False
    correlated_read: Callable[[ReadSchedule, Generator], Float64Vector] | None = None
    jitter: Callable[[PoseTrack, Generator], PoseTrack] | None = None

    @property
    def stochastic(self) -> bool:
        """Whether the acquisition requires a random generator."""
        return (
            self.photon_shot
            or self.dark_shot
            or self.independent_read
            or self.correlated_read is not None
            or self.jitter is not None
        )


@dataclass(frozen=True, slots=True)
class ReadoutParameters:
    """Detector readout parameters for linear electronics.

    Each parameter is a constant or a callable that receives the full schedule
    and the original read position. A return value of `None` marks an unknown coefficient.

    Attributes:
        gain_e_per_dn: Positive gain in electrons per DN.
        offset_dn: Additive offset in DN.
        dark_rate_e_s: Nonnegative dark rate in electrons per second.
        read_noise_e_rms: Nonnegative RMS read noise in electrons.
        full_well_e: Positive capacity in electrons, constant within a reset cycle.
    """

    gain_e_per_dn: ScalarLaw
    offset_dn: ScalarLaw
    dark_rate_e_s: ScalarLaw
    read_noise_e_rms: ScalarLaw
    full_well_e: ScalarLaw

    def __post_init__(self) -> None:
        for law, label in ((self.gain_e_per_dn, "gain"), (self.full_well_e, "full well")):
            if not callable(law) and (not isfinite(law) or law <= 0):
                raise ValueError(f"{label} must be finite and positive")
        if not callable(self.offset_dn) and not isfinite(self.offset_dn):
            raise ValueError("offset must be finite")
        if not callable(self.read_noise_e_rms):
            _validate_read_noise(self.read_noise_e_rms)
        if not callable(self.dark_rate_e_s):
            if not 0 <= self.dark_rate_e_s < np.inf:
                raise ValueError("dark rate must be finite and nonnegative")


def simulate_reads[T](
    timing: ReadSchedule,
    camera: GenericCamera[OpticalInstrument],
    pose: PoseTrack,
    field: PupilRadiance,
    rng: Generator,
    *,
    time_samples_per_exposure: int,
    thermal_model: ThermalModel[T] | None = None,
    temperatures: T | None = None,
) -> DetectorReads:
    """Draw detector reads on `timing` using its physical increments and the supplied `rng`.

    The camera and `pose` locate timed pupil rays in ITRF for `field`; the pose must use
    the epoch of `timing`. `time_samples_per_exposure` is a positive
    integer giving the quadrature count per open segment, split at optical time knots and
    declared scene breaks. Use `Acquisition.simulate_reads` to select spatial quadrature.
    Supply `thermal_model` and its acquisition `temperatures` together for optical
    background. Without them the background is zero.
    Each scheduled detector supplies its readout parameters. Its placement sets the ADC limit.

    Returns:
        Native DN and separate ADC and well flags. Unknown required input sets
        `MODEL_UNAVAILABLE` and leaves the read unreceived.
    Raises:
        ValueError: Incompatible inputs, missing readout parameters or installed ADC limit,
            invalid coefficients or failed integration.
    """
    optics = prepare_native_optics(timing, camera, pose, time_samples_per_exposure)
    return _simulate_with_optics(
        optics, field, rng, thermal_model=thermal_model, temperatures=temperatures
    )


def _simulate_with_optics[T](
    optics: NativeOptics,
    field: PupilRadiance,
    rng: Generator,
    *,
    thermal_model: ThermalModel[T] | None = None,
    temperatures: T | None = None,
    sampling: Literal["integrated", "midpoint"] = "integrated",
) -> DetectorReads:
    timing = optics.timing
    if isinstance(thermal_model, ImagerThermalModel) and thermal_model.camera is not optics.camera:
        raise ValueError("thermal model and simulation must use the same camera")
    signal, _ = optics.increments(field, sampling=sampling)
    if thermal_model is not None or temperatures is not None:
        background = optical_background(timing, thermal_model, temperatures)
        with np.errstate(over="raise"):
            signal += background.increment_e
    return digitize(timing, signal, optics.camera.fpa, rng)


def _installed_readout(
    timing: ReadSchedule, fpa: FocalPlaneArray
) -> tuple[list[ReadoutParameters], np.ndarray[tuple[int], np.dtype[np.uint32]]]:
    pixels = timing.pixels
    by_detector: dict[int, ReadoutParameters] = {}
    limits = np.zeros(len(pixels.detectors), dtype=np.uint32)
    for i in np.unique(pixels.detector_index):
        detector_id = pixels.detectors[i]
        placement = fpa.placement(detector_id)
        readout = placement.detector.readout
        if readout is None:
            raise ValueError(f"missing readout parameters for detector {detector_id!r}")
        if placement.adc_max_dn is None:
            raise ValueError(f"installed ADC limit is unspecified for detector {detector_id!r}")
        by_detector[int(i)] = readout
        limits[i] = placement.adc_max_dn
    return [by_detector[int(i)] for i in pixels.detector_index], limits[pixels.detector_index]


def digitize(
    timing: ReadSchedule,
    signal: Float64Vector,
    fpa: FocalPlaneArray,
    rng: Generator | None,
    sources: AcquisitionNoise | None = None,
) -> DetectorReads:
    """Convert mean photoelectron increments to DN on the supplied read schedule.

    Use the readout parameters and installed ADC limits from `fpa`.
    Omitting `sources` preserves the combined Poisson and independent Gaussian draws.
    FPA electronic coupling acts after well saturation and read noise, before conversion.

    Returns:
        Received DN, including clipping flags and unavailable positions.
    Raises:
        ValueError: Missing or invalid readout parameters or ADC limits, missing `rng`
            for draws or invalid coupling output.
    """
    if rng is None and (sources is None or sources.stochastic):
        raise ValueError("selected acquisition noise requires rng")
    readouts, adc_limits = _installed_readout(timing, fpa)
    gain = np.full(signal.shape, np.nan, dtype=np.float64)
    offset = np.full_like(gain, np.nan)
    noise = np.zeros_like(gain)
    well = np.full_like(gain, np.nan)
    for i, readout in enumerate(readouts):
        gain[i] = _coefficient(readout.gain_e_per_dn, timing, i)
        offset[i] = _coefficient(readout.offset_dn, timing, i)
        well[i] = _coefficient(readout.full_well_e, timing, i)
        if sources is None or sources.independent_read:
            noise[i] = _coefficient(readout.read_noise_e_rms, timing, i)
    if np.any(gain <= 0) or np.any(well <= 0) or np.any(noise < 0):
        raise ValueError("gain and full well must be positive and read noise nonnegative")
    cycle_well: dict[int, float] = {}
    roots = np.empty(timing.read_ids.size, dtype=np.intp)
    for i in timing._read_order:
        prev = timing._previous_read[i]
        root = roots[i] = roots[prev] if prev >= 0 else i
        capacity = float(well[i])
        if isfinite(capacity) and cycle_well.setdefault(int(root), capacity) != capacity:
            raise ValueError("full well must remain constant in a reset cycle")

    dark = dark_increments(timing, lambda t, i: evaluate_scalar(readouts[i].dark_rate_e_s, t, i))
    accumulated = cumulative_charge(timing, _draw_increments(timing, signal, dark, rng, sources))
    dn = np.zeros(signal.shape, dtype=np.uint32)
    received = (
        np.isfinite(accumulated)
        & np.isfinite(gain)
        & np.isfinite(offset)
        & np.isfinite(noise)
        & np.isfinite(well)
    )
    flags = np.full(signal.shape, ReadFlag.MODEL_UNAVAILABLE, dtype=np.uint32)
    ready = timing._read_order[received[timing._read_order]]
    flags[ready] = 0
    collected = _read_signal(
        timing, np.minimum(accumulated, well), ready, noise, rng, sources, fpa.electronic_coupling
    )
    with np.errstate(over="raise", invalid="raise"):
        analogue_dn = collected[ready] / gain[ready] + offset[ready]
    maximum = adc_limits[ready]
    dn[ready] = np.rint(np.clip(analogue_dn, 0, maximum)).astype(np.uint32)
    flags[ready[accumulated[ready] >= well[ready]]] |= np.uint32(ReadFlag.SATURATED_WELL)
    flags[ready[analogue_dn < 0]] |= np.uint32(ReadFlag.ADC_LOW_CLIP)
    flags[ready[analogue_dn > maximum]] |= np.uint32(ReadFlag.ADC_HIGH_CLIP)
    return DetectorReads(timing, dn, received, flags)


def _coefficient(law: ScalarLaw, timing: ReadSchedule, i: int) -> float:
    value = evaluate_scalar(law, timing, i)
    return np.nan if value is None else value


def _validate_read_noise(read_noise_electrons: float) -> None:
    if not isfinite(read_noise_electrons) or read_noise_electrons < 0:
        raise ValueError("read_noise_electrons must be finite and nonnegative")


def _draw_increments(timing, signal, dark, rng, sources):
    with np.errstate(over="raise"):
        mean = signal + dark
    order = timing._read_order[np.isfinite(mean[timing._read_order])]
    if sources is None:
        mean[order] = rng.poisson(mean[order])
    elif sources.photon_shot or sources.dark_shot:
        light = rng.poisson(signal[order]) if sources.photon_shot else signal[order]
        current = rng.poisson(dark[order]) if sources.dark_shot else dark[order]
        mean[order] = light + current
    return mean


def _read_signal(timing, charge, ready, noise, rng, sources, coupling):
    if sources is None or sources.independent_read:
        charge[ready] += rng.normal(0.0, noise[ready])
    if sources is not None and sources.correlated_read is not None:
        extra = sources.correlated_read(timing, rng)
        if extra.shape != charge.shape or not np.isfinite(extra).all():
            raise ValueError("correlated noise must supply one finite value per read")
        charge += extra
    if coupling is not None:
        charge = coupling(timing, charge)
        if charge.shape != timing.read_ids.shape or not np.isfinite(charge[ready]).all():
            raise ValueError("invalid electronic coupling output")
    return charge
