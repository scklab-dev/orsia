"""Simulate native detector reads with linear electronics."""

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np

from .components import _adc_maximum, _validate_dark_current
from .optical_charge import prepare_native_optics
from .read_charge import cumulative_charge, dark_increments, evaluate_scalar
from .reads import DetectorReads, ReadFlag
from .thermal import ImagerThermalModel, optical_background

if TYPE_CHECKING:
    from numpy.random import Generator

    from orsia_foundations.arrays import Float64Vector
    from orsia_foundations.pose import OpticalFrame, PoseTrack
    from orsia_foundations.radiometry import PupilRadiance

    from .camera import GenericCamera
    from .components import FocalPlaneArray
    from .instruments.optical_instrument import OpticalInstrument
    from .optical_charge import NativeOptics
    from .read_charge import ScalarLaw
    from .scheduling import ReadSchedule
    from .thermal import ThermalModel


@dataclass(frozen=True, slots=True)
class ReadoutLaw:
    """Linear electronics per read, supplied as constants or laws of schedule and position.

    Gain is in electrons/DN, offset in DN, dark current in electrons/second, and read
    noise and full-well capacity in electrons. A law can return `None` for an unknown
    coefficient. Full-well capacity is constant within each reset cycle. By default
    each read uses the ADC limit of its installed detector channel. Set the keyword
    `adc_max_dn_override` to simulate a variant with one positive uint32 limit instead.
    """

    gain_e_per_dn: ScalarLaw
    offset_dn: ScalarLaw
    dark_rate_e_s: ScalarLaw
    read_noise_e_rms: ScalarLaw
    full_well_e: ScalarLaw
    adc_max_dn_override: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.adc_max_dn_override is not None:
            object.__setattr__(self, "adc_max_dn_override", _adc_maximum(self.adc_max_dn_override))
        for law, label in ((self.gain_e_per_dn, "gain"), (self.full_well_e, "full well")):
            if not callable(law) and (not isfinite(law) or law <= 0):
                raise ValueError(f"{label} must be finite and positive")
        if not callable(self.offset_dn) and not isfinite(self.offset_dn):
            raise ValueError("offset must be finite")
        if not callable(self.read_noise_e_rms):
            _validate_read_noise(self.read_noise_e_rms)
        if not callable(self.dark_rate_e_s):
            _validate_dark_current(self.dark_rate_e_s)


def simulate_reads[T](
    timing: ReadSchedule,
    camera: GenericCamera[OpticalInstrument],
    pose: PoseTrack,
    field: PupilRadiance,
    electronics: ReadoutLaw,
    rng: Generator,
    *,
    optical_frame: OpticalFrame,
    time_samples_per_exposure: int,
    thermal_model: ThermalModel[T] | None = None,
    temperatures: T | None = None,
) -> DetectorReads:
    """Draw detector reads on `timing` using its physical increments and the supplied `rng`.

    The camera and `pose` locate timed pupil rays in ITRF for `field`; the pose must use
    `optical_frame` and the epoch of `timing`. `time_samples_per_exposure` is a positive
    integer giving the quadrature count per open segment, split at optical time knots and
    declared scene breaks. Use `Acquisition.simulate_reads` to select spatial quadrature.
    Supply `thermal_model` and its acquisition `temperatures` together for optical
    background. Without them the background is zero.
    `electronics` supplies the linear conversion and full-well limit. ADC clipping uses
    the installed channel of each scheduled detector unless an explicit override is supplied.

    Returns:
        Native DN and separate ADC and well flags. Unknown required input sets
        `MODEL_UNAVAILABLE` and leaves the read unreceived.
    Raises:
        ValueError: Incompatible inputs, missing installed ADC limit without an override,
            invalid coefficients or failed integration.
    """
    optics = prepare_native_optics(timing, camera, pose, optical_frame, time_samples_per_exposure)
    return _simulate_with_optics(
        optics, field, electronics, rng, thermal_model=thermal_model, temperatures=temperatures
    )


def _simulate_with_optics[T](
    optics: NativeOptics,
    field: PupilRadiance,
    electronics: ReadoutLaw,
    rng: Generator,
    *,
    thermal_model: ThermalModel[T] | None = None,
    temperatures: T | None = None,
    sampling: Literal["integrated", "midpoint"] = "integrated",
) -> DetectorReads:
    timing = optics.timing
    maximum = _adc_limits(timing, optics.camera.fpa, electronics.adc_max_dn_override)
    if isinstance(thermal_model, ImagerThermalModel) and thermal_model.camera is not optics.camera:
        raise ValueError("thermal model and simulation must use the same camera")
    signal, _ = optics.increments(field, sampling=sampling)
    if thermal_model is not None or temperatures is not None:
        background = optical_background(timing, thermal_model, temperatures)
        with np.errstate(over="raise"):
            signal += background.increment_e
    return _draw_native_reads(timing, signal, electronics, maximum, rng)


def _adc_limits(
    timing: ReadSchedule, fpa: FocalPlaneArray, override: int | None
) -> np.ndarray[tuple[int], np.dtype[np.uint32]]:
    if override is not None:
        return np.full(timing.read_ids.shape, override, dtype=np.uint32)
    pixels = timing.pixels
    limits = np.zeros(len(pixels.detectors), dtype=np.uint32)
    for i in np.unique(pixels.detector_index):
        detector_id = pixels.detectors[i]
        maximum = fpa.placement(detector_id).adc_max_dn
        if maximum is None:
            raise ValueError(f"installed ADC limit is unspecified for detector {detector_id!r}")
        limits[i] = maximum
    return limits[pixels.detector_index]


def _draw_native_reads(
    timing: ReadSchedule,
    signal: Float64Vector,
    electronics: ReadoutLaw,
    adc_limits: np.ndarray[tuple[int], np.dtype[np.uint32]],
    rng: Generator,
) -> DetectorReads:
    gain = _coefficient_vector(timing, electronics.gain_e_per_dn)
    offset = _coefficient_vector(timing, electronics.offset_dn)
    noise = _coefficient_vector(timing, electronics.read_noise_e_rms)
    well = _coefficient_vector(timing, electronics.full_well_e)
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

    with np.errstate(over="raise"):
        mean = signal + dark_increments(timing, electronics.dark_rate_e_s)
    order = timing._read_order[np.isfinite(mean[timing._read_order])]
    draws = np.full(mean.shape, np.nan, dtype=np.float64)
    draws[order] = rng.poisson(mean[order])
    accumulated = cumulative_charge(timing, draws)
    dn = np.zeros(mean.shape, dtype=np.uint32)
    received = (
        np.isfinite(accumulated)
        & np.isfinite(gain)
        & np.isfinite(offset)
        & np.isfinite(noise)
        & np.isfinite(well)
    )
    flags = np.full(mean.shape, ReadFlag.MODEL_UNAVAILABLE, dtype=np.uint32)
    ready = timing._read_order[received[timing._read_order]]
    flags[ready] = 0
    collected = np.minimum(accumulated[ready], well[ready]) + rng.normal(0.0, noise[ready])
    with np.errstate(over="raise", invalid="raise"):
        analogue_dn = collected / gain[ready] + offset[ready]
    maximum = adc_limits[ready]
    dn[ready] = np.rint(np.clip(analogue_dn, 0, maximum)).astype(np.uint32)
    flags[ready[accumulated[ready] >= well[ready]]] |= np.uint32(ReadFlag.SATURATED_WELL)
    flags[ready[analogue_dn < 0]] |= np.uint32(ReadFlag.ADC_LOW_CLIP)
    flags[ready[analogue_dn > maximum]] |= np.uint32(ReadFlag.ADC_HIGH_CLIP)
    return DetectorReads(timing, dn, received, flags)


def _coefficient_vector(timing: ReadSchedule, law: ScalarLaw) -> Float64Vector:
    values = np.full(timing.read_ids.size, np.nan, dtype=np.float64)
    for i in range(values.size):
        value = evaluate_scalar(law, timing, i)
        if value is not None:
            values[i] = value
    return values


def _validate_read_noise(read_noise_electrons: float) -> None:
    if not isfinite(read_noise_electrons) or read_noise_electrons < 0:
        raise ValueError("read_noise_electrons must be finite and nonnegative")
