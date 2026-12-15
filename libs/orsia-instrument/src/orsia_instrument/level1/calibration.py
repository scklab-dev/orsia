"""Calibrate native DN from scalar coefficients without a scene or instrument pose."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from ..acquisition.read_charge import cumulative_charge, dark_increments, evaluate_scalar
from ..acquisition.reads import CalibratedReads, MeasurementStatus, ReadFlag
from ..simulation.thermal import optical_background

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import Float64Vector, FloatVector, MaskVector
    from orsia_foundations.covariance import Covariance
    from orsia_foundations.indexing import Positions

    from ..acquisition.read_charge import ScalarLaw
    from ..acquisition.reads import DetectorReads, ReadSensitivity
    from ..simulation.thermal import OpticalBackground, ThermalModel


@dataclass(frozen=True, slots=True)
class RadiometricCalibration[T = None]:
    """Linear conversion over the validity interval of the shared read sensitivity.

    Attributes:
        sensitivity: Electrons per output unit for each read.
        gain_e_per_dn: Conversion gain in electrons per DN.
        offset_dn: Electronic offset in DN.
        dark_rate_e_s: Mean dark current in electrons per second.
        error_model: Optional bias and covariance provider factory. Receives raw reads,
            read-only calibrated values and admission mask, and the estimated background.
        thermal_model: Optical rate law for correction, independent of simulation.
    """

    sensitivity: ReadSensitivity
    gain_e_per_dn: ScalarLaw
    offset_dn: ScalarLaw
    dark_rate_e_s: ScalarLaw
    error_model: (
        Callable[
            [DetectorReads, Float64Vector, MaskVector, OpticalBackground],
            tuple[FloatVector | None, Callable[[Positions], Covariance | None] | None],
        ]
        | None
    ) = None
    thermal_model: ThermalModel[T] | None = None


def calibrate[T](
    raw: DetectorReads, cal: RadiometricCalibration[T], *, temperatures: T | None = None
) -> CalibratedReads:
    """Calibrate the raw pixel values in `raw.dn` using `cal`.

    Calibration subtracts the mean dark charge and optical background.

    Supply `temperatures` exactly when `cal.thermal_model` is set. The model uses
    these estimates for all reads, including increments preceding missing samples.

    Returns:
        Calibrated values, admission and status, without a scene-dependent response.
    Raises:
        ValueError: Read schedules differ or a supplied calibration coefficient is invalid.
    """
    timing = raw.timing
    sensitivity = cal.sensitivity
    if timing is not sensitivity.timing:
        raise ValueError("raw reads and sensitivity must use the same read schedule")
    inside = (timing.accumulation_bounds_s[:, 0] >= sensitivity.validity.start_s) & (
        timing.accumulation_bounds_s[:, 1] <= sensitivity.validity.stop_s
    )

    def rate(schedule, i):
        return evaluate_scalar(cal.dark_rate_e_s, schedule, i) if inside[i] else None

    dark = cumulative_charge(timing, dark_increments(timing, rate))
    background = optical_background(timing, cal.thermal_model, temperatures)
    windows = timing.windows.bounds_s
    open_read = np.any(windows[..., 0] < windows[..., 1], axis=1)
    values = np.full(raw.dn.shape, np.nan, dtype=np.float64)
    status = np.full(raw.dn.shape, MeasurementStatus.MISSING_READ, dtype=np.uint8)
    status[raw.received] = MeasurementStatus.MISSING_CALIBRATION
    clipped = (
        raw.flags & int(ReadFlag.SATURATED_WELL | ReadFlag.ADC_LOW_CLIP | ReadFlag.ADC_HIGH_CLIP)
    ) != 0
    status[raw.received & clipped] = MeasurementStatus.SATURATED
    candidates = raw.received & ~clipped & inside & np.isfinite(dark)
    status[candidates & ~open_read] = MeasurementStatus.NO_OPENING
    for i in np.flatnonzero(candidates & open_read):
        value, code = _convert(raw, cal, int(i), float(dark[i]) + float(background.cumulative_e[i]))
        values[i], status[i] = value, code
    valid = status == MeasurementStatus.VALID
    values.flags.writeable = False
    valid.flags.writeable = False
    bias, provider = (
        (None, None) if cal.error_model is None else cal.error_model(raw, values, valid, background)
    )
    return CalibratedReads(
        timing,
        sensitivity.quantity,
        sensitivity.unit,
        values,
        valid,
        raw.flags,
        status,
        native_bias=bias,
        covariance_provider=provider,
        sensitivity=sensitivity,
    )


def _convert[T](
    raw: DetectorReads, cal: RadiometricCalibration[T], i: int, correction_e: float
) -> tuple[float, MeasurementStatus]:
    gain = evaluate_scalar(cal.gain_e_per_dn, raw.timing, i)
    offset = evaluate_scalar(cal.offset_dn, raw.timing, i)
    sensitivity = float(cal.sensitivity.electrons_per_unit[i])
    if gain is None or offset is None or not isfinite(sensitivity):
        return np.nan, MeasurementStatus.MISSING_CALIBRATION
    if gain <= 0:
        raise ValueError("calibration gain must be positive")
    if sensitivity <= 0:
        return np.nan, MeasurementStatus.INVALID_SENSITIVITY
    value = (gain * (int(raw.dn[i]) - offset) - correction_e) / sensitivity
    if not isfinite(value):
        return np.nan, MeasurementStatus.INVALID_SENSITIVITY
    return value, MeasurementStatus.VALID
