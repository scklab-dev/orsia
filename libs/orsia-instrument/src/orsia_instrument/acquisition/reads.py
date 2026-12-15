"""Represent raw pixel values and calibrated values for all scheduled reads."""

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import TYPE_CHECKING, Protocol

import numpy as np

from orsia_foundations.measurement import MeasurementResponse, MeasurementSpace
from orsia_foundations.precision import require_float_dtype

from .read_charge import evaluate_scalar

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import Float64Vector, FloatVector, MaskVector, UInt8Vector
    from orsia_foundations.covariance import Covariance
    from orsia_foundations.indexing import Positions
    from orsia_foundations.time import TimeInterval

    from .read_charge import ScalarLaw
    from .scheduling import ReadSchedule


class ReadFlag(IntFlag):
    """Independent flags encoded as bits on the read axis."""

    NONE = 0
    SATURATED_WELL = 1
    ADC_LOW_CLIP = 2
    ADC_HIGH_CLIP = 4
    SUSPECT = 8
    MODEL_UNAVAILABLE = 16


class MeasurementStatus(IntEnum):
    """Availability or support status; a separate mask establishes admission."""

    VALID = 0
    MISSING_READ = 1
    SATURATED = 2
    MISSING_CALIBRATION = 3
    INVALID_SENSITIVITY = 4
    NO_CONTRIBUTION = 5
    INCOMPLETE_SUPPORT = 6
    INVALID_GEOMETRY = 7
    NO_OPENING = 8
    OUTSIDE_DOMAIN = 9
    SOURCE_GAP = 10
    MASKED_SOURCE = 11
    AMBIGUOUS = 12
    UNPLACED = 13
    UNKNOWN_STATE = 14
    STATE_MISMATCH = 15
    REGISTRATION_FAILED = 16
    RECONSTRUCTION_FAILED = 17


@dataclass(frozen=True, slots=True, eq=False)
class DetectorReads:
    """Raw pixel values in digital numbers (DN) and flags, both stored as uint32.

    Arrays retain read-only snapshots, aligned with the full `timing` schedule.
    Where `received` is false, `dn` holds a placeholder. A received zero is a measurement.
    """

    timing: ReadSchedule
    dn: np.ndarray[tuple[int], np.dtype[np.uint32]]
    received: MaskVector
    flags: np.ndarray[tuple[int], np.dtype[np.uint32]]

    def __post_init__(self) -> None:
        shape = self.timing.read_ids.shape
        _require_vector(self.dn, np.uint32, shape, "dn")
        _require_vector(self.received, np.bool_, shape, "received")
        _require_flags(self.flags, shape)
        for name in ("dn", "received", "flags"):
            object.__setattr__(self, name, _snapshot(getattr(self, name)))


@dataclass(frozen=True, slots=True, eq=False)
class ReadSensitivity:
    """Electrons per unit of a declared quantity on one exact native read schedule.

    `validity` is a closed calibration interval. The convention describes the reference
    radiance used to determine the sensitivity. `electrons_per_unit` is a read-only float64
    snapshot in schedule order: NaN is unknown; finite nonpositive values are unusable.
    """

    timing: ReadSchedule
    validity: TimeInterval
    quantity: str
    unit: str
    convention: str
    electrons_per_unit: Float64Vector
    space: MeasurementSpace = field(init=False)

    def __post_init__(self) -> None:
        if self.validity.epoch != self.timing.epoch:
            raise ValueError("sensitivity validity and read schedule must share a UTC epoch")
        if not isinstance(self.convention, str) or not self.convention:
            raise ValueError("a sensitivity convention must be supplied")
        shape = self.timing.read_ids.shape
        _require_vector(self.electrons_per_unit, np.float64, shape, "sensitivity")
        if np.isinf(self.electrons_per_unit).any():
            raise ValueError("sensitivity must be finite or unknown (NaN)")
        object.__setattr__(
            self, "space", MeasurementSpace(("read",), shape, self.quantity, self.unit)
        )
        object.__setattr__(self, "electrons_per_unit", _snapshot(self.electrons_per_unit))

    @classmethod
    def resolve(
        cls,
        timing: ReadSchedule,
        law: ScalarLaw,
        *,
        validity: TimeInterval,
        quantity: str = "radiance",
        unit: str = "W m^-2 sr^-1 nm^-1",
        convention: str,
    ) -> ReadSensitivity:
        """Evaluate a constant or per-read law once, at open reads inside the interval.

        Returns:
            A sensitivity shared by calibration and prediction, with NaN for unknown or
            unevaluated reads. The interval is tested at the read time. By default
            the law gives electrons per unit spectral radiance in W m^-2 sr^-1 nm^-1.
        Raises:
            ValueError: Epochs differ or a supplied coefficient is nonfinite.
        """
        if validity.epoch != timing.epoch:
            raise ValueError("sensitivity validity and read schedule must share a UTC epoch")
        stop = timing.accumulation_bounds_s[:, 1]
        windows = timing.windows.bounds_s
        open_read = np.any(windows[..., 0] < windows[..., 1], axis=1)
        eligible = open_read & (stop >= validity.start_s) & (stop <= validity.stop_s)
        scale = np.full(stop.shape, np.nan, dtype=np.float64)
        for i in np.flatnonzero(eligible):
            value = evaluate_scalar(law, timing, int(i))
            if value is not None:
                scale[i] = value
        return cls(timing, validity, quantity, unit, convention, scale)


class ReadResponse(MeasurementResponse, Protocol):
    """Predict native measurements using the declared immutable read sensitivity."""

    @property
    def sensitivity(self) -> ReadSensitivity:
        """The exact read axis and normalization used by the prediction."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class CalibratedReads:
    """Calibrated readings on the full schedule, with independent response and error capabilities.

    Values, admission mask, flags, status and any signed bias are read-only snapshots.
    The covariance provider accepts positions on this native axis. A response, when supplied,
    must share the exact sensitivity record and schedule used to calibrate these values.
    """

    timing: ReadSchedule
    quantity: str
    unit: str
    values: Float64Vector
    valid: MaskVector
    flags: np.ndarray[tuple[int], np.dtype[np.uint32]]
    status: UInt8Vector
    native_bias: FloatVector | None = None
    covariance_provider: Callable[[Positions], Covariance | None] | None = None
    response: ReadResponse | None = None
    sensitivity: ReadSensitivity | None = None

    def __post_init__(self) -> None:
        shape = self.timing.read_ids.shape
        space = MeasurementSpace(("read",), shape, self.quantity, self.unit)
        _require_vector(self.values, np.float64, shape, "values")
        _require_vector(self.valid, np.bool_, shape, "valid")
        _require_flags(self.flags, shape)
        _require_vector(self.status, np.uint8, shape, "status")
        if np.any(self.status > MeasurementStatus.UNPLACED):
            raise ValueError("unsupported measurement status code")
        if not np.isfinite(self.values[self.valid]).all():
            raise ValueError("admitted read values must be finite")
        if self.native_bias is not None:
            require_float_dtype(self.native_bias.dtype)
            if self.native_bias.shape != shape or not np.isfinite(self.native_bias).all():
                raise ValueError("native bias must be a finite vector in read order")
            object.__setattr__(self, "native_bias", _snapshot(self.native_bias))
        if self.sensitivity is not None:
            if self.sensitivity.timing is not self.timing or self.sensitivity.space != space:
                raise ValueError("sensitivity must match the calibrated read schedule and units")
        if self.response is not None:
            if (
                self.sensitivity is None
                or getattr(self.response, "sensitivity", None) is not self.sensitivity
            ):
                raise ValueError("response must share the sensitivity of the calibrated reads")
            if self.response.space != space:
                raise ValueError("response space must match the calibrated read axis and units")
            _require_vector(self.response.domain, np.bool_, shape, "response domain")
        for name in ("values", "valid", "flags", "status"):
            object.__setattr__(self, name, _snapshot(getattr(self, name)))


def _require_vector(
    array: np.ndarray, dtype: type[np.generic], shape: tuple[int, ...], name: str
) -> None:
    if not isinstance(array, np.ndarray) or array.dtype != dtype or array.shape != shape:
        raise ValueError(f"{name} must be a {dtype.__name__} vector aligned to the read axis")


def _require_flags(array: np.ndarray, shape: tuple[int, ...]) -> None:
    _require_vector(array, np.uint32, shape, "flags")
    allowed = np.uint32(sum(ReadFlag))
    if np.any(array & ~allowed):
        raise ValueError("unsupported read flag bit")


def _snapshot[A: np.ndarray](array: A) -> A:
    result = array.copy(order="C")
    result.flags.writeable = False
    return result
