"""Plan detector collection and optical openings, and retain effective read timing."""

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.image import PixelAddresses
from orsia_foundations.radiometry import PredictionStatus
from orsia_foundations.time import validate_utc_epoch
from orsia_foundations.timebase import OpticalWindows

from ..camera.components import FocalPlaneArray, PixelAddress

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from datetime import datetime

    from numpy.typing import NDArray

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, MaskVector, UInt8Vector

    from ..camera.components import Detector


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ShutterSchedule:
    """Global optical openings in elapsed SI seconds, independent of detector timing.

    `bounds_s` is a native float64 array (W, 2) of ordered, nonoverlapping, half-open
    intervals, each finite and of positive duration. None means permanently open; an empty
    array means permanently closed. `transmittance`, when supplied, is a native float64
    (W,) array in (0, 1], multiplying the camera's optical response in each interval.
    With None, each opening transmits fully. The record owns read-only copies.
    """

    bounds_s: NDArray[np.float64] | None = None
    transmittance: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        bounds = self.bounds_s
        if bounds is None:
            if self.transmittance is not None:
                raise ValueError("transmittance requires explicit shutter bounds")
            return
        _validate_accumulation(bounds, bounds.shape[0] if bounds.ndim else 0)
        if np.any(bounds[:-1, 1] > bounds[1:, 0]):
            raise ValueError("shutter openings must be ordered and nonoverlapping")
        object.__setattr__(self, "bounds_s", _readonly(bounds))
        if self.transmittance is not None:
            _validate_transmittance(self.transmittance, (bounds.shape[0],))
            if np.any(self.transmittance == 0):
                raise ValueError("an optical opening must have positive transmittance")
            object.__setattr__(self, "transmittance", _readonly(self.transmittance))

    def open_intervals(self, start_s: float, stop_s: float) -> NDArray[np.float64]:
        """Clip the global shutter openings to a half-open interval.

        Returns:
            A new float64 (W, 2) array of nonempty clipped intervals.

        Raises:
            ValueError: The query bounds are nonfinite, unordered or span an infinite duration.
        """
        if not (isfinite(stop_s - start_s) and start_s <= stop_s):
            raise ValueError("shutter query must have finite, ordered bounds")
        if self.bounds_s is None:
            bounds = np.array([[start_s, stop_s]], dtype=np.float64)
        else:
            bounds = np.clip(self.bounds_s, start_s, stop_s)
        return bounds[bounds[:, 0] < bounds[:, 1]]


@dataclass(frozen=True, slots=True, kw_only=True)
class ScheduledRead:
    """Identify one planned reading of accumulated detector charge.

    Attributes:
        read_id: Signed 64-bit integer identifying the read within the acquisition.
        read_time_s: Finite time at which the detector reads the charge, in elapsed SI
            seconds from the acquisition epoch.
    """

    read_id: int
    read_time_s: float

    def __post_init__(self) -> None:
        if not -(2**63) <= index(self.read_id) < 2**63:
            raise ValueError("read_id must fit in signed int64")
        if not isfinite(self.read_time_s):
            raise ValueError("read_time_s must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class CollectionCycle:
    """One pixel's collection and ordered reads without an intervening reset.

    Times are in elapsed SI seconds from the acquisition epoch. Dark charge continues to
    accumulate from reset until each read, even after light collection stops. A destructive
    read must be last; any subsequent read after a reset belongs to a new cycle.

    Attributes:
        pixel: Detector and zero-based physical row and column.
        reset_end_s: End of reset and start of collection.
        reads: Nonempty tuple of reads, strictly increasing in time and strictly after reset.
        collection_stop_s: End of light collection, between reset and the final read.
            `None` uses the final read time.
    """

    pixel: PixelAddress
    reset_end_s: float
    reads: tuple[ScheduledRead, ...]
    collection_stop_s: float | None = None

    def __post_init__(self) -> None:
        reads = tuple(self.reads)
        if not reads:
            raise ValueError("a collection cycle requires at least one read")
        if not (
            self.reset_end_s < reads[0].read_time_s
            and isfinite(reads[-1].read_time_s - self.reset_end_s)
            and all(a.read_time_s < b.read_time_s for a, b in pairwise(reads))
        ):
            raise ValueError("reads must be ordered after reset with finite durations")
        stop = self.collection_stop_s
        if stop is not None and not self.reset_end_s <= stop <= reads[-1].read_time_s:
            raise ValueError("collection_stop_s must be between reset and the final read")
        object.__setattr__(self, "reads", reads)

    @property
    def light_stop_s(self) -> float:
        """Return the end of light collection, which defaults to the final read time."""
        return (
            self.reads[-1].read_time_s if self.collection_stop_s is None else self.collection_stop_s
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DetectorSchedule:
    """Collection cycles in caller order, with unique read IDs and no overlapping pixel cycles."""

    cycles: tuple[CollectionCycle, ...]

    def __post_init__(self) -> None:
        cycles = tuple(self.cycles)
        read_ids = {read.read_id for cycle in cycles for read in cycle.reads}
        if len(read_ids) != sum(len(cycle.reads) for cycle in cycles):
            raise ValueError("read IDs must be unique within an acquisition")
        ordered = sorted(cycles, key=lambda cycle: (cycle.pixel, cycle.reset_end_s))
        if any(
            a.pixel == b.pixel and a.reads[-1].read_time_s > b.reset_end_s
            for a, b in pairwise(ordered)
        ):
            raise ValueError("collection cycles on the same pixel must not overlap")
        object.__setattr__(self, "cycles", cycles)

    @classmethod
    def from_windows(
        cls,
        windows: Iterable[tuple[str, range, range]],
        timing: Callable[[PixelAddress], Iterable[CollectionCycle]],
    ) -> DetectorSchedule:
        """Call `timing` once per selected pixel, in window order then row/column order.

        Each window supplies a detector ID, a range of physical rows and a range of physical
        columns. Selections must not repeat a pixel address. The rule returns that pixel's cycles
        in the desired order, with caller-assigned read IDs. For electronic rolling shutter the
        rule can offset both reset and read times using the physical row index.

        Returns:
            Detector schedule containing the selected cycles.

        Raises:
            ValueError: Invalid or repeated pixels, unrelated cycles, or conflicting timing or IDs.
        """
        seen: set[PixelAddress] = set()
        cycles: list[CollectionCycle] = []
        for detector_id, rows, columns in windows:
            for row in rows:
                for col in columns:
                    pixel = PixelAddress(detector_id, row, col)
                    if pixel in seen:
                        raise ValueError("windows must select distinct pixels")
                    seen.add(pixel)
                    for cycle in timing(pixel):
                        if cycle.pixel != pixel:
                            raise ValueError("timing must return cycles for the selected pixel")
                        cycles.append(cycle)
        return cls(cycles=tuple(cycles))

    def state_at(self, pixel: PixelAddress, t_s: float) -> bool:
        """Query the detector state independently of the optical shutter.

        Returns:
            True if the pixel collects light at `t_s` (elapsed SI seconds), else False.
        """
        return any(
            cycle.pixel == pixel and cycle.reset_end_s <= t_s < cycle.light_stop_s
            for cycle in self.cycles
        )


def regular_frames(
    detector: Detector | FocalPlaneArray,
    start_s: float,
    stop_s: float,
    exposure_duration_s: float,
    *,
    frame_period_s: float | None = None,
    pixels: Iterable[tuple[int, int]] | Callable[[int], Iterable[tuple[int, int]]] | None = None,
) -> DetectorSchedule:
    """Schedule one simultaneous reset and one read per selected pixel in each full frame.

    Times are elapsed SI seconds from the acquisition epoch. Frame boundaries use the
    decimal representations of the inputs and round to float only for the schedule.

    Args:
        detector: Detector or FPA. Apply each selection to every placement.
        start_s: End of the first reset, possibly before the epoch.
        stop_s: Latest permitted read time. Omit any incomplete final frame.
        exposure_duration_s: Positive time from reset end to read, before shutter clipping.
        frame_period_s: Time between frame starts. Defaults to the exposure duration.
        pixels: Distinct zero-based (row, column) pairs for all frames, or a function
            called once per complete frame with its zero-based index. None selects the
            whole detector. An empty selection skips the frame without renumbering.

    Returns:
        Cycles in frame, row, column order, empty if no exposure fits. The read ID is
        the frame offset plus the row-major pixel offset across placements
        in FPA order, independent of the selection.

    Raises:
        TypeError: A pixel index is not integral.
        ValueError: Times are nonfinite or reversed, exposures are nonpositive,
            overlap or collapse at float precision, pixels are invalid or repeated,
            or a read ID exceeds signed int64.
    """
    period_s = exposure_duration_s if frame_period_s is None else frame_period_s
    if not (isfinite(stop_s - start_s) and start_s <= stop_s):
        raise ValueError("frame bounds must be finite and ordered")
    if not 0 < exposure_duration_s <= period_s < np.inf:
        raise ValueError("require finite 0 < exposure_duration_s <= frame_period_s")

    # Exact decimal arithmetic keeps adjacent endpoints identical and counts a frame
    # ending at the limit without admitting a frame beyond it through a tolerance.
    start, stop, duration, period = (
        Fraction(str(t)) for t in (start_s, stop_s, exposure_duration_s, period_s)
    )
    count = 1 + (stop - start - duration) // period
    if count == 0:
        return DetectorSchedule(cycles=())
    resets = (start + frame * period for frame in range(count))
    bounds = ((float(reset), float(reset + duration)) for reset in resets)
    return schedule_frames(detector, bounds, pixels)


def schedule_frames(
    detector: Detector | FocalPlaneArray,
    bounds_s: Iterable[tuple[float, float]],
    pixels: Iterable[tuple[int, int]] | Callable[[int], Iterable[tuple[int, int]]] | None,
) -> DetectorSchedule:
    """Expand complete frame bounds into detector cycles.

    Args:
        detector: Detector or FPA defining the pixel grids and read IDs.
        bounds_s: Reset and read times in elapsed seconds, in frame order.
        pixels: Selection per frame with the same conventions as `regular_frames`.

    Returns:
        One cycle per selected pixel, in frame, row, column order.
    Raises:
        TypeError: Nonintegral pixel index.
        ValueError: Invalid selection, cycle timing or read ID.
    """
    detectors = (
        tuple(p.detector for p in detector.placements)
        if isinstance(detector, FocalPlaneArray)
        else (detector,)
    )
    stride = sum(d.shape_rc[0] * d.shape_rc[1] for d in detectors)

    def select(request):
        selected = []
        offset = 0
        for d in detectors:
            rows, cols = d.shape_rc
            addresses = (
                _frame_pixels(d, request)
                if request is not None
                else (PixelAddress(d.detector_id, r, c) for r in range(rows) for c in range(cols))
            )
            selected.extend((pixel, offset + pixel.row * cols + pixel.col) for pixel in addresses)
            offset += rows * cols
        return selected

    fixed = [] if callable(pixels) else select(None if pixels is None else tuple(pixels))
    cycles: list[CollectionCycle] = []
    for frame, (reset_s, read_s) in enumerate(bounds_s):
        if reset_s == read_s:
            raise ValueError("exposure duration is too short at this time precision")
        selected = select(tuple(pixels(frame))) if callable(pixels) else fixed
        for pixel, position in selected:
            read_id = frame * stride + position
            read = ScheduledRead(read_id=read_id, read_time_s=read_s)
            cycles.append(CollectionCycle(pixel=pixel, reset_end_s=reset_s, reads=(read,)))
    return DetectorSchedule(cycles=tuple(cycles))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AcquisitionPlan:
    """One simulation's detector and optical chronologies, in SI seconds from a UTC epoch."""

    epoch: datetime
    detector: DetectorSchedule
    shutter: ShutterSchedule = field(default_factory=ShutterSchedule)

    def __post_init__(self) -> None:
        validate_utc_epoch(self.epoch)

    def resolve(self) -> ReadSchedule:
        """Intersect light collection with the optical openings before each read.

        Returns:
            Effective accumulation and optical timing in detector schedule order.
        """
        cycles = self.detector.cycles
        count = sum(len(cycle.reads) for cycle in cycles)
        ids = np.empty(count, dtype=np.int64)
        pixels: list[PixelAddress] = []
        accumulation = np.empty((count, 2), dtype=np.float64)
        light_stop = np.empty(count, dtype=np.float64)
        read_pairs = ((cycle, read) for cycle in cycles for read in cycle.reads)
        for i, (cycle, read) in enumerate(read_pairs):
            ids[i] = read.read_id
            pixels.append(cycle.pixel)
            accumulation[i] = (cycle.reset_end_s, read.read_time_s)
            light_stop[i] = cycle.light_stop_s
        start = accumulation[:, :1]
        upper = np.minimum(light_stop, accumulation[:, 1])[:, None]
        bounds = self.shutter.bounds_s
        optical = (
            np.stack((start, upper), axis=-1)
            if bounds is None
            else np.clip(bounds[None, :, :], start[..., None], upper[..., None])
        )
        transmission = self.shutter.transmittance
        labels = tuple(dict.fromkeys(pixel.detector_id for pixel in pixels))
        lookup = {name: i for i, name in enumerate(labels)}
        return ReadSchedule(
            epoch=self.epoch,
            read_ids=ids,
            pixels=PixelAddresses(
                np.array([pixel.rc for pixel in pixels], dtype=np.intp).reshape(count, 2),
                labels,
                np.array([lookup[pixel.detector_id] for pixel in pixels], dtype=np.intp),
                (),
                np.full(count, -1, dtype=np.intp),
            ),
            accumulation_bounds_s=accumulation,
            collection_stop_s=light_stop,
            windows=OpticalWindows(
                optical,
                None
                if transmission is None
                else np.where(optical[..., 0] < optical[..., 1], transmission, 0.0),
            ),
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReadSchedule:
    """Complete native read axis, including absent DN positions and explicit optical ports.

    Accumulation bounds are in SI seconds from `epoch`. Rows sharing a physical pixel and
    reset are ordered internally by read time, regardless of optional optical port labels.
    Independent detectors must have distinct IDs, even when their local coordinates coincide.
    The public fields always retain input order. `collection_stop_s` is a read-only
    float64 vector of cycle end times for optical collection, repeated per read in
    elapsed seconds. Omission means collection through the last read of each cycle.
    A selection preserves the original stop even if it omits the last read.
    """

    epoch: datetime
    read_ids: np.ndarray[tuple[int], np.dtype[np.int64]]
    pixels: PixelAddresses
    accumulation_bounds_s: FloatDenseMatrix[np.float64]
    windows: OpticalWindows
    collection_stop_s: Float64Vector | None = None
    _read_order: NDArray[np.int64] = field(init=False, repr=False)
    _previous_read: NDArray[np.int64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        validate_utc_epoch(self.epoch)
        ids, bounds, optical = self.read_ids, self.accumulation_bounds_s, self.windows.bounds_s
        _validate_read_ids(ids)
        if self.pixels.rc.shape[0] != ids.size:
            raise ValueError("pixels must contain one address per read ID")
        _validate_accumulation(bounds, ids.size)
        _validate_optical(optical, bounds)
        pixels = tuple(self.pixels.at(i) for i in range(ids.size))
        keys = tuple(PixelAddress(p.detector, p.row, p.col) for p in pixels)
        order, previous = _sequence(keys, bounds, optical, self.windows.transmittance)
        stop = self.collection_stop_s
        if stop is None:
            stop = bounds[:, 1].copy()
            for i in order[::-1]:
                if previous[i] >= 0:
                    stop[previous[i]] = stop[i]
        if stop.dtype != np.float64 or stop.shape != ids.shape:
            raise ValueError("collection_stop_s must be float64 on the read axis")
        shared = previous >= 0
        if (
            not np.all(np.isfinite(stop) & (stop >= bounds[:, 0]))
            or np.any(stop[shared] != stop[previous[shared]])
            or np.any((optical[..., 0] < optical[..., 1]) & (optical[..., 1] > stop[:, None]))
        ):
            raise ValueError("collection stop must be consistent with the cycle and openings")
        object.__setattr__(self, "collection_stop_s", _readonly(stop))
        object.__setattr__(self, "read_ids", _readonly(ids))
        object.__setattr__(self, "accumulation_bounds_s", _readonly(bounds))
        object.__setattr__(self, "_read_order", order)
        object.__setattr__(self, "_previous_read", previous)

    @property
    def accumulation_durations_s(self) -> Float64Vector:
        """Elapsed time from end of reset to digitization for each read, in seconds."""
        start, stop = self.accumulation_bounds_s.T
        return stop - start

    def increment_windows(self) -> OpticalWindows:
        """Return optical support since the preceding read of each pixel cycle.

        Keep cumulative `windows` for charge simulation.

        Returns:
            Bounds in SI seconds and transmissions in full schedule order.
        """
        bounds = self.windows.bounds_s.copy()
        np.maximum(bounds, _increment_starts(self)[:, None, None], out=bounds)
        transmission = self.windows.transmittance
        if transmission is not None:
            transmission = np.where(bounds[:, :, 0] == bounds[:, :, 1], 0.0, transmission)
        return OpticalWindows(bounds, transmission)

    def select(
        self, selection: slice | np.ndarray[tuple[int], np.dtype[np.int64]] | MaskVector
    ) -> ReadSchedule:
        """Apply one selection to the complete aligned schedule axis.

        Returns:
            New schedule in selected order with the same epoch and label tables.
        Raises:
            ValueError: Invalid selection representation or duplicated positions.
            IndexError: A selected position lies outside the schedule.
        """
        if not isinstance(selection, slice):
            if not isinstance(selection, np.ndarray) or selection.ndim != 1:
                raise ValueError("selection must be a slice or a vector")
            if selection.dtype == np.bool_:
                if selection.shape != self.read_ids.shape:
                    raise ValueError("selection mask must match the read axis")
            elif selection.dtype != np.int64:
                raise ValueError("selection indices must be int64")
        pixels, windows = self.pixels, self.windows
        assert self.collection_stop_s is not None
        t = windows.transmittance
        return ReadSchedule(
            epoch=self.epoch,
            read_ids=self.read_ids[selection],
            accumulation_bounds_s=self.accumulation_bounds_s[selection],
            collection_stop_s=self.collection_stop_s[selection],
            pixels=PixelAddresses(
                pixels.rc[selection],
                pixels.detectors,
                pixels.detector_index[selection],
                pixels.ports,
                pixels.port_index[selection],
            ),
            windows=OpticalWindows(
                windows.bounds_s[selection], None if t is None else t[selection]
            ),
        )


def _frame_pixels(
    detector: Detector, pixels: Iterable[tuple[int, int]]
) -> tuple[PixelAddress, ...]:
    ordered = sorted(detector.validate_pixel(rc) for rc in pixels)
    if any(a == b for a, b in pairwise(ordered)):
        raise ValueError("a frame must select distinct pixels")
    return tuple(PixelAddress(detector.detector_id, row, col) for row, col in ordered)


def _sequence(
    keys: tuple[PixelAddress, ...],
    bounds: NDArray[np.float64],
    optical: NDArray[np.float64],
    transmission: NDArray[np.float64] | None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    start, stop = bounds.T
    order = np.array(
        sorted(range(len(keys)), key=lambda i: (keys[i], start[i], stop[i])), dtype=np.int64
    )
    earlier, later = order[:-1], order[1:]
    same_pixel = np.fromiter(
        (keys[a] == keys[b] for a, b in pairwise(order)), dtype=np.bool_, count=earlier.size
    )
    overlap = same_pixel & (start[later] < stop[earlier])
    earlier, later = earlier[overlap], later[overlap]
    if np.any((start[earlier] != start[later]) | (stop[earlier] == stop[later])):
        raise ValueError(
            "overlapping reads on a pixel require the same reset and distinct read times"
        )
    if earlier.size:
        if not _same_optics(
            optical[earlier],
            None if transmission is None else transmission[earlier],
            np.minimum(optical[later], stop[earlier, None, None]),
            None if transmission is None else transmission[later],
        ):
            raise ValueError("reads sharing a reset must agree on their common optical history")
    previous = np.full(len(keys), -1, dtype=np.int64)
    previous[later] = earlier
    return _readonly(order), _readonly(previous)


def _same_optics(
    a: NDArray[np.float64],
    a_transmission: NDArray[np.float64] | None,
    b: NDArray[np.float64],
    b_transmission: NDArray[np.float64] | None,
) -> bool:
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        lweights = None if a_transmission is None else a_transmission[i]
        rweights = None if b_transmission is None else b_transmission[i]
        if _merged_windows(left, lweights) != _merged_windows(right, rweights):
            return False
    return True


def _merged_windows(
    bounds: NDArray[np.float64],
    transmission: NDArray[np.float64] | None,
) -> list[tuple[float, float, float]]:
    windows: list[tuple[float, float, float]] = []
    for i, (a, b) in enumerate(bounds):
        if a == b:
            continue
        start, stop = float(a), float(b)
        weight = 1.0 if transmission is None else float(transmission[i])
        if windows and windows[-1][1] == start and windows[-1][2] == weight:
            windows[-1] = windows[-1][0], stop, weight
        else:
            windows.append((start, stop, weight))
    return windows


def accumulate_read_increments(
    timing: ReadSchedule,
    values: Float64Vector | FloatDenseMatrix[np.float64],
    codes: UInt8Vector,
    needed: MaskVector | None = None,
) -> None:
    """Sum increments since reset in place, carrying the first non-valid code forward.

    Raises:
        ValueError: A cumulative integral overflows.
    """
    for i in timing._read_order:
        prev = timing._previous_read[i]
        if prev < 0 or (needed is not None and not needed[i]):
            continue
        if codes[prev] != PredictionStatus.VALID:
            codes[i] = codes[prev]
            values[i] = np.nan
        elif codes[i] == PredictionStatus.VALID:
            with np.errstate(over="ignore"):
                values[i] += values[prev]
            if not np.isfinite(values[i]).all():
                raise ValueError("cumulative optical integral overflowed")


def _increment_starts(timing: ReadSchedule) -> NDArray[np.float64]:
    start, stop = timing.accumulation_bounds_s.T
    previous = timing._previous_read
    return np.where(previous < 0, start, stop[previous])


def _validate_read_ids(read_ids: NDArray[np.int64]) -> None:
    if read_ids.dtype != np.int64:
        raise TypeError("read_ids must be native int64")
    if read_ids.ndim != 1 or np.unique(read_ids).size != read_ids.size:
        raise ValueError("read_ids must be a 1D array of unique IDs")


def _validate_accumulation(bounds: NDArray[np.float64], count: int) -> None:
    if bounds.dtype != np.float64:
        raise TypeError("accumulation bounds must be native float64")
    if bounds.shape != (count, 2):
        raise ValueError("accumulation bounds must contain one pair per entry")
    with np.errstate(over="ignore", invalid="ignore"):
        duration = bounds[:, 1] - bounds[:, 0]
    if not np.all(np.isfinite(duration) & (duration > 0)):
        raise ValueError("accumulation bounds must give finite positive durations")


def _validate_optical(optical: NDArray[np.float64], accumulation: NDArray[np.float64]) -> None:
    if optical.shape[0] != accumulation.shape[0]:
        raise ValueError("optical windows must align to the read axis")
    start, stop = optical[..., 0], optical[..., 1]
    if not np.all((accumulation[:, :1] <= start) & (start <= stop) & (stop <= accumulation[:, 1:])):
        raise ValueError("optical windows must have ordered bounds inside accumulation")


def _validate_transmittance(values: NDArray[np.float64], shape: tuple[int, ...]) -> None:
    if values.dtype != np.float64 or values.shape != shape:
        raise ValueError("transmittance must be float64 and match the window shape")
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError("transmittance must lie in [0, 1]")


def _readonly[T: np.generic](array: NDArray[T]) -> NDArray[T]:
    snapshot = array.copy()
    snapshot.setflags(write=False)
    return snapshot
