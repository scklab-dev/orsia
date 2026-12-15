"""Integrate optical background on the detector timeline and interpolate rate tables."""

from bisect import bisect_left
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import product
from math import fsum, isfinite, pi, prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import numpy as np

from orsia_foundations.constants import LIGHT_SPEED_M_S, SECOND_RADIATION_CONSTANT_CM_K
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.indexing import checked_positions

from ..acquisition.read_charge import cumulative_charge
from ..acquisition.scheduling import _increment_starts
from ..camera.components import PixelAddress, require_spectral_fraction, spectral_fraction
from ..filters.mosaic import FilterMosaic
from ..filters.optical_filter import optical_filter_knots
from ..optics.filter_based import pointwise_filter_fraction
from ..optics.fixed_filter import FixedFilterOptics
from ..optics.linear_variable_filter import LinearVariableFilterOptics

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix
    from orsia_foundations.indexing import Positions
    from orsia_foundations.precision import Float, FloatArray

    from ..acquisition.reads import ReadSensitivity
    from ..acquisition.scheduling import ReadSchedule
    from ..camera.components import DetectorPlacement
    from ..camera.model import GenericCamera
    from ..filters.linear_variable import LinearVariableFilter


class ShutterState(Enum):
    """Binary shutter state during optical collection."""

    OPEN = auto()
    CLOSED = auto()


class ThermalModel[T](Protocol):
    """Describe a stationary optical background at acquisition temperatures of type T."""

    def rate_e_s(self, pixel: PixelAddress, shutter: ShutterState, temperatures: T) -> float:
        """Return the finite nonnegative total rate in electrons/s for this pixel and state.

        Exclude the scene and dark current. Raise ValueError for unsupported conditions.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class OpticalBackground:
    """Mean optical background before saturation or read noise.

    Attributes:
        timing: Original native schedule.
        increment_e: Read-only float64 snapshot, electrons since the previous read or reset.
        cumulative_e: Read-only float64 totals since reset, also in native read order.
    """

    timing: ReadSchedule
    increment_e: Float64Vector
    cumulative_e: Float64Vector = field(init=False)

    def __post_init__(self) -> None:
        values = self.increment_e
        if (
            values.dtype != np.float64
            or values.shape != self.timing.read_ids.shape
            or not np.all(np.isfinite(values) & (values >= 0))
        ):
            raise ValueError("background increments must be finite nonnegative float64 per read")
        owned = values.copy()
        total = cumulative_charge(self.timing, owned)
        owned.flags.writeable = total.flags.writeable = False
        object.__setattr__(self, "increment_e", owned)
        object.__setattr__(self, "cumulative_e", total)

    def radiance_covariance(
        self, sensitivity: ReadSensitivity, positions: Positions
    ) -> FloatDenseMatrix[np.float64]:
        """Compute the background shot-noise contribution for selected admitted reads.

        Args:
            sensitivity: Electrons per radiance unit on the original schedule.
            positions: Distinct native read positions in the desired order.
        Returns:
            Fresh float64 square matrix in squared radiance units. Can be singular.
        Raises:
            ValueError: Incompatible schedule, invalid positions or invalid sensitivity.
        """
        t = self.timing
        if sensitivity.timing is not t:
            raise ValueError("background and sensitivity must share the same schedule")
        rows = checked_positions(positions, t.read_ids.size)
        scale = sensitivity.electrons_per_unit[rows]
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("selected sensitivities must be finite and positive")
        roots = np.empty(t.read_ids.size, dtype=np.intp)
        for i in t._read_order:
            previous = t._previous_read[i]
            roots[i] = i if previous < 0 else roots[previous]
        shared = roots[rows, None] == roots[rows]
        charge = self.cumulative_e[rows]
        with np.errstate(over="raise"):
            return np.where(shared, np.minimum.outer(charge, charge), 0.0) / scale[:, None] / scale


def optical_background[T](
    timing: ReadSchedule,
    thermal_model: ThermalModel[T] | None = None,
    temperatures: T | None = None,
) -> OpticalBackground:
    """Integrate a stationary background over open and closed collection intervals.

    Args:
        timing: Native schedule including collection stops.
        thermal_model: Rate law, or None to disable the optical background.
        temperatures: One acquisition state, required exactly when a model is supplied.
    Returns:
        Mean increments and cumulative charges in original read order.
    Raises:
        ValueError: Incomplete inputs, nonbinary shutter, unsupported conditions or invalid rate.
    """
    values = np.zeros(timing.read_ids.size, dtype=np.float64)
    if thermal_model is None and temperatures is None:
        return OpticalBackground(timing, values)
    if thermal_model is None or temperatures is None:
        raise ValueError("thermal_model and temperatures must be supplied together")
    trans = timing.windows.transmittance
    if trans is not None and np.any((trans > 0) & (trans < 1)):
        raise ValueError("thermal integration requires a binary shutter")
    assert timing.collection_stop_s is not None
    ends = np.minimum(timing.collection_stop_s, timing.accumulation_bounds_s[:, 1])
    rates: dict[tuple[PixelAddress, ShutterState], float] = {}
    for i, start in enumerate(_increment_starts(timing)):
        if start >= ends[i]:
            continue
        p = timing.pixels.at(i)
        pixel = PixelAddress(p.detector, p.row, p.col)
        cursor = start
        # Sum gaps directly so adjacent windows never need a spurious closed-state rate.
        opened = closed = 0.0
        for lo, hi in timing.windows.bounds_s[i]:
            if hi <= cursor or hi == lo:
                continue
            closed += max(0.0, lo - cursor)
            opened += hi - max(lo, cursor)
            cursor = hi
        closed += ends[i] - cursor
        for state, duration in ((ShutterState.OPEN, opened), (ShutterState.CLOSED, closed)):
            if duration > 0:
                key = pixel, state
                if key not in rates:
                    rate = thermal_model.rate_e_s(pixel, state, temperatures)
                    if not isfinite(rate) or rate < 0:
                        raise ValueError("thermal rate must be finite and nonnegative")
                    rates[key] = rate
                values[i] += rates[key] * duration
    return OpticalBackground(timing, values)


def _check_temperature(value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError("temperatures must be finite and positive in kelvin")


@dataclass(frozen=True, slots=True, eq=False)
class TableTemperatures:
    """Acquisition temperatures for a rate table.

    Attributes:
        by_axis_K: Read-only snapshot of positive kelvin temperatures by axis name.
    """

    by_axis_K: Mapping[str, float]

    def __post_init__(self) -> None:
        for value in self.by_axis_K.values():
            _check_temperature(value)
        object.__setattr__(self, "by_axis_K", MappingProxyType(dict(self.by_axis_K)))


@dataclass(frozen=True, slots=True)
class ThermalRateSample:
    """One measured or computed total background rate, excluding dark current.

    Attributes:
        pixel: Physical detector address.
        shutter: Binary state.
        temperatures_K: Positive kelvin values in table axis order.
        rate_e_s: Mean electrons per second after quantum efficiency.
    """

    pixel: PixelAddress
    shutter: ShutterState
    temperatures_K: tuple[float, ...]
    rate_e_s: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "temperatures_K", tuple(self.temperatures_K))
        for value in self.temperatures_K:
            _check_temperature(value)
        if not isfinite(self.rate_e_s) or self.rate_e_s < 0:
            raise ValueError("thermal rate must be finite and nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class ThermalRateTable:
    """Interpolate total rates within complete rectilinear cells only.

    Attributes:
        temperature_axes: Ordered distinct names, independent of telemetry identifiers.
        samples: Nonempty tuple of unique nodes by physical pixel and shutter state.
    """

    temperature_axes: tuple[str, ...]
    samples: tuple[ThermalRateSample, ...]
    _groups: dict[tuple[PixelAddress, ShutterState], dict[tuple[float, ...], float]] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        axes = tuple(self.temperature_axes)
        if not axes or len(set(axes)) != len(axes) or not all(a.strip() for a in axes):
            raise ValueError("temperature axes must have distinct nonempty names")
        samples = tuple(self.samples)
        if not samples:
            raise ValueError("at least one thermal rate sample is required")
        groups: dict[tuple[PixelAddress, ShutterState], dict[tuple[float, ...], float]] = {}
        for sample in samples:
            nodes = groups.setdefault((sample.pixel, sample.shutter), {})
            point = sample.temperatures_K
            if len(point) != len(axes) or point in nodes:
                raise ValueError("expected one rate per unique temperature tuple in axis order")
            nodes[point] = sample.rate_e_s
        object.__setattr__(self, "temperature_axes", axes)
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "_groups", groups)

    def rate_e_s(
        self, pixel: PixelAddress, shutter: ShutterState, temperatures: TableTemperatures
    ) -> float:
        """Return electrons/s at the named temperatures for one pixel and state.

        Exact nodes use their stored value. Between nodes use multilinear interpolation.
        Extra temperature names are ignored.

        Returns:
            Mean background rate in electrons per second.
        Raises:
            ValueError: Missing axes, absent states, incomplete cells or extrapolation.
        """
        try:
            point = tuple(temperatures.by_axis_K[name] for name in self.temperature_axes)
        except KeyError as exc:
            raise ValueError(f"missing temperature axis {exc}") from exc
        nodes = self._groups.get((pixel, shutter))
        if nodes is None:
            raise ValueError(f"missing thermal samples for {pixel} and {shutter}")
        if point in nodes:
            return nodes[point]
        brackets = [_bracket(sorted({p[i] for p in nodes}), x) for i, x in enumerate(point)]
        terms = []
        for corner in product(*brackets):
            key = tuple(x for x, _ in corner)
            if key not in nodes:
                raise ValueError("temperature combination outside sampled domain: incomplete cell")
            terms.append(nodes[key] * prod(weight for _, weight in corner))
        return fsum(terms)


def _bracket(axis: list[float], value: float) -> tuple[tuple[float, float], ...]:
    i = bisect_left(axis, value)
    if i < len(axis) and axis[i] == value:
        return ((value, 1.0),)
    if i == 0 or i == len(axis):
        raise ValueError("temperature outside sampled domain")
    lo, hi = axis[i - 1], axis[i]
    weight = (value - lo) / (hi - lo)
    return ((lo, 1 - weight), (hi, weight))


@dataclass(frozen=True, slots=True)
class ImagerTemperatures:
    """Isothermal components during an acquisition.

    Attributes:
        objective_K: Objective temperature in kelvin.
        shutter_K: Shutter temperature in kelvin.
        filter_K: Filter temperature in kelvin.
    """

    objective_K: float
    shutter_K: float
    filter_K: float

    def __post_init__(self) -> None:
        for value in (self.objective_K, self.shutter_K, self.filter_K):
            _check_temperature(value)


@dataclass(frozen=True, slots=True)
class ComponentRates:
    """Detected electron rates after downstream transmission and quantum efficiency.

    Attributes:
        objective_e_s: Objective emission, zero with the shutter closed.
        shutter_e_s: Shutter emission, zero with the shutter retracted.
        filter_e_s: Filter emission, independent of shutter state.
    """

    objective_e_s: float
    shutter_e_s: float
    filter_e_s: float

    @property
    def total_e_s(self) -> float:
        """Return the mean rate in electrons per second from all three emitters."""
        return self.objective_e_s + self.shutter_e_s + self.filter_e_s


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ImagerThermalModel:
    """Integrate diffuse emission in a common cone over the full detector band.

    Attributes:
        camera: Retained fixed-filter or linear-variable-filter camera. Additional
            internal transmission is a nonemitting loss upstream of the shutter.
        projected_solid_angle_sr: Projected pupil solid angle at the pixel in steradians,
            constant or a stable function of physical address. Required on the image side.
        objective_emissivity: Absolute spectral fraction or constant for the objective.
        shutter_emissivity: Absolute spectral fraction or constant for the opaque blade.
        filter_emissivity: Per-pixel fraction or curve towards the detector, copied by key.
        detector_band_nm: Full sensitive vacuum wavelength interval for constant QE.
            For tabulated QE the QE curve defines the band. All curves use vacuum nm.
    """

    camera: GenericCamera[FixedFilterOptics | LinearVariableFilterOptics]
    projected_solid_angle_sr: float | Callable[[PixelAddress], float]
    objective_emissivity: SpectralCurve[Float] | float
    shutter_emissivity: SpectralCurve[Float] | float
    filter_emissivity: Mapping[PixelAddress, SpectralCurve[Float] | float]
    detector_band_nm: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.camera.instrument, (FixedFilterOptics, LinearVariableFilterOptics)):
            raise ValueError("thermal imager requires a fixed or linear variable filter")
        require_spectral_fraction(self.objective_emissivity, "objective emissivity")
        require_spectral_fraction(self.shutter_emissivity, "shutter emissivity")
        for value in self.filter_emissivity.values():
            require_spectral_fraction(value, "filter emissivity")
        object.__setattr__(
            self, "filter_emissivity", MappingProxyType(dict(self.filter_emissivity))
        )
        if self.detector_band_nm is not None:
            lo, hi = self.detector_band_nm
            if not 0 < lo < hi < np.inf:
                raise ValueError("detector band must be finite, positive and increasing")

    def rate_e_s(
        self, pixel: PixelAddress, shutter: ShutterState, temperatures: ImagerTemperatures
    ) -> float:
        """Compute the total rate for this pixel, state and acquisition temperatures.

        Returns:
            The sum of `component_rates` in electrons per second.
        """
        return self.component_rates(pixel, shutter, temperatures).total_e_s

    def component_rates(
        self, pixel: PixelAddress, shutter: ShutterState, temperatures: ImagerTemperatures
    ) -> ComponentRates:
        """Resolve each component's contribution to the pixel's total background.

        Args:
            pixel: Physical detector address.
            shutter: Retracted (open) or opaque (closed) blade.
            temperatures: Component temperatures for this acquisition.
        Returns:
            Three detected rates in electrons per second.
        Raises:
            ValueError: Invalid geometry, state, spectral coverage or integral.
        """
        placement = self.camera.fpa.placement(pixel.detector_id)
        detector = placement.detector
        detector.validate_pixel(pixel.rc)
        angle = self.projected_solid_angle_sr
        omega = angle(pixel) if callable(angle) else angle
        if not 0 < omega <= pi:
            raise ValueError("projected solid angle must be in (0, pi] sr")
        etendue = prod(detector.active_size_xy_m) * omega
        if pixel not in self.filter_emissivity:
            raise ValueError(f"missing filter emissivity for {pixel}")
        emissivity = self.filter_emissivity[pixel]
        qe = detector.quantum_efficiency
        band = self.detector_band_nm
        if isinstance(qe, SpectralCurve):
            band = float(qe.wavelength_nm[0]), float(qe.wavelength_nm[-1])
        if band is None:
            raise ValueError("constant QE requires an explicit detector band")
        instrument = self.camera.instrument
        transmission = instrument.internal_transmission
        knots, evaluate = _filter_response(instrument, placement, pixel)
        laws = (qe, transmission, self.objective_emissivity, self.shutter_emissivity, emissivity)
        waves, widths_m = _quadrature(band, laws, knots)
        weights = etendue * widths_m * spectral_fraction(qe, waves)
        wavelength_m = waves * 1e-9
        downstream = weights * evaluate(waves)
        if shutter is ShutterState.OPEN:
            objective = _detected_rate(
                wavelength_m,
                downstream
                * spectral_fraction(transmission, waves)
                * spectral_fraction(self.objective_emissivity, waves),
                temperatures.objective_K,
            )
            blade = 0.0
        elif shutter is ShutterState.CLOSED:
            objective = 0.0
            blade = _detected_rate(
                wavelength_m,
                downstream * spectral_fraction(self.shutter_emissivity, waves),
                temperatures.shutter_K,
            )
        else:
            raise ValueError("unknown shutter state")
        mounted = _detected_rate(
            wavelength_m, weights * spectral_fraction(emissivity, waves), temperatures.filter_K
        )
        rates = ComponentRates(objective, blade, mounted)
        if not isfinite(rates.total_e_s) or not 0 < etendue < np.inf:
            raise ValueError("unrepresentable thermal integral or pixel etendue")
        return rates


def _detected_rate(
    wavelength_m: Float64Vector, weights: Float64Vector, temperature_K: float
) -> float:
    # Planck radiance times lambda/(hc), in photons per s, m², sr and metre.
    with np.errstate(over="ignore", under="ignore"):
        x = (SECOND_RADIATION_CONSTANT_CM_K / 100) / wavelength_m / temperature_K
        photons = (2 * LIGHT_SPEED_M_S / wavelength_m**4) * np.exp(-x) / -np.expm1(-x)
    return float(weights @ photons)


def _quadrature(
    band: tuple[float, float],
    laws: tuple[SpectralCurve[Float] | float, ...],
    knots: tuple[FloatArray[Float], ...],
) -> tuple[Float64Vector, Float64Vector]:
    lo, hi = band
    breaks = [np.array(band, dtype=np.float64), *knots]
    for law in laws:
        if isinstance(law, SpectralCurve):
            grid = law.wavelength_nm
            if float(grid[0]) > lo or float(grid[-1]) < hi:
                raise ValueError("thermal curves must cover the full detector band")
            breaks.append(grid)
    # Limit the relative width of a smooth panel even on a very broad, flat band.
    count = int(np.ceil((np.log(hi) - np.log(lo)) / np.log(1.05))) + 1
    breaks.append(np.geomspace(lo, hi, count, dtype=np.float64))
    edges = np.unique(np.concatenate(breaks))
    edges = edges[(edges >= lo) & (edges <= hi)]
    half = np.diff(edges)[:, None] / 2
    nodes, weights = np.polynomial.legendre.leggauss(12)
    waves = (edges[:-1, None] + half * (1 + nodes)).ravel()
    waves.flags.writeable = False
    return waves, (half * (weights * 1e-9)).ravel()


def _filter_response(
    instrument: FixedFilterOptics | LinearVariableFilterOptics,
    placement: DetectorPlacement,
    pixel: PixelAddress,
) -> tuple[tuple[FloatArray[Float], ...], Callable[[Float64Vector], Float64Vector]]:
    lo, hi = placement.active_bounds_m(pixel.rc)
    if isinstance(instrument, LinearVariableFilterOptics):
        lvf = instrument.filter
        axis = lvf.axis_index
        first, last = lvf.shifted_knots(np.array([lo[axis], hi[axis]], dtype=np.float64))
        return (first, last), lambda waves: _average_lvf(lvf, first, last, waves)
    mounted = instrument.filter
    optical = mounted.filter_at(pixel.rc) if isinstance(mounted, FilterMosaic) else mounted
    footprint = instrument.registered_footprint(placement, pixel.rc)
    centre = np.mean(np.array([lo, hi], dtype=np.float64), axis=0, keepdims=True)
    centre.flags.writeable = False

    def evaluate(waves: Float64Vector) -> Float64Vector:
        fraction = pointwise_filter_fraction(
            optical, footprint, centre, waves, np.dtype(np.float64)
        )
        return np.broadcast_to(fraction, (1, waves.size))[0]

    return optical_filter_knots(optical, np.float64), evaluate


def _average_lvf(
    lvf: LinearVariableFilter, first: Float64Vector, last: Float64Vector, waves: Float64Vector
) -> Float64Vector:
    # A uniform emitting cone illuminates the active rectangle uniformly. At fixed
    # wavelength, average the piecewise-linear profile over the range of shifts.
    left, right = (first, last) if first[0] <= last[0] else (last, first)
    values = lvf.reference_transmission.values
    if waves[0] < right[0] or waves[-1] > left[-1]:
        raise ValueError("shifted filter must cover the detector band at both pixel edges")
    span = right[0] - left[0]
    if span == 0:
        return np.interp(waves, left, values)
    out = np.zeros_like(waves)
    for i, width in enumerate(np.diff(left)):
        low = np.clip(waves - right[i], 0, width)
        high = np.clip(waves - left[i], 0, width)
        fraction = (low + high) / (2 * width)
        out += ((1 - fraction) * values[i] + fraction * values[i + 1]) * (high - low) / span
    return out
