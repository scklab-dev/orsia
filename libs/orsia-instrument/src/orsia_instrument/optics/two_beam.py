"""Route two complementary two-beam images to one focal-plane array."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import ceil, floor, isfinite, pi
from operator import index
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray, FloatDType, require_float_dtype
from orsia_foundations.time import TimeInterval, validate_utc_epoch

from ..camera.components import require_spectral_fraction, spectral_fraction
from ..camera.projection import active_rectangle_m
from ..camera.psf import GaussianPSF, IdealPointImage, gaussian_pixel_fraction, image_transitions
from .model import (
    FieldWindow,
    OpticalCoverageError,
    PixelOpticalSupport,
    SpectralKnots,
    covered_wavelengths,
    expanded_slopes,
    intersect_wavelength_intervals,
    partition_axis,
    validate_coordinates,
    working_curve,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from datetime import datetime
    from typing import Self

    from orsia_foundations.arrays import MaskVector

    from ..camera.components import DetectorPlacement, EntranceOptics, FocalPlaneArray

_MAX_PARTITION_KNOTS = 100_000
type _Port = Literal["+", "-"]


@dataclass(frozen=True, slots=True, kw_only=True)
class InterferometerOutputPort:
    """Describe the detector projection and collection region of one output port.

    Attributes:
        row_bounds: Zero-based native row interval (start inclusive, stop exclusive).
        column_bounds: Zero-based native column interval (start inclusive, stop exclusive).
        optical_axis_rc: Continuous native (row, column) image of the objective's optical axis.
            The axis image need not lie inside the collection region.
        magnification_xy: Signed nonzero dimensionless scales from the common ideal focal plane
            to detector metres along increasing column and row. A negative scale flips that axis.
        optical_psf: Point image or retained Gaussian blur in the detector plane, after modulation.

    Raises:
        TypeError: A region edge is not integral.
        ValueError: A region is empty or has a negative index, or the projection is invalid.
    """

    row_bounds: tuple[int, int]
    column_bounds: tuple[int, int]
    optical_axis_rc: tuple[float, float]
    magnification_xy: tuple[float, float] = (1.0, 1.0)
    optical_psf: IdealPointImage | GaussianPSF = IdealPointImage()

    def __post_init__(self) -> None:
        for bounds in (self.row_bounds, self.column_bounds):
            lo, hi = map(index, bounds)
            if not 0 <= lo < hi:
                raise ValueError(
                    "output port bounds must define a nonempty region with nonnegative indices"
                )
        if not all(map(isfinite, self.optical_axis_rc)):
            raise ValueError("output port optical axis coordinates must be finite")
        if not all(isfinite(m) and m != 0 for m in self.magnification_xy):
            raise ValueError("output port magnifications must be finite and nonzero")

    def _contains(self, pixel_rc: tuple[int, int]) -> bool:
        row, col = pixel_rc
        r0, r1 = self.row_bounds
        c0, c1 = self.column_bounds
        return r0 <= row < r1 and c0 <= col < c1


@dataclass(frozen=True, slots=True)
class OPDStrip:
    """One signed optical path difference in metres over a half-open focal-plane x interval.

    `x_bounds_m` is in metres relative to the common optical axis.
    """

    x_bounds_m: tuple[float, float]
    opd_m: float

    def __post_init__(self) -> None:
        lo, hi = self.x_bounds_m
        if not (isfinite(lo) and isfinite(hi) and lo < hi):
            raise ValueError("OPD strip bounds must be finite and strictly increasing")
        _validate_opd(self.opd_m)
        object.__setattr__(self, "x_bounds_m", (lo, hi))


@dataclass(frozen=True, slots=True)
class StripOPD:
    """Piecewise constant optical path difference on ordered, contiguous focal-plane strips.

    The law is defined only inside the half-open strips. It retains an immutable tuple.
    """

    strips: tuple[OPDStrip, ...]
    _edges_x_m: FloatArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        strips = tuple(self.strips)
        if not strips or any(a.x_bounds_m[1] != b.x_bounds_m[0] for a, b in pairwise(strips)):
            raise ValueError("OPD strips must be nonempty, ordered and contiguous")
        edges = np.array(
            [*(s.x_bounds_m[0] for s in strips), strips[-1].x_bounds_m[1]], dtype=np.float64
        )
        edges.setflags(write=False)
        object.__setattr__(self, "strips", strips)
        object.__setattr__(self, "_edges_x_m", edges)

    @property
    def edges_x_m(self) -> tuple[float, ...]:
        """Return the ordered common focal-plane edges, including both outer edges."""
        return tuple(map(float, self._edges_x_m))

    def _indices(
        self, focal_x_m: FloatArray[np.float64]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.intp]]:
        return np.searchsorted(self._edges_x_m, focal_x_m, side="right") - 1


@dataclass(frozen=True, slots=True, kw_only=True)
class SteppedOPD:
    """Hold a uniform signed optical path difference until the next switch.

    Attributes:
        validity: Closed characterization interval at the acquisition UTC epoch.
        switch_times_s: Strictly increasing elapsed SI seconds inside `validity`.
        paths_m: Finite signed OPDs in metres, starting at `validity.start_s` and then
            one per switch. At a switch the new path applies. Both tuples are retained
            as immutable snapshots.

    Raises:
        ValueError: The switch times or paths do not define a step law over `validity`.
    """

    validity: TimeInterval
    switch_times_s: tuple[float, ...]
    paths_m: tuple[float, ...]

    def __post_init__(self) -> None:
        switches = tuple(self.switch_times_s)
        paths = tuple(self.paths_m)
        if len(paths) != len(switches) + 1:
            raise ValueError("a stepped OPD needs an initial path and one per switch")
        edges = (self.validity.start_s, *switches, self.validity.stop_s)
        if switches and any(not lo < hi for lo, hi in pairwise(edges)):
            raise ValueError("OPD switch times must be strictly increasing inside validity")
        for path in paths:
            _validate_opd(path)
        object.__setattr__(self, "switch_times_s", switches)
        object.__setattr__(self, "paths_m", paths)

    def at(self, epoch: datetime, time_s: float) -> float:
        """Look up the path for elapsed SI seconds at the supplied UTC epoch.

        Returns:
            The signed OPD in metres, including the new path at a switch instant.
        Raises:
            ValueError: The epoch is not UTC or the time is nonfinite.
            OpticalCoverageError: The epoch differs or the time falls outside validity.
        """
        validate_utc_epoch(epoch)
        if not isfinite(time_s):
            raise ValueError("optical time must be finite")
        self._require_coverage(epoch, time_s, time_s)
        return self.paths_m[bisect_right(self.switch_times_s, time_s)]

    def _knots_in(self, exposure: TimeInterval) -> tuple[float, ...]:
        self._require_coverage(exposure.epoch, exposure.start_s, exposure.stop_s)
        lo = bisect_right(self.switch_times_s, exposure.start_s)
        hi = bisect_left(self.switch_times_s, exposure.stop_s)
        return self.switch_times_s[lo:hi]

    def _indices(
        self, epoch: datetime, times_s: FloatArray[np.float64]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.intp]]:
        self._require_coverage(epoch, float(times_s.min()), float(times_s.max()))
        return np.searchsorted(self.switch_times_s, times_s, side="right")

    def _require_coverage(self, epoch: datetime, start_s: float, stop_s: float) -> None:
        if epoch != self.validity.epoch or not (
            self.validity.start_s <= start_s <= stop_s <= self.validity.stop_s
        ):
            raise OpticalCoverageError(
                "stepped OPD is not characterized on the requested time span"
            )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearOPD:
    """Specify a continuous OPD ramp across focal-plane rows.

    Attributes:
        origin_m: Signed path at the optical axis in metres.
        gradient: Change in path per metre of entrance focal-plane y.
    """

    origin_m: float
    gradient: float

    def __post_init__(self) -> None:
        _validate_opd(self.origin_m)
        if not np.isfinite(self.gradient):
            raise ValueError("OPD gradient must be finite")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TwoBeamOptics:
    """Model a two-beam interferometer with one or two outputs on one detector.

    The two ports split the transmitted intensity at a common optical path difference (OPD)
    for each nominal ray. The model projects and blurs each port's image independently.

    Attributes:
        opd_m: Signed OPD in metres as a uniform scalar, a `LinearOPD` ramp, `StripOPD`, or a
            field-independent `SteppedOPD`. Rays outside a strip law's strips give zero.
        plus_port: Region collecting the positive fringe term, if installed.
        minus_port: Region collecting the negative fringe term, if installed. Supply at least
            one port. Regions must be disjoint; light from an absent port is lost.
        visibility: Constant fringe visibility in [0, 1].
        transmission: Absolute transmission of the port pair before detection, as a constant
            in [0, 1] or a SpectralCurve in vacuum nm. A curve gives zero outside its domain.

    Raises:
        ValueError: The outputs, OPDs, strip edges, visibility or transmission are invalid.
    """

    opd_m: float | StripOPD | SteppedOPD | LinearOPD
    plus_port: InterferometerOutputPort | None = None
    minus_port: InterferometerOutputPort | None = None
    visibility: float = 1.0
    transmission: float | SpectralCurve[Float] = 1.0

    def __post_init__(self) -> None:
        plus, minus = self.plus_port, self.minus_port
        if plus is None and minus is None:
            raise ValueError("at least one interferometer output port is required")
        if plus is not None and minus is not None:
            if _intervals_overlap(plus.row_bounds, minus.row_bounds) and _intervals_overlap(
                plus.column_bounds, minus.column_bounds
            ):
                raise ValueError("interferometer output regions must not overlap")
        if not isinstance(self.opd_m, (StripOPD, SteppedOPD, LinearOPD)):
            _validate_opd(self.opd_m)
        if not 0 <= self.visibility <= 1:
            raise ValueError("visibility must lie in [0, 1]")
        require_spectral_fraction(self.transmission, "port-pair transmission")

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Check each output port against the supplied entrance prescription and detector layout.

        Raises:
            ValueError: A region exceeds the FPA or its field or OPD strip edges are unresolved.
        """
        detector = fpa.placement().detector
        rows, cols = detector.shape_rc
        for output in (self.plus_port, self.minus_port):
            if output is None:
                continue
            r0, r1 = output.row_bounds
            c0, c1 = output.column_bounds
            if r1 > rows or c1 > cols:
                raise ValueError("interferometer output region is outside the FPA")
            for rc in ((r0, c0), (r1 - 1, c1 - 1)):
                low, high = active_rectangle_m(detector, rc, output.optical_axis_rc)
                _output_axis_edges(output, low, high, entrance.focal_length_m)
        if isinstance(self.opd_m, StripOPD):
            slopes = tuple(edge / entrance.focal_length_m for edge in self.opd_m.edges_x_m)
            if not all(map(isfinite, slopes)) or any(lo >= hi for lo, hi in pairwise(slopes)):
                raise ValueError("projected OPD strip edges must be finite and increasing")

    def transmittance(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        directions_i: FloatArray[Float],
        times_s: FloatArray[np.float64],
        wavelength_nm: FloatArray[Float],
        *,
        epoch: datetime,
        working_dtype: FloatDType[Float],
    ) -> FloatArray[np.float64]:
        """Return pupil photon fractions on one active rectangle, before QE.

        Inputs follow OpticalInstrument. Geometry and fringe phase use float64.

        Returns:
            Fresh float64 (N, K) fractions in query order. Factors round to working_dtype
            before multiplication. Unassigned pixels and wavelengths outside the optical bands
            give zero.

        Raises:
            TypeError: A pixel index is not integral.
            ValueError: Invalid samples, pixel or dtype, or unresolved fringes or pixel bounds.
            OpticalCoverageError: A contributing sample is outside the stepped OPD validity.
        """
        if times_s.ndim != 1 or directions_i.shape != (times_s.size, 3):
            raise ValueError("expected paired directions (N, 3) and times (N,)")
        validate_coordinates(epoch, directions_i, times_s, wavelength_nm)
        dtype = np.dtype(working_dtype)
        require_float_dtype(dtype)
        selected = self._output_at(placement.detector.validate_pixel(pixel_rc))
        result = np.zeros((times_s.size, wavelength_nm.size), dtype=np.float64)
        if selected is None:
            return result
        sign, output = selected
        spectral = covered_wavelengths(
            wavelength_nm, tuple(curve.coverage for curve in self._spectral_curves(entrance))
        )
        if not spectral.any():
            return result
        active, xy = entrance.focal_xy(directions_i)
        low, high = active_rectangle_m(placement.detector, pixel_rc, output.optical_axis_rc)
        with np.errstate(over="ignore"):
            detector_xy = xy[active] * output.magnification_xy
        valid_image = np.isfinite(detector_xy).all(axis=1)
        indices = np.flatnonzero(active)[valid_image]
        mass = _pixel_image_fraction(
            output.optical_psf, low, high, detector_xy[valid_image]
        ).astype(dtype)
        hits = mass > 0
        rows, mass = indices[hits], mass[hits]
        if not rows.size:
            return result
        waves = wavelength_nm[spectral]
        throughput = np.asarray(spectral_fraction(entrance.transmission, waves), dtype=dtype)
        throughput = throughput.astype(np.float64) * np.asarray(
            spectral_fraction(self.transmission, waves), dtype=dtype
        )
        # Two scalar transmission factors still apply to every selected wavelength.
        throughput = np.broadcast_to(throughput, waves.shape)
        live = throughput > 0
        if not live.any():
            return result
        columns = np.flatnonzero(spectral)[live]
        waves, throughput = waves[live], throughput[live]
        for path, matched in self._opd_groups(xy[rows], epoch, times_s[rows]):
            fringe = _fringe_fraction(sign, path, self.visibility, waves).astype(dtype)
            result[np.ix_(rows[matched], columns)] = mass[matched, None] * (throughput * fringe)
        return result

    def optical_support(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        exposure: TimeInterval,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        """Declare the field and optical bands for a native pixel in an output port, before QE.

        Inputs follow OpticalInstrument.

        Returns:
            Field windows split at OPD strip edges and at changes in PSF overlap; common
            optical bands in vacuum nm; and spectral and temporal knots for the OPD law.

        Raises:
            TypeError: A pixel index is not integral.
            ValueError: The pixel or the projected field is invalid.
            OpticalCoverageError: A contributing exposure is outside the stepped OPD validity.
        """
        selected = self._output_at(placement.detector.validate_pixel(pixel_rc))
        if selected is None or not all(
            _transmits(law) for law in (entrance.transmission, self.transmission)
        ):
            return PixelOpticalSupport((), ())
        _, output = selected
        low, high = active_rectangle_m(placement.detector, pixel_rc, output.optical_axis_rc)
        distance = entrance.focal_length_m
        x, y = _output_axis_edges(output, low, high, distance)
        x0, x1 = min(x), max(x)
        strips = self.opd_m.edges_x_m if isinstance(self.opd_m, StripOPD) else ()
        if strips:
            x0, x1 = max(x0, strips[0]), min(x1, strips[-1])
        if x0 >= x1:
            return PixelOpticalSupport((), ())
        dtype = np.dtype(working_dtype)
        require_float_dtype(dtype)
        x_parts = _partition_field_axis((x0, x1), x, strips, distance, dtype)
        y_parts = _partition_field_axis((min(y), max(y)), y, (), distance, dtype)
        windows = tuple(
            FieldWindow(x_bounds, y_bounds, distance)
            for x_bounds in x_parts
            for y_bounds in y_parts
        )
        bands = None
        for curve in self._spectral_curves(entrance):
            bands = intersect_wavelength_intervals(bands, curve.coverage.intervals)
        time_knots = ()
        if self.visibility and bands != () and isinstance(self.opd_m, SteppedOPD):
            time_knots = self.opd_m._knots_in(exposure)
        return PixelOpticalSupport(
            windows, bands, self._fringe_knots_at(entrance, working_dtype), time_knots_s=time_knots
        )

    def spectral_calibration(
        self, entrance: EntranceOptics, *, working_dtype: FloatDType[Float]
    ) -> tuple[EntranceOptics, Self, tuple[FloatArray[Float], ...]]:
        """Prepare the objective and port-pair tables for exposure integration.

        Returns:
            The objective and instrument prepared at working_dtype, and their wavelength
            knots in vacuum nm, excluding QE. The supplied calibration remains unchanged.

        Raises:
            ValueError: A table cannot be represented at working precision.
        """
        dtype = np.dtype(working_dtype)
        objective = entrance.transmission
        instrument = self
        if isinstance(objective, SpectralCurve):
            curve = working_curve(objective, dtype)
            if curve is not objective:
                entrance = replace(entrance, transmission=curve)
        if isinstance(self.transmission, SpectralCurve):
            curve = working_curve(self.transmission, dtype)
            if curve is not self.transmission:
                instrument = replace(self, transmission=curve)
        return (
            entrance,
            instrument,
            tuple(curve.wavelength_nm for curve in instrument._spectral_curves(entrance)),
        )

    def port_at(self, pixel_rc: tuple[int, int]) -> _Port | None:
        """Look up the optical output at a native (row, column) pixel.

        Returns:
            '+' or '-' within the corresponding output region, or None outside both regions.
        """
        output = self._output_at(pixel_rc)
        return None if output is None else output[0]

    def _output_at(
        self, pixel_rc: tuple[int, int]
    ) -> tuple[_Port, InterferometerOutputPort] | None:
        if self.plus_port is not None and self.plus_port._contains(pixel_rc):
            return "+", self.plus_port
        if self.minus_port is not None and self.minus_port._contains(pixel_rc):
            return "-", self.minus_port
        return None

    def _spectral_curves(self, entrance: EntranceOptics) -> tuple[SpectralCurve[Float], ...]:
        return tuple(
            law
            for law in (entrance.transmission, self.transmission)
            if isinstance(law, SpectralCurve)
        )

    def _opd_groups(
        self, focal_xy: FloatArray[np.float64], epoch: datetime, times_s: FloatArray[np.float64]
    ) -> Iterator[tuple[float, slice | MaskVector]]:
        law = self.opd_m
        if isinstance(law, SteppedOPD):
            if not self.visibility:
                yield 0.0, slice(None)
                return
            groups = law._indices(epoch, times_s)
            for i in np.unique(groups):
                yield law.paths_m[i], groups == i
            return
        if isinstance(law, StripOPD):
            groups = law._indices(focal_xy[:, 0])
            for i in np.unique(groups):
                if 0 <= i < len(law.strips):
                    yield law.strips[i].opd_m, groups == i
            return
        if isinstance(law, LinearOPD):
            paths = law.origin_m + law.gradient * focal_xy[:, 1]
            for path in np.unique(paths):
                yield float(path), paths == path
            return
        yield law, slice(None)

    def _fringe_knots_at(
        self, entrance: EntranceOptics, working_dtype: FloatDType[Float]
    ) -> SpectralKnots | None:
        paths = self.opd_m
        if not self.visibility or (not isinstance(paths, StripOPD) and not paths):
            return None

        def knots_at(
            ray: FloatArray[Float],
            epoch: datetime,
            time_s: float,
            bands: tuple[tuple[float, float], ...],
        ) -> FloatArray[np.float64]:
            if isinstance(paths, SteppedOPD):
                return fringe_wavelength_partition(paths.at(epoch, time_s), bands, working_dtype)
            if isinstance(paths, LinearOPD):
                _, xy = entrance.focal_xy(ray[None, :])
                path = paths.origin_m + paths.gradient * float(xy[0, 1])
                return fringe_wavelength_partition(path, bands, working_dtype)
            if not isinstance(paths, StripOPD):
                return fringe_wavelength_partition(paths, bands, working_dtype)
            valid, xy = entrance.focal_xy(ray[None, :])
            strip = paths._indices(xy[:, 0])[0]
            if not valid[0] or not 0 <= strip < len(paths.strips):
                return np.empty(0, dtype=np.float64)
            return fringe_wavelength_partition(paths.strips[strip].opd_m, bands, working_dtype)

        return knots_at


def _transmits(law: float | SpectralCurve[Float]) -> bool:
    return bool(law.values.any()) if isinstance(law, SpectralCurve) else law > 0


def _validate_opd(path_m: float) -> None:
    if not isfinite(float(path_m) * 1e9):
        raise ValueError("opd_m must specify an optical path that is finite in nm")


def _intervals_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def _pixel_image_fraction(
    psf: IdealPointImage | GaussianPSF,
    low: FloatArray[np.float64],
    high: FloatArray[np.float64],
    detector_xy: FloatArray[np.float64],
) -> FloatArray[np.float64]:
    if isinstance(psf, IdealPointImage):
        return ((low <= detector_xy) & (detector_xy < high)).all(axis=1).astype(np.float64)
    return gaussian_pixel_fraction(psf, low, high, detector_xy)[:, 0]


def _output_axis_edges(
    output: InterferometerOutputPort,
    low: FloatArray[np.float64],
    high: FloatArray[np.float64],
    distance_m: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Invert the detector bounds and PSF transition positions into the common focal plane.

    Returns:
        Two sequences of focal-plane positions in metres, one per axis.

    Raises:
        ValueError: The projected bounds or PSF transitions cannot be represented.
    """
    psf = output.optical_psf
    edges = []
    for axis, scale in enumerate(output.magnification_xy):
        transitions = image_transitions(float(low[axis]), float(high[axis]), psf, axis)
        positions = tuple(p / scale for p in transitions)
        slopes = tuple(p / distance_m for p in positions)
        if not all(map(isfinite, slopes)) or min(slopes) == max(slopes):
            raise ValueError("projected output port bounds must be finite and increasing")
        edges.append(positions)
    return edges[0], edges[1]


def _partition_field_axis[P: Float](
    bounds: tuple[float, float],
    transitions: tuple[float, ...],
    strip_edges: tuple[float, ...],
    distance_m: float,
    dtype: np.dtype[P],
) -> tuple[tuple[float, float], ...]:
    """Split the focal-plane interval at distinct slopes in the quadrature coordinates.

    Returns:
        Ordered subintervals in metres. An OPD edge takes precedence over a blur transition
        at the same representable slope.

    Raises:
        ValueError: The field bounds or two contributing OPD edges collapse in the ray dtype.
    """
    low, high = bounds
    scalar = dtype.type
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        distance = scalar(distance_m)
        if not 0 < distance < np.inf:
            raise ValueError("focal length must be representable in working_dtype")
        lo, hi = expanded_slopes(scalar(low), scalar(high), scalar(0), distance)
        physical = [edge for edge in strip_edges if low <= edge <= high]
        encoded = [scalar(edge) / distance for edge in physical]
        if any(a >= b for a, b in pairwise(encoded)):
            raise ValueError("contributing OPD strip edges must be distinct in working_dtype")
        cuts = {
            slope: cut
            for cut in (*transitions, *physical)
            if low < cut < high and lo < (slope := scalar(cut) / distance) < hi
        }
    return partition_axis(bounds, tuple(cuts.values()))


def _fringe_fraction(
    port: _Port, path_m: float, visibility: float, waves_nm: FloatArray[Float]
) -> FloatArray[np.float64]:
    """Evaluate a port's share before port-pair transmission.

    Returns:
        Float64 fractions in [0, 1], in wavelength order.

    Raises:
        ValueError: Float64 cannot resolve the phase at a requested wavelength.
    """
    if not visibility:
        return np.full(waves_nm.shape, 0.5, dtype=np.float64)
    with np.errstate(over="ignore"):
        order = abs(float(path_m)) * 1e9 / waves_nm.astype(np.float64, copy=False)
    if not (order < 2**50).all():
        raise ValueError("interferometer fringes are not resolved in float64")
    offset = np.abs(order - np.rint(order))
    # A squared sine preserves the extinction of each port without cancellation.
    angle = pi * (0.5 - offset if port == "+" else offset)
    return 0.5 * (1 - visibility) + visibility * np.sin(angle) ** 2


def fringe_wavelength_partition(
    path_m: float, bands_nm: tuple[tuple[float, float], ...], working_dtype: FloatDType[Float]
) -> FloatArray[np.float64]:
    """Place quarter-cycle breaks strictly inside the final vacuum wavelength bands.

    Returns:
        Increasing float64 wavelengths in vacuum nm.

    Raises:
        ValueError: The working precision cannot resolve the fringes or the partition is too large.
    """
    path_nm = abs(float(path_m)) * 1e9
    if not path_nm:
        return np.empty(0, dtype=np.float64)
    eps = float(np.finfo(working_dtype).eps)
    partitions = []
    count = 0
    for low, high in bands_nm:
        q_min, q_max = path_nm / high, path_nm / low
        if not q_max * eps < 0.25:
            raise ValueError("interferometer fringes are not resolved in working_dtype")
        first, last = floor(4 * q_min) + 1, ceil(4 * q_max) - 1
        count += max(0, last - first + 1)
        if count > _MAX_PARTITION_KNOTS:
            raise ValueError("interferometer spectral partition exceeds 100000 candidate knots")
        orders = 0.25 * np.arange(last, first - 1, -1, dtype=np.float64)
        breaks = path_nm / orders
        partitions.append(breaks[(low < breaks) & (breaks < high)])
    return np.concatenate(partitions)
