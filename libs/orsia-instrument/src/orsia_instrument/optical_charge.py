"""Internal optical charge engine shared by native-read prediction and simulation."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from math import ceil, hypot, isfinite
from operator import index
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.integrate import cubature

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.radiometry import (
    HasPupilTimeBreaks,
    HasRadianceTerms,
    PredictionStatus,
    PupilRay,
    TabulatedPupilRadiance,
    pupil_ray,
)
from orsia_foundations.time import TimeInterval

from .camera import detector_projection, optical_response
from .components import FocalPlaneArray, PixelAddress
from .instruments.filter_based_imager import FilterBasedImager
from .instruments.optical_instrument import (
    OpticalCoverageError,
    OpticalOutputPorts,
    SpectralCalibration,
    expanded_slopes,
    intersect_wavelength_intervals,
    window_axes,
    working_curve,
    working_wavelength_knots,
)
from .pupil_spectrum import (
    PredictionUnavailable,
    integrate_pupil_spectrum,
    photon_kernel,
    pointwise_rule,
    project_pointwise,
    pupil_table,
    tabulated_basis_coefficients,
)
from .scheduling import _increment_starts, _merged_windows, accumulate_read_increments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from orsia_foundations.arrays import (
        Float64Vector,
        FloatDenseMatrix,
        IndexVector,
        MaskVector,
        UInt8Vector,
    )
    from orsia_foundations.grid import SpectralGrid
    from orsia_foundations.pose import OpticalFrame, PoseTrack
    from orsia_foundations.precision import Float, FloatArray
    from orsia_foundations.radiometry import PupilRadiance, TabulatedRadianceSpectrum

    from .camera import GenericCamera
    from .instruments.optical_instrument import FieldWindow, OpticalInstrument, PixelOpticalSupport
    from .scheduling import ReadSchedule

__all__ = ()

_DTYPE = np.dtype(np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class SpectralTimeNode:
    """One quadrature time and its spectral weights on aligned physical increments.

    `time_s` is elapsed seconds from the read schedule epoch. `increments` contains
    native row indices; `coefficients` is float64 `(increment, spectral_point)` in
    electrons per unit spectral radiance density. Both arrays are read-only.
    """

    time_s: float
    increments: IndexVector
    coefficients: FloatDenseMatrix[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class NativeOptics:
    """Prepared numerical rule and aligned camera, pose and native schedule."""

    timing: ReadSchedule
    camera: GenericCamera[OpticalInstrument]
    pose: PoseTrack
    time_nodes: Float64Vector
    time_weights: Float64Vector
    starts: Float64Vector
    pixels: tuple[PixelAddress, ...]
    spectra: dict[str, tuple[tuple[tuple[float, float], ...] | None, Float64Vector]]
    max_ray_slope_step: float | None

    def increments(
        self,
        field: PupilRadiance,
        needed: MaskVector | None = None,
        *,
        sampling: Literal["integrated", "midpoint"] = "integrated",
    ) -> tuple[Float64Vector, UInt8Vector]:
        """Evaluate physical increments without changing their bounds when masked.

        Returns:
            Mean signal electrons and status per increment. Unknown inputs give a non-valid code.
        Raises:
            ValueError: The field declares a different epoch or quadrature fails.
        """
        breaks = field.time_breaks if isinstance(field, HasPupilTimeBreaks) else None
        if breaks is not None and breaks.epoch != self.timing.epoch:
            raise ValueError("pupil field and read schedule must share a UTC epoch")
        if sampling not in ("integrated", "midpoint"):
            raise ValueError("sampling must be 'integrated' or 'midpoint'")
        terms = field.radiance_terms if isinstance(field, HasRadianceTerms) else (field,)
        if not terms:
            raise ValueError("a radiance sum needs at least one term")
        single = None
        if sampling == "midpoint" and isinstance(self.camera.instrument, FilterBasedImager):
            # A cycle root is eligible only when no other read points to it.
            previous = self.timing._previous_read
            single = previous < 0
            single[previous[~single]] = False

        def at_time(angular: _AngularIntegral) -> Callable[[float, float], float]:
            origin, rotation = self.pose.at(angular.time_s)

            def spectrum(direction, bands, knots, area_at):
                ray = PupilRay(origin, rotation @ direction, self.pose.earth_frame)
                return sum(
                    integrate_pupil_spectrum(term, ray, angular.time_s, bands, knots, area_at)
                    for term in terms
                )

            return lambda u, v: angular.integrand(u, v, spectrum, 0.0)

        def evaluate(i: int) -> float:
            if single is not None and single[i]:
                value = self._midpoint_increment(i, terms)
                if value is not None:
                    return value
            return self._increment(
                i, at_time, 0.0, None if breaks is None else breaks.times_s, self.max_ray_slope_step
            )

        values = np.full(len(self.pixels), np.nan, dtype=np.float64)
        return values, self._increments(values, evaluate, needed)

    def cumulative(
        self,
        field: PupilRadiance,
        rows: IndexVector | None = None,
        *,
        sampling: Literal["integrated", "midpoint"] = "integrated",
    ) -> tuple[Float64Vector, UInt8Vector]:
        """Accumulate on the original reset cycles.

        Returns:
            Cumulative electrons and status in requested order, or in native order.
        Raises:
            ValueError: The cumulative optical charge overflows.
        """
        timing = self.timing
        needed = None
        if rows is not None:
            needed = np.zeros(timing.read_ids.size, dtype=np.bool_)
            for i in rows:
                while i >= 0 and not needed[i]:
                    needed[i] = True
                    i = timing._previous_read[i]
        charge, codes = self.increments(field, needed, sampling=sampling)
        accumulate_read_increments(timing, charge, codes, needed)
        return (charge, codes) if rows is None else (charge[rows], codes[rows])

    def cumulative_coefficients[P: Float](
        self, grid: SpectralGrid[P]
    ) -> tuple[FloatDenseMatrix[np.float64], UInt8Vector]:
        """Integrate the native linear spectral basis over each complete read.

        Returns:
            Coefficients in `(read, spectral_point)` order and status on the read axis.
        """
        zero = np.zeros(grid.points.size, dtype=np.float64)
        values = np.full((len(self.pixels), zero.size), np.nan, dtype=np.float64)
        at_time = _basis_at_time(grid, zero)
        codes = self._increments(
            values, lambda i: self._increment(i, at_time, zero, None, None), None
        )
        accumulate_read_increments(self.timing, values, codes)
        return values, codes

    def time_resolved_coefficients[P: Float](
        self, grid: SpectralGrid[P], time_breaks_s: tuple[float, ...]
    ) -> tuple[tuple[SpectralTimeNode, ...], UInt8Vector]:
        """Retain weighted basis integrals by time and physical increment.

        Returns:
            Contributing nodes in time order and cumulative status in native read order.
        """
        zero = np.zeros(grid.points.size, dtype=np.float64)
        at_time = _basis_at_time(grid, zero)
        timing = self.timing
        codes = np.full(len(self.pixels), PredictionStatus.VALID, dtype=np.uint8)
        by_time: dict[float, list[tuple[int, Float64Vector]]] = {}
        for i in timing._read_order:
            prev = timing._previous_read[i]
            if prev >= 0 and codes[prev] != PredictionStatus.VALID:
                codes[i] = codes[prev]
                continue
            try:
                samples = tuple(self._time_resolved_increment(int(i), at_time, zero, time_breaks_s))
            except PredictionUnavailable as error:
                codes[i] = error.status
                continue
            except OpticalCoverageError:
                codes[i] = PredictionStatus.MISSING_CHARACTERIZATION
                continue
            for time_s, weights in samples:
                by_time.setdefault(time_s, []).append((int(i), weights))
        return tuple(_spectral_time_node(t, by_time.pop(t)) for t in sorted(by_time)), codes

    def _time_resolved_increment(
        self,
        i: int,
        at_time: Callable[[_AngularIntegral], Callable[[float, float], Float64Vector]],
        zero: Float64Vector,
        time_breaks_s: tuple[float, ...],
    ) -> Iterator[tuple[float, Float64Vector]]:
        pixel = self.pixels[i]
        for interval, transmission in self._increment_windows(i):
            for half, samples in self._portion_samples(
                pixel, interval, self._support(pixel, interval), at_time, zero, time_breaks_s
            ):
                for t, w, signal in samples:
                    with np.errstate(over="ignore"):
                        weights = ((w * signal) * half) * transmission
                    if not np.isfinite(weights).all():
                        raise ValueError("optical time node coefficients are not finite")
                    if weights.any():
                        yield t, weights

    def _increments(
        self,
        values: Float64Vector | FloatDenseMatrix[np.float64],
        evaluate: Callable[[int], float | Float64Vector],
        needed: MaskVector | None,
    ) -> UInt8Vector:
        codes = np.full(len(self.pixels), PredictionStatus.UNAVAILABLE, dtype=np.uint8)
        for i in range(len(self.pixels)):
            if needed is not None and not needed[i]:
                continue
            try:
                values[i] = evaluate(i)
                if not np.isfinite(values[i]).all():
                    raise ValueError("optical increment integral is not finite")
                codes[i] = PredictionStatus.VALID
            except PredictionUnavailable as error:
                codes[i] = error.status
            except OpticalCoverageError:
                codes[i] = PredictionStatus.MISSING_CHARACTERIZATION
        return codes

    def _midpoint_increment(self, i: int, terms: tuple[PupilRadiance, ...]) -> float | None:
        """Project one central spectrum through the full optical exposure.

        Returns:
            Signal electrons, or None to retain integrated scene sampling.
        Raises:
            PredictionUnavailable: Required optical, pose or scene support is missing.
        """
        windows = tuple(self._increment_windows(i))
        if len(windows) != 1:
            return None
        interval, transmission = windows[0]
        time = interval.start_s / 2 + interval.stop_s / 2
        if not interval.start_s < time < interval.stop_s:
            return None
        pixel = self.pixels[i]
        projection = detector_projection(self.camera, detector_id=pixel.detector_id)
        centre = projection.pixels_to_directions(
            np.array([pixel.rc], dtype=np.float64), np.array([time], dtype=np.float64)
        )
        if not centre.valid[0]:
            return None
        support = self._support(pixel, interval)
        if not support.field_windows or support.spectral_bands_nm == ():
            return 0.0
        qe_bands, knots = self.spectra[pixel.detector_id]
        bands = support.spectral_bands_nm
        if not callable(bands):
            try:
                bands = _camera_bands(bands, qe_bands)
            except ValueError as error:
                raise PredictionUnavailable(PredictionStatus.MISSING_CHARACTERIZATION) from error
            if bands is None:
                raise PredictionUnavailable(PredictionStatus.MISSING_CHARACTERIZATION)
            if not bands:
                return 0.0
        if not all(isinstance(term, TabulatedPupilRadiance) for term in terms) and (
            callable(bands) or support.spectral_knots_nm is not None
        ):
            return None
        ray = pupil_ray(
            self.pose,
            centre.directions_i[0],
            time,
            optical_frame=self.pose.optical_frame,
            epoch=self.timing.epoch,
        )

        def project(field: PupilRadiance) -> float:
            if isinstance(field, TabulatedPupilRadiance):
                table = pupil_table(field, ray, time)
                if table is None:
                    return 0.0
                density = np.concatenate([s.density for s in table.segments])
                zero = np.zeros(density.size, dtype=np.float64)
                weights = self._portion(
                    pixel,
                    interval,
                    support,
                    _basis_at_time(table, zero),
                    zero,
                    None,
                    self.max_ray_slope_step,
                )
                return float((transmission * weights) @ density)

            # Pointwise spectra can share a query only on a common wavelength partition.
            assert not callable(bands)
            waves, widths = pointwise_rule(bands, knots)
            zero = np.zeros(waves.size, dtype=np.float64)

            def at_time(angular: _AngularIntegral) -> Callable[[float, float], Float64Vector]:
                def spectrum(direction, bands, knots, area_at):
                    return photon_kernel(waves, area_at) * widths

                return lambda u, v: angular.integrand(u, v, spectrum, zero)

            weights = self._portion(
                pixel, interval, support, at_time, zero, None, self.max_ray_slope_step
            )
            return project_pointwise(field, ray, time, waves, transmission * weights)

        return sum(project(term) for term in terms)

    def _increment[V: (float, Float64Vector)](
        self,
        i: int,
        at_time: Callable[[_AngularIntegral], Callable[[float, float], V]],
        zero: V,
        time_breaks_s: tuple[float, ...] | None,
        max_ray_slope_step: float | None,
    ) -> V:
        total = zero
        pixel = self.pixels[i]
        for interval, transmission in self._increment_windows(i):
            portion = self._portion(
                pixel,
                interval,
                self._support(pixel, interval),
                at_time,
                zero,
                time_breaks_s,
                max_ray_slope_step,
            )
            total = total + transmission * portion
        return total

    def _portion[V: (float, Float64Vector)](
        self,
        pixel: PixelAddress,
        interval: TimeInterval,
        support: PixelOpticalSupport,
        at_time: Callable[[_AngularIntegral], Callable[[float, float], V]],
        zero: V,
        time_breaks_s: tuple[float, ...] | None,
        max_ray_slope_step: float | None,
    ) -> V:
        portion = zero
        for half, samples in self._portion_samples(
            pixel, interval, support, at_time, zero, time_breaks_s, max_ray_slope_step
        ):
            subtotal = zero
            for _, w, signal in samples:
                subtotal = subtotal + w * signal
            portion = portion + half * subtotal
        return portion

    def _increment_windows(self, i: int) -> Iterator[tuple[TimeInterval, float]]:
        t = self.timing.windows.transmittance
        weights = None if t is None else t[i]
        bounds = np.maximum(self.timing.windows.bounds_s[i], self.starts[i])
        for start, stop, transmission in _merged_windows(bounds, weights):
            yield TimeInterval(self.timing.epoch, start, stop), transmission

    def _support(self, pixel: PixelAddress, interval: TimeInterval) -> PixelOpticalSupport:
        camera = self.camera
        if not self.pose.validity.contains(interval):
            raise PredictionUnavailable(PredictionStatus.MISSING_POSE)
        try:
            return camera.instrument.optical_support(
                camera.entrance,
                camera.fpa.placement(pixel.detector_id),
                pixel.rc,
                exposure=interval,
                working_dtype=_DTYPE,
            )
        except ValueError as error:
            raise PredictionUnavailable(PredictionStatus.MISSING_CHARACTERIZATION) from error

    def _portion_samples[V: (float, Float64Vector)](
        self,
        pixel: PixelAddress,
        interval: TimeInterval,
        support: PixelOpticalSupport,
        at_time: Callable[[_AngularIntegral], Callable[[float, float], V]],
        zero: V,
        time_breaks_s: tuple[float, ...] | None = None,
        max_ray_slope_step: float | None = None,
    ) -> Iterator[tuple[float, Iterator[tuple[float, float, V]]]]:
        cells = tuple(_partition_field_windows(support.field_windows, _DTYPE))
        if not cells or support.spectral_bands_nm == ():
            return
        edges = (interval.start_s, *support.time_knots_s, interval.stop_s)
        if any(not start < stop for start, stop in pairwise(edges)):
            raise ValueError("optical time knots must be strictly increasing inside the exposure")
        if time_breaks_s:
            first = bisect_right(time_breaks_s, interval.start_s)
            stop = bisect_left(time_breaks_s, interval.stop_s)
            edges = tuple(sorted(set(edges).union(time_breaks_s[first:stop])))

        def at_nodes(nodes: Float64Vector) -> Iterator[tuple[float, float, V]]:
            for t, w in zip(nodes, self.time_weights, strict=True):
                time = float(t)
                integrand = at_time(_AngularIntegral(self, pixel, support, time))
                signal = sum(
                    (_angular_cell(integrand, cell, zero, max_ray_slope_step) for cell in cells),
                    zero,
                )
                yield time, float(w), signal

        for start, stop in pairwise(edges):
            half = stop / 2 - start / 2
            times = start + half * (1 + self.time_nodes)
            if time_breaks_s is not None and not (
                start < times[0] and times[-1] < stop and np.all(times[1:] > times[:-1])
            ):
                raise ValueError(
                    "time quadrature nodes are not resolved inside the exposure segment"
                )
            yield float(half), at_nodes(times)


def prepare_native_optics(
    timing: ReadSchedule,
    camera: GenericCamera[OpticalInstrument],
    pose: PoseTrack,
    optical_frame: OpticalFrame,
    time_samples_per_exposure: int,
    max_ray_slope_step: float | None = None,
) -> NativeOptics:
    """Check the shared boundary without consulting a scene.

    Returns:
        Camera, read increments and temporal integration rule in the aligned frame.
    Raises:
        ValueError: The frames, epoch, pixel addresses or time sample count are invalid.
    """
    if pose.optical_frame is not optical_frame or pose.earth_frame != "ITRF":
        raise ValueError("camera and pose must share the optical frame and use ITRF")
    if timing.epoch != pose.validity.epoch:
        raise ValueError("schedule and pose must share a UTC epoch")
    if isinstance(time_samples_per_exposure, (bool, np.bool_)):
        raise ValueError("time_samples_per_exposure must be a positive integer")
    try:
        count = index(time_samples_per_exposure)
    except TypeError as error:
        raise ValueError("time_samples_per_exposure must be a positive integer") from error
    if count < 1:
        raise ValueError("time_samples_per_exposure must be a positive integer")
    if max_ray_slope_step is not None and (
        isinstance(max_ray_slope_step, (bool, np.bool_))
        or not isfinite(max_ray_slope_step)
        or max_ray_slope_step <= 0
    ):
        raise ValueError("max_ray_slope_step must be finite and positive")
    nodes, weights = np.polynomial.legendre.leggauss(count)
    addresses = tuple(timing.pixels.at(i) for i in range(timing.read_ids.size))
    pixels = tuple(PixelAddress(a.detector, a.row, a.col) for a in addresses)
    for address, pixel in zip(addresses, pixels, strict=True):
        camera.fpa.placement(pixel.detector_id).detector.validate_pixel(pixel.rc)
        if address.port is not None:
            _check_port(camera.instrument, pixel, address.port)
    camera, spectra = _working_response(camera, {p.detector_id for p in pixels}, _DTYPE)
    return NativeOptics(
        timing,
        camera,
        pose,
        nodes,
        weights,
        _increment_starts(timing),
        pixels,
        spectra,
        max_ray_slope_step,
    )


def _check_port(model: OpticalInstrument, pixel: PixelAddress, port: str) -> None:
    if isinstance(model, OpticalOutputPorts) and port != model.port_at(pixel.rc):
        raise ValueError("scheduled port does not match the optical output at the pixel")


@dataclass(frozen=True, slots=True, eq=False)
class _AngularIntegral:
    model: NativeOptics
    pixel: PixelAddress
    support: PixelOpticalSupport
    time_s: float

    def integrand[V: (float, Float64Vector)](
        self,
        u: float,
        v: float,
        spectrum: Callable[
            [
                Float64Vector,
                tuple[tuple[float, float], ...],
                Callable[[], Float64Vector],
                Callable[[Float64Vector], Float64Vector],
            ],
            V,
        ],
        zero: V,
    ) -> V:
        cos_theta = 1 / hypot(u, v, 1)
        direction = np.array([u * cos_theta, v * cos_theta, cos_theta], dtype=np.float64)
        direction.setflags(write=False)
        epoch = self.model.timing.epoch
        qe_bands, knots = self.model.spectra[self.pixel.detector_id]
        optical_bands = self.support.spectral_bands_nm
        try:
            if callable(optical_bands):
                optical_bands = optical_bands(direction, epoch, self.time_s)
            bands = _camera_bands(optical_bands, qe_bands)
        except ValueError as error:
            raise PredictionUnavailable(PredictionStatus.MISSING_CHARACTERIZATION) from error
        if bands is None:
            raise PredictionUnavailable(PredictionStatus.MISSING_CHARACTERIZATION)
        if not bands:
            return zero
        times = np.array([self.time_s], dtype=np.float64)

        def spectral_knots() -> Float64Vector:
            moving_knots = self.support.spectral_knots_nm
            if moving_knots is None:
                return knots
            try:
                extra = moving_knots(direction, epoch, self.time_s, bands)
                return np.union1d(knots, working_wavelength_knots(extra, _DTYPE))
            except ValueError as error:
                raise PredictionUnavailable(PredictionStatus.MISSING_CHARACTERIZATION) from error

        def area_at(waves: Float64Vector) -> Float64Vector:
            return optical_response(
                self.model.camera,
                epoch=epoch,
                directions_i=direction[None, :],
                times_s=times,
                wavelength_nm=waves,
                pixel=self.pixel,
            )[0]

        # optical_response already includes projected pupil area. This is only dΩ/du dv.
        return cos_theta**3 * spectrum(direction, bands, spectral_knots, area_at)


def _basis_at_time(
    grid: SpectralGrid | TabulatedRadianceSpectrum, zero: Float64Vector
) -> Callable[[_AngularIntegral], Callable[[float, float], Float64Vector]]:
    def at_time(angular: _AngularIntegral) -> Callable[[float, float], Float64Vector]:
        def spectrum(direction, bands, knots, area_at):
            return tabulated_basis_coefficients(grid, bands, knots, area_at)

        return lambda u, v: angular.integrand(u, v, spectrum, zero)

    return at_time


def _spectral_time_node(
    time_s: float, samples: list[tuple[int, Float64Vector]]
) -> SpectralTimeNode:
    rows, weights = zip(*samples, strict=True)
    increments = np.asarray(rows, dtype=np.intp)
    coefficients = np.stack(weights)
    increments.setflags(write=False)
    coefficients.setflags(write=False)
    return SpectralTimeNode(time_s, increments, coefficients)


def _angular_cell[V: (float, Float64Vector)](
    integrand: Callable[[float, float], V],
    cell: tuple[float, float, float, float],
    zero: V,
    max_ray_slope_step: float | None,
) -> V:
    if max_ray_slope_step is not None:
        return _midpoint_cell(integrand, cell, zero, max_ray_slope_step)
    u0, u1, v0, v1 = cell
    du, dv = u1 / 2 - u0 / 2, v1 / 2 - v0 / 2
    uc, vc = u0 / 2 + u1 / 2, v0 / 2 + v1 / 2
    # Vector quadrature can retain one full basis vector per cached ray.
    cache_size = 8192 if isinstance(zero, float) else min(8192, 8 * 1024**2 // zero.nbytes)
    compute = lru_cache(maxsize=cache_size)(integrand)

    def evaluate(nodes: np.ndarray) -> np.ndarray:
        values = (compute(uc + du * x, vc + dv * y) for x, y in nodes)
        if isinstance(zero, float):
            return np.fromiter(values, np.float64, len(nodes))
        return np.stack(tuple(values))

    result = cubature(
        evaluate,
        (-1.0, -1.0),
        (1.0, 1.0),
        rule="gk15",
        rtol=1e-6,
        atol=0.0,
        max_subdivisions=128,
    )
    if result.status != "converged" or not np.isfinite(result.estimate).all():
        raise ValueError("native angular quadrature did not converge")
    if isinstance(zero, float):
        return float(result.estimate) * du * dv
    return result.estimate * du * dv


def _midpoint_cell[V: (float, Float64Vector)](
    integrand: Callable[[float, float], V],
    cell: tuple[float, float, float, float],
    zero: V,
    max_step: float,
) -> V:
    u0, u1, v0, v1 = cell
    u_ratio, v_ratio = (u1 - u0) / max_step, (v1 - v0) / max_step
    limit = 1_000_000
    if max(u_ratio, v_ratio) > limit:
        raise ValueError("ray-slope step requires more than one million rays per field rectangle")
    nu, nv = max(1, ceil(u_ratio)), max(1, ceil(v_ratio))
    if nu * nv > limit:
        raise ValueError("ray-slope step requires more than one million rays per field rectangle")
    du, dv = (u1 - u0) / nu, (v1 - v0) / nv
    if not (u0 < u0 + du / 2 and u1 - du / 2 < u1 and v0 < v0 + dv / 2 and v1 - dv / 2 < v1):
        raise ValueError("ray-slope quadrature nodes are not resolved inside the field rectangle")
    nodes = (
        integrand(u0 + (i + 0.5) * du, v0 + (j + 0.5) * dv) for i in range(nu) for j in range(nv)
    )
    return sum(nodes, zero) * du * dv


def _axis_edges[P: Float](axis: tuple[P, P, P], distance: P) -> tuple[float, ...]:
    lo, hi, spread = axis
    left, right = expanded_slopes(lo, hi, spread, distance)
    # In addition to the hard outer bounds, resolve the window edges and each
    # position where a displaced ray first or last reaches a window edge.
    changes = (hi - spread, lo, hi, lo + spread)
    return tuple(sorted({float(left), float(right), *(float(x / distance) for x in changes)}))


def _partition_field_windows[P: Float](
    field_windows: tuple[FieldWindow, ...], dtype: np.dtype[P]
) -> Iterator[tuple[float, float, float, float]]:
    """Partition the union of the field windows without counting overlaps twice.

    Yields:
        Nonoverlapping rectangles as (u0, u1, v0, v1) slope bounds.
    """
    edges_by_window = []
    for window in field_windows:
        x, y, distance = window_axes(window, dtype)
        edges_by_window.append((_axis_edges(x, distance), _axis_edges(y, distance)))
    for u0, u1 in pairwise(sorted({u for u_edges, _ in edges_by_window for u in u_edges})):
        strips = [v for u, v in edges_by_window if u[0] <= u0 and u1 <= u[-1]]
        for v0, v1 in pairwise(sorted({v for edges in strips for v in edges})):
            if any(v[0] <= v0 and v1 <= v[-1] for v in strips):
                yield u0, u1, v0, v1


def _working_response[P: Float](
    camera: GenericCamera[OpticalInstrument], detector_ids: set[str], dtype: np.dtype[P]
) -> tuple[
    GenericCamera[OpticalInstrument],
    dict[str, tuple[tuple[tuple[float, float], ...] | None, FloatArray[P]]],
]:
    """Prepare the common optical model and the spectral response of each read detector.

    Returns:
        The working camera and QE support and spectral knots by detector ID.
    """
    entrance, instrument, fpa = camera.entrance, camera.instrument, camera.fpa
    groups = ()
    if isinstance(instrument, SpectralCalibration):
        entrance, instrument, groups = instrument.spectral_calibration(
            entrance, working_dtype=dtype
        )
    optics_knots = [working_wavelength_knots(group, dtype) for group in groups]
    detectors = []
    spectra: dict[str, tuple[tuple[tuple[float, float], ...] | None, FloatArray[P]]] = {}
    for placement in fpa.placements:
        detector = placement.detector
        if detector.detector_id in detector_ids:
            qe = detector.quantum_efficiency
            support = None
            arrays = optics_knots
            if isinstance(qe, SpectralCurve):
                curve = working_curve(qe, dtype)
                arrays = [*arrays, working_wavelength_knots(curve.wavelength_nm, dtype)]
                support = curve.coverage.intervals
                if curve is not qe:
                    placement = replace(
                        placement, detector=replace(detector, quantum_efficiency=curve)
                    )
            knots = np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=dtype)
            spectra[detector.detector_id] = (support, knots)
        detectors.append(placement)
    if any(a is not b for a, b in zip(detectors, fpa.placements, strict=True)):
        fpa = FocalPlaneArray(tuple(detectors))
    if (
        entrance is not camera.entrance
        or instrument is not camera.instrument
        or fpa is not camera.fpa
    ):
        camera = replace(camera, entrance=entrance, instrument=instrument, fpa=fpa)
    return camera, spectra


def _camera_bands(
    optical: tuple[tuple[float, float], ...] | None,
    qe: tuple[tuple[float, float], ...] | None,
) -> tuple[tuple[float, float], ...] | None:
    if optical:
        working_wavelength_knots(
            tuple(edge for band in optical for edge in band), np.dtype(np.float64)
        )
    return intersect_wavelength_intervals(optical, qe)
