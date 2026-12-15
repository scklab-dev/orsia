"""Share central projection, pixel geometry and optical transport among filter image models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, Self

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, convert_spectral_coverage
from orsia_foundations.precision import require_float_dtype

from ..camera.components import require_spectral_fraction, spectral_fraction
from ..camera.projection import forward_slopes, slopes_to_focal_plane
from ..camera.psf import GaussianPSF, IdealPointImage, OpticalPSF, gaussian_pixel_fraction
from ..filters.optical_filter import optical_filter_knots
from .model import (
    FieldWindow,
    PixelOpticalSupport,
    covered_wavelengths,
    expanded_slopes,
    intersect_wavelength_intervals,
    validate_coordinates,
    working_curve,
    working_spectral_fraction,
    working_wavelength_knots,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    from numpy.typing import NDArray

    from orsia_foundations.precision import Float, FloatArray, FloatDType
    from orsia_foundations.time import TimeInterval

    from ..camera.components import DetectorPlacement, EntranceOptics, FocalPlaneArray
    from ..filters.optical_filter import OpticalFilter


@dataclass(frozen=True, slots=True)
class FilterBasedImager[F](ABC):
    """Base for central-projection imagers with a registered filter and optical PSF.

    Attributes:
        filter: Filter configuration of the concrete image model.
        optical_psf: Mounted pre-detector optical point spread, or an ideal point image.
        internal_transmission: Absolute transmission of additional optics between the objective
            and detector. Use a constant or a SpectralCurve in vacuum nm with fractions in [0, 1].
            The default is 1.0. Exclude losses already included in the objective, filter or PSF.

    Raises:
        ValueError: Internal transmission contains a fraction outside [0, 1].
    """

    filter: F
    optical_psf: IdealPointImage | GaussianPSF | OpticalPSF
    internal_transmission: SpectralCurve[Float] | float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        require_spectral_fraction(self.internal_transmission, "internal transmission")

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Check the mounted field for the supplied objective and FPA layout.

        Args:
            entrance: Objective that defines the central projection.
            fpa: Detector whose nominal field must be representable.

        Raises:
            ValueError: The projected field is invalid or the filter rejects the layout or PSF.
        """
        f = entrance.focal_length_m
        for placement in fpa.placements:
            if not all(isfinite(bound / f) for bound in placement._bounds_xy_m):
                raise ValueError("projected detector bounds must be finite")

    def transmittance[C: Float](
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        directions_i: FloatArray[C],
        times_s: FloatArray[np.float64],
        wavelength_nm: FloatArray[Float],
        *,
        epoch: datetime,
        working_dtype: FloatDType[Float],
    ) -> FloatArray[np.float64]:
        """Return the pupil photon fraction on one active rectangle, before QE.

        Inputs follow OpticalInstrument. Within this image model, wavelengths outside
        declared optical support are zero by convention, not measured stopband values.
        Coordinate arrays are borrowed.

        Returns:
            A fresh (N, K) float64 product of factors evaluated in working_dtype.

        Raises:
            TypeError: A pixel index is not integral.
            ValueError: Invalid samples or pixel, a nonrepresentable footprint or invalid fractions.
            Exceptions from component laws propagate.
        """
        _require_sample_shapes(directions_i, times_s, 3)
        validate_coordinates(epoch, directions_i, times_s, wavelength_nm)
        dtype = np.dtype(working_dtype)
        require_float_dtype(dtype)
        pixel_rc = placement.detector.validate_pixel(pixel_rc)
        result = np.zeros((times_s.size, wavelength_nm.size), dtype=np.float64)
        if self.internal_transmission == 0:
            return result
        spectral = covered_wavelengths(
            wavelength_nm,
            tuple(curve.coverage for curve in self._spectral_curves(entrance, pixel_rc)),
        )
        if isinstance(self.optical_psf, OpticalPSF):
            # Match the representation of external PSF support in exposure quadrature.
            spectral &= covered_wavelengths(
                wavelength_nm, (self.optical_psf.spectral_coverage,), round_bounds=True
            )
        if not spectral.any():
            return result
        footprint = self.registered_footprint(placement, pixel_rc, dtype=directions_i.dtype)
        active, slopes = self._admitted_slopes(directions_i, entrance, placement, footprint)
        if active.any():
            xy = slopes_to_focal_plane(slopes[active], entrance.focal_length_m)
            result[np.ix_(active, spectral)] = self.fraction_at_image(
                entrance, footprint, epoch, xy, times_s[active], wavelength_nm[spectral], dtype
            )
        return result

    def _admitted_slopes[C: Float](
        self,
        directions: FloatArray[C],
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        footprint: RegisteredFootprint[C],
    ) -> tuple[NDArray[np.bool_], FloatArray[C]]:
        active, slopes = forward_slopes(directions)
        if isinstance(self.optical_psf, IdealPointImage):
            # Classify the supplied ray against physical edges, not edges expanded by the
            # ray dtype's roundoff. Use common half-pitch boundaries at full fill.
            _, physical = forward_slopes(directions.astype(np.float64, copy=False))
            low, high = self.registered_footprint(placement, footprint.pixel_rc).bounds_m
            distance = entrance.focal_length_m
            for axis, (width, pitch) in enumerate(
                zip(placement.detector.active_size_xy_m, placement.detector.pitch_xy_m, strict=True)
            ):
                lo, hi = low[axis] / distance, high[axis] / distance
                v = physical[:, axis]
                if width == pitch:
                    active &= (lo <= v) & (v < hi)
                else:
                    # A few double-precision rounding steps at a closed edge must not
                    # turn a representable dead gap into shared active area.
                    gap = (pitch - width) / distance
                    eps = 4 * np.finfo(np.float64).eps
                    active &= (lo - min(eps * abs(lo), gap / 4) <= v) & (
                        v <= hi + min(eps * abs(hi), gap / 4)
                    )
            return active, slopes
        low, high = footprint.bounds_m
        scalar = directions.dtype.type
        for axis, radius in enumerate(self._spread_xy_m()):
            lo, hi = expanded_slopes(
                low[axis], high[axis], scalar(radius), scalar(entrance.focal_length_m)
            )
            tolerance = 4 * np.finfo(directions.dtype).eps * max(abs(lo), abs(hi))
            active &= (slopes[:, axis] >= lo - tolerance) & (slopes[:, axis] <= hi + tolerance)
        return active, slopes

    def optical_support(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        exposure: TimeInterval,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        """Describe the registered field window and common optical bands before detector QE.

        Inputs follow OpticalInstrument. The imager's filter can further restrict or partition
        the support of the active rectangle and declare ray-dependent spectral breaks.

        Returns:
            Field windows with conservative optical spread bounds and the intersection of
            the objective, internal transmission, filter and optical PSF bands in vacuum nm.
            A constant zero internal transmission gives empty support.

        Raises:
            TypeError: A pixel index is not integral.
            ValueError: The pixel is invalid or its registered bounds cannot be resolved.
        """
        pixel = self.registered_footprint(placement, pixel_rc, dtype=working_dtype)
        if self.internal_transmission == 0:
            return PixelOpticalSupport((), ())
        low, high = pixel.bounds_m
        window = FieldWindow(
            (float(low[0]), float(high[0])),
            (float(low[1]), float(high[1])),
            entrance.focal_length_m,
            self._spread_xy_m(),
        )
        coverages = tuple(
            curve.coverage for curve in self._spectral_curves(entrance, pixel.pixel_rc)
        )
        if isinstance(self.optical_psf, OpticalPSF):
            coverages += (self.optical_psf.spectral_coverage,)
        bands = None
        for coverage in coverages:
            intervals = convert_spectral_coverage(coverage, SpectralCoordinate.WAVELENGTH_NM)
            bands = intersect_wavelength_intervals(bands, intervals.intervals)
        return self._pixel_support(entrance, window, bands, working_dtype)

    def _pixel_support(
        self,
        entrance: EntranceOptics,
        window: FieldWindow,
        bands: tuple[tuple[float, float], ...] | None,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        return PixelOpticalSupport((window,), bands)

    def _spread_xy_m(self) -> tuple[float, float]:
        psf = self.optical_psf
        return (0.0, 0.0) if isinstance(psf, IdealPointImage) else psf.support_radius_xy_m

    def spectral_calibration(
        self, entrance: EntranceOptics, *, working_dtype: FloatDType[Float]
    ) -> tuple[EntranceOptics, Self, tuple[FloatArray[Float], ...]]:
        """Represent transmission tables and external PSF knots at exposure precision.

        Returns:
            The prepared objective and imager and their spectral knots, excluding QE.
        """
        dtype = np.dtype(working_dtype)
        objective, objective_knots = working_spectral_fraction(entrance.transmission, dtype)
        if objective is not entrance.transmission:
            entrance = replace(entrance, transmission=objective)
        internal, internal_knots = working_spectral_fraction(self.internal_transmission, dtype)
        filter_, filter_knots = self._prepare_filter(dtype)
        imager = (
            self
            if filter_ is self.filter and internal is self.internal_transmission
            else replace(self, filter=filter_, internal_transmission=internal)
        )
        knots = objective_knots + internal_knots + filter_knots
        psf = self.optical_psf
        if isinstance(psf, OpticalPSF):
            coverage = convert_spectral_coverage(
                psf.spectral_coverage, SpectralCoordinate.WAVELENGTH_NM
            )
            # Validate all the PSF bounds, including those outside the common optical bands.
            working_wavelength_knots(
                tuple(edge for band in coverage.intervals or () for edge in band), dtype
            )
            if psf.chromatic_knots_nm:
                knots += (working_wavelength_knots(psf.chromatic_knots_nm, dtype),)
        return entrance, imager, knots

    @abstractmethod
    def _prepare_filter(self, dtype: np.dtype[Float]) -> tuple[F, tuple[FloatArray[Float], ...]]:
        """Return the prepared filter and its fixed wavelength knots."""

    def registered_footprint[P: Float](
        self,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        dtype: FloatDType[P] = np.float64,
    ) -> RegisteredFootprint[P]:
        """Express the active rectangle relative to the optical axis in metres.

        Args:
            placement: Detector placement defining the native grid and active widths.
            pixel_rc: Zero-based (row, column) local to the placed detector.
            dtype: Float32 or float64 precision of the registered bounds.

        Returns:
            The pixel index and fresh read-only lower and upper (x, y) corners in dtype.

        Raises:
            TypeError: A pixel index is not integral.
            ValueError: Invalid pixel or dtype, or the bounds cannot be resolved in dtype.
        """
        pixel_rc = placement.detector.validate_pixel(pixel_rc)
        dtype = np.dtype(dtype)
        require_float_dtype(dtype)
        if dtype == np.dtype(np.float64):
            lower, upper = placement.active_bounds_m(pixel_rc)
            low, high = np.asarray(lower, dtype=dtype), np.asarray(upper, dtype=dtype)
        else:
            low, high = _working_active_bounds(placement, pixel_rc, dtype)
        if not (np.isfinite(low) & np.isfinite(high) & (low < high)).all():
            raise ValueError(f"active pixel bounds cannot be resolved in {dtype}")
        low.setflags(write=False)
        high.setflags(write=False)
        return RegisteredFootprint(pixel_rc, (low, high))

    def _spectral_curves(
        self, entrance: EntranceOptics, pixel_rc: tuple[int, int]
    ) -> tuple[SpectralCurve[Float], ...]:
        return tuple(
            value
            for value in (
                entrance.transmission,
                self.internal_transmission,
                self._fixed_filter_curve(pixel_rc),
            )
            if isinstance(value, SpectralCurve)
        )

    @abstractmethod
    def _fixed_filter_curve(self, pixel_rc: tuple[int, int]) -> SpectralCurve[Float] | None:
        """Return the filter table that restricts the pixel independent of ray or time."""

    def fraction_at_image[C: Float, W: Float, P: Float](
        self,
        entrance: EntranceOptics,
        pixel: RegisteredFootprint[C],
        epoch: datetime,
        xy: FloatArray[C],
        times: FloatArray[np.float64],
        waves: FloatArray[W],
        factor_dtype: np.dtype[P],
    ) -> FloatArray[np.float64]:
        """Evaluate pupil-to-active-area transport inside prevalidated image support.

        Returns:
            A fresh (N, K) float64 product of factors evaluated in factor_dtype.

        Raises:
            ValueError: A component returned invalid fractions. Component exceptions propagate.
        """
        xy, times, waves = (array.view() for array in (xy, times, waves))
        for coords in (xy, times, waves):
            coords.setflags(write=False)
        result = np.ones((times.size, waves.size), dtype=np.float64)
        result *= np.asarray(spectral_fraction(entrance.transmission, waves), dtype=factor_dtype)
        result *= np.asarray(
            spectral_fraction(self.internal_transmission, waves), dtype=factor_dtype
        )
        for factor in self._image_factors(entrance, pixel, epoch, xy, times, waves, factor_dtype):
            result *= factor
        return result

    @abstractmethod
    def _image_factors[C: Float, W: Float, P: Float](
        self,
        entrance: EntranceOptics,
        pixel: RegisteredFootprint[C],
        epoch: datetime,
        xy: FloatArray[C],
        times: FloatArray[np.float64],
        waves: FloatArray[W],
        dtype: np.dtype[P],
    ) -> Iterable[P | FloatArray[P]]:
        """Yield filter and PSF factors in working precision, excluding the objective."""

    def _bounded_image_xy[C: Float](
        self, pixel: RegisteredFootprint[C], xy: FloatArray[C]
    ) -> FloatArray[C]:
        """Absorb edge roundoff for an admitted ideal point image.

        Returns:
            The read-only image coordinates, clipped to the active rectangle for an ideal point.
        """
        if not isinstance(self.optical_psf, IdealPointImage):
            return xy
        bounded = np.clip(xy, *pixel.bounds_m)
        bounded.setflags(write=False)
        return bounded

    def _psf_fraction[C: Float, W: Float, P: Float](
        self,
        pixel: RegisteredFootprint[C],
        epoch: datetime,
        xy: FloatArray[C],
        times: FloatArray[np.float64],
        waves: FloatArray[W],
        dtype: np.dtype[P],
    ) -> P | FloatArray[P]:
        psf = self.optical_psf
        if isinstance(psf, IdealPointImage):
            return dtype.type(1)
        low, high = pixel.bounds_m
        if isinstance(psf, GaussianPSF):
            return gaussian_pixel_fraction(psf, low, high, xy).astype(dtype)
        fraction = psf.pixel_fraction(epoch, low, high, xy, times, waves, dtype)
        return _checked_fraction("PSF pixel fraction", fraction, (times.size, waves.size), dtype)


@dataclass(frozen=True, slots=True, eq=False)
class RegisteredFootprint[P: Float]:
    """Native pixel identity and its read-only rectangle corners in optical-plane metres."""

    pixel_rc: tuple[int, int]
    bounds_m: tuple[FloatArray[P], FloatArray[P]]


def _working_active_bounds[P: Float](
    placement: DetectorPlacement, pixel_rc: tuple[int, int], dtype: np.dtype[P]
) -> tuple[FloatArray[P], FloatArray[P]]:
    # At working precision, form the rectangle and its spread from the same rounded
    # dimensions so equal-width support edges remain coincident in the field partition.
    detector = placement.detector
    with np.errstate(over="ignore", invalid="ignore"):
        rc = np.asarray(pixel_rc, dtype=dtype)
        axis = np.asarray(placement.optical_axis_rc, dtype=dtype)
        pitch = np.asarray(detector.pitch_xy_m, dtype=dtype)
        center = (rc - axis)[::-1] * pitch
        half_width = np.asarray(detector.active_size_xy_m, dtype=dtype) / 2
        low, high = center - half_width, center + half_width
        full = np.asarray(
            [
                width == step
                for width, step in zip(detector.active_size_xy_m, detector.pitch_xy_m, strict=True)
            ],
            dtype=np.bool_,
        )
        if full.any():
            low[full] = (((rc - dtype.type(0.5)) - axis)[::-1] * pitch)[full]
            high[full] = (((rc + dtype.type(0.5)) - axis)[::-1] * pitch)[full]
    return low, high


def prepare_optical_filter(
    filter_: OpticalFilter, dtype: np.dtype[Float]
) -> tuple[OpticalFilter, tuple[FloatArray[Float], ...]]:
    """Prepare a fixed filter without modifying its calibration.

    Returns:
        The original or converted filter and the wavelength knots for exposure integration.
    """
    value = filter_.transmission
    if isinstance(value, SpectralCurve):
        curve = working_curve(value, dtype)
        if curve is not value:
            filter_ = replace(filter_, transmission=curve)
    return filter_, optical_filter_knots(filter_, dtype)


def pointwise_filter_fraction[C: Float, W: Float, P: Float](
    filter_: OpticalFilter,
    pixel: RegisteredFootprint[C],
    xy: FloatArray[C],
    waves: FloatArray[W],
    dtype: np.dtype[P],
) -> FloatArray[P]:
    """Evaluate an OpticalFilter on prevalidated, read-only image coordinates and wavelengths.

    Returns:
        Transmission fractions in dtype, broadcastable to (N, K).

    Raises:
        ValueError: A transmission law returns invalid fractions or a nonbroadcastable shape.
        Exceptions from the filter law propagate.
    """
    value = filter_.transmission
    if callable(value):
        fraction = value(pixel_rc=pixel.pixel_rc, focal_xy_m=xy, wavelength_nm=waves)
        return _checked_fraction("transmission", fraction, (xy.shape[0], waves.size), dtype)
    return np.asarray(spectral_fraction(value, waves), dtype=dtype)


def _require_sample_shapes(
    coordinates: FloatArray[Float], times_s: FloatArray[np.float64], width: int
) -> None:
    if times_s.ndim != 1 or coordinates.shape != (times_s.size, width):
        raise ValueError("calibration arrays must have matching sample axes")


def _checked_fraction[P: Float](
    name: str, value: Float | FloatArray[Float], shape: tuple[int, int], dtype: np.dtype[P]
) -> FloatArray[P]:
    if isinstance(value, np.ndarray):
        require_float_dtype(value.dtype)
        valid = ((value >= 0) & (value <= 1)).all()
    elif isinstance(value, (np.float32, np.float64)):
        valid = 0 <= value <= 1
    else:
        raise ValueError(f"{name} must return a NumPy float32 or float64 scalar or array")
    if not valid:
        raise ValueError(f"{name} must be finite and between zero and one")
    return np.broadcast_to(np.asarray(value, dtype=dtype), shape)
