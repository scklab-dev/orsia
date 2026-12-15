"""Transport pupil photons through a rectangular slit and a linear spectrograph."""

from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
from typing import Self

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray, FloatDType, require_float_dtype
from orsia_foundations.time import TimeInterval

from ..camera.components import (
    DetectorPlacement,
    EntranceOptics,
    FocalPlaneArray,
    require_spectral_fraction,
    spectral_fraction,
)
from ..camera.projection import active_rectangle_m
from ..camera.psf import GaussianPSF, IdealPointImage, gaussian_pixel_fraction, image_transitions
from .model import (
    FieldWindow,
    PixelOpticalSupport,
    SpectralKnots,
    covered_wavelengths,
    intersect_wavelength_intervals,
    partition_axis,
    validate_coordinates,
    working_spectral_fraction,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SlitOptics:
    """Model geometric slit selection, linear dispersion and a detector-plane PSF.

    The slit is in the objective's ideal focal plane, with no blur before the slit.
    Detector x and y increase with column and row, respectively. Relative to the
    detector reference, the nominal image is (mx*x + D*(wavelength - reference), my*y),
    where (x, y) is the position in the slit plane relative to the optical axis.
    Geometry uses float64.

    Attributes:
        slit_x_bounds_m: Increasing x bounds in metres across the slit.
        slit_y_bounds_m: Increasing y bounds in metres along the slit.
        reference_detector_rc: Continuous detector (row, column) for the slit-plane
            origin at reference_wavelength_nm. The reference can lie outside the FPA.
        reference_wavelength_nm: Positive reference vacuum wavelength in nm.
        magnification_xy: Nonzero, signed dimensionless magnifications from slit to detector.
        dispersion_m_per_nm: Nonzero, signed change of detector x per vacuum nm.
        optical_psf: Ideal point image or separable truncated Gaussian at the detector.
        internal_transmission: Absolute transmission from the slit exit to the detector,
            excluding collection by the PSF and QE. Use a constant or a SpectralCurve in
            vacuum nm with fractions in [0, 1]. The default is 1.0.

    Raises:
        ValueError: Invalid geometry or internal transmission.
    """

    slit_x_bounds_m: tuple[float, float]
    slit_y_bounds_m: tuple[float, float]
    reference_detector_rc: tuple[float, float]
    reference_wavelength_nm: float
    magnification_xy: tuple[float, float]
    dispersion_m_per_nm: float
    optical_psf: IdealPointImage | GaussianPSF
    internal_transmission: SpectralCurve[Float] | float = 1.0

    def __post_init__(self) -> None:
        require_spectral_fraction(self.internal_transmission, "internal transmission")
        if not isfinite(self.reference_wavelength_nm) or self.reference_wavelength_nm <= 0:
            raise ValueError("reference wavelength must be finite and positive")
        if not isfinite(self.dispersion_m_per_nm) or self.dispersion_m_per_nm == 0:
            raise ValueError("dispersion must be finite and nonzero")
        if not all(map(isfinite, self.reference_detector_rc)):
            raise ValueError("detector reference coordinates must be finite")
        for (lo, hi), scale in zip(
            (self.slit_x_bounds_m, self.slit_y_bounds_m), self.magnification_xy, strict=True
        ):
            if not isfinite(lo) or not isfinite(hi) or lo >= hi:
                raise ValueError("slit bounds must be finite and increasing")
            if scale == 0 or not all(map(isfinite, (scale, lo * scale, hi * scale))):
                raise ValueError("slit magnification must be finite and nonzero with finite images")

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Check that the slit is resolvable with this objective and detector layout.

        Args:
            entrance: Objective whose focal plane contains the slit.
            fpa: Detector registered to reference_detector_rc.
        Raises:
            ValueError: Slit slopes or the detector's outer pixel bounds cannot be resolved.
        """
        f = entrance.focal_length_m
        for lo, hi in (self.slit_x_bounds_m, self.slit_y_bounds_m):
            if not (isfinite(lo / f) and isfinite(hi / f) and lo / f < hi / f):
                raise ValueError("projected slit bounds must be finite and increasing")
        detector = fpa.placement().detector
        rows, cols = detector.shape_rc
        for pixel in ((0, 0), (rows - 1, cols - 1)):
            active_rectangle_m(detector, pixel, self.reference_detector_rc)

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

        Inputs follow OpticalInstrument. The ideal image uses lower-inclusive,
        upper-exclusive detector edges. Slit edges are included. The model gives zero
        outside the common domain of the objective and internal transmission tables.

        Returns:
            A fresh float64 (N, K) array in sample order. Optical factors are rounded to
            working_dtype before multiplication in float64.
        Raises:
            TypeError: A pixel index is not integral.
            ValueError: Samples, pixel or working dtype are invalid, or pixel bounds are unresolved.
        """
        if times_s.ndim != 1 or directions_i.shape != (times_s.size, 3):
            raise ValueError("expected paired directions (N, 3) and times (N,)")
        validate_coordinates(epoch, directions_i, times_s, wavelength_nm)
        dtype = np.dtype(working_dtype)
        require_float_dtype(dtype)
        low, high = active_rectangle_m(placement.detector, pixel_rc, self.reference_detector_rc)
        result = np.zeros((times_s.size, wavelength_nm.size), dtype=np.float64)
        if self.internal_transmission == 0:
            return result
        active, xy = self._slit_positions(entrance, directions_i)
        if not active.any():
            return result
        coverage = tuple(curve.coverage for curve in self._spectral_curves(entrance))
        spectral = covered_wavelengths(wavelength_nm, coverage)
        if spectral.any():
            waves = wavelength_nm[spectral]
            fraction = self._image_fraction(low, high, xy[active], waves).astype(dtype)
            throughput = fraction.astype(np.float64)
            for value in (entrance.transmission, self.internal_transmission):
                throughput *= np.asarray(spectral_fraction(value, waves), dtype=dtype)
            result[np.ix_(active, spectral)] = throughput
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
        """Declare the slit field and the pixel's wavelength interval for each ray.

        Inputs follow OpticalInstrument. The model is fixed throughout the exposure.

        Returns:
            Field windows clipped along the slit to the pixel's expanded active area and
            split across the slit at projected optical band edges and in-band detector QE
            knots. QE adds subdivision hints only; a static-in-time callback declares the
            geometric band intersected with the optical table domain, before QE.
            An unreachable row or a constant zero internal transmission gives empty support.
        Raises:
            TypeError: A pixel index is not integral.
            ValueError: Pixel bounds or the wavelength limits cannot be resolved.
        """
        low, high = active_rectangle_m(placement.detector, pixel_rc, self.reference_detector_rc)
        dtype = np.dtype(working_dtype)
        require_float_dtype(dtype)
        domain = None
        for curve in self._spectral_curves(entrance):
            domain = intersect_wavelength_intervals(domain, curve.coverage.intervals)
        if self.internal_transmission == 0 or domain == ():
            return PixelOpticalSupport((), ())
        psf = self.optical_psf
        radius = psf.support_radius_xy_m if isinstance(psf, GaussianPSF) else (0.0, 0.0)
        x_edges = image_transitions(float(low[0]), float(high[0]), psf, 0)
        y_edges = image_transitions(float(low[1]), float(high[1]), psf, 1)
        with np.errstate(over="ignore"):
            low, high = low - radius, high + radius
        if not (np.isfinite(low) & np.isfinite(high)).all():
            raise ValueError("detector bounds expanded by the optical PSF must be finite")
        mx, my = self.magnification_xy
        y0, y1 = sorted((float(low[1]) / my, float(high[1]) / my))
        y0, y1 = max(y0, self.slit_y_bounds_m[0]), min(y1, self.slit_y_bounds_m[1])
        if y0 >= y1:
            return PixelOpticalSupport((), ())
        min_wave = float(np.finfo(dtype).smallest_subnormal)
        x0, x1 = float(low[0]), float(high[0])

        def bands_at(
            ray: FloatArray[Float], _epoch: datetime, _time_s: float
        ) -> tuple[tuple[float, float], ...]:
            valid, xy = self._slit_positions(entrance, ray[None, :])
            x, y = map(float, xy[0])
            if not valid[0] or not y0 <= y <= y1:
                return ()
            band = self._wavelength_band(x0, x1, mx * x, min_wave)
            return intersect_wavelength_intervals(band, domain) or ()

        x_cuts = self._across_slit_cuts(x_edges, domain, placement.detector.quantum_efficiency)
        windows = tuple(
            FieldWindow(x_bounds, y_bounds, entrance.focal_length_m)
            for x_bounds in partition_axis(self.slit_x_bounds_m, x_cuts)
            for y_bounds in partition_axis((y0, y1), tuple(edge / my for edge in y_edges))
        )
        knots = self._psf_knots_at(entrance, x_edges) if isinstance(psf, GaussianPSF) else None
        return PixelOpticalSupport(windows, bands_at, knots)

    def _across_slit_cuts(
        self,
        x_edges_m: tuple[float, ...],
        optical_domain_nm: tuple[tuple[float, float], ...] | None,
        qe: SpectralCurve[Float] | float,
    ) -> tuple[float, ...]:
        """Project spectral breakpoints onto the slit at detector image transitions.

        Returns:
            Candidate x coordinates in slit-plane metres, before sorting and clipping to the slit.
        """
        partition_waves = [wave for interval in optical_domain_nm or () for wave in interval]
        if isinstance(qe, SpectralCurve):
            # Spectral integration sees QE knots only after an angular node is chosen.
            # Project them across the slit to resolve narrow QE features in the angular rule.
            partition_waves.extend(
                wave
                for wave in map(float, qe.wavelength_nm)
                if optical_domain_nm is None or any(lo < wave < hi for lo, hi in optical_domain_nm)
            )
        mx = self.magnification_xy[0]
        return tuple(
            (edge - self.dispersion_m_per_nm * (wave - self.reference_wavelength_nm)) / mx
            for wave in partition_waves
            for edge in x_edges_m
        )

    def _psf_knots_at(self, entrance: EntranceOptics, edges_m: tuple[float, ...]) -> SpectralKnots:
        def knots_at(
            ray: FloatArray[Float],
            _epoch: datetime,
            _time_s: float,
            bands: tuple[tuple[float, float], ...],
        ) -> FloatArray[np.float64]:
            valid, xy = self._slit_positions(entrance, ray[None, :])
            if not valid[0]:
                return np.empty(0, dtype=np.float64)
            offset = self.magnification_xy[0] * float(xy[0, 0])
            waves = (
                self.reference_wavelength_nm + (edge - offset) / self.dispersion_m_per_nm
                for edge in edges_m
            )
            return np.array(
                sorted({w for w in waves if any(lo < w < hi for lo, hi in bands)}),
                dtype=np.float64,
            )

        return knots_at

    def spectral_calibration(
        self, entrance: EntranceOptics, *, working_dtype: FloatDType[Float]
    ) -> tuple[EntranceOptics, Self, tuple[FloatArray[Float], ...]]:
        """Prepare transmission tables for integration without changing geometry.

        Args:
            entrance: Objective with scalar or tabulated transmission.
            working_dtype: Float32 or float64 precision of the integration coordinates.
        Returns:
            The prepared objective and spectrometer, and the wavelength knots of their tables.
        Raises:
            ValueError: A tabulated wavelength grid cannot be resolved in working_dtype.
        """
        dtype = np.dtype(working_dtype)
        objective, objective_knots = working_spectral_fraction(entrance.transmission, dtype)
        if objective is not entrance.transmission:
            entrance = replace(entrance, transmission=objective)
        internal, internal_knots = working_spectral_fraction(self.internal_transmission, dtype)
        instrument = (
            self
            if internal is self.internal_transmission
            else replace(self, internal_transmission=internal)
        )
        return entrance, instrument, objective_knots + internal_knots

    def _spectral_curves(self, entrance: EntranceOptics) -> tuple[SpectralCurve[Float], ...]:
        return tuple(
            value
            for value in (entrance.transmission, self.internal_transmission)
            if isinstance(value, SpectralCurve)
        )

    def _slit_positions(
        self, entrance: EntranceOptics, rays: FloatArray[Float]
    ) -> tuple[NDArray[np.bool_], FloatArray[np.float64]]:
        valid, xy = entrance.focal_xy(rays)
        for axis, (lo, hi) in enumerate((self.slit_x_bounds_m, self.slit_y_bounds_m)):
            valid &= (lo <= xy[:, axis]) & (xy[:, axis] <= hi)
        return valid, xy

    def _wavelength_band(
        self, x0: float, x1: float, offset: float, min_wave: float
    ) -> tuple[tuple[float, float], ...]:
        """Invert the expanded detector x interval at a given across-slit offset.

        Returns:
            The positive wavelength interval in vacuum nm, or no band.
        Raises:
            ValueError: The interval is unbounded or collapses at float64 precision.
        """
        ref, slope = self.reference_wavelength_nm, self.dispersion_m_per_nm
        lo, hi = sorted((ref + (x0 - offset) / slope, ref + (x1 - offset) / slope))
        if hi <= min_wave:
            return ()
        if not isfinite(hi) or lo == hi:
            raise ValueError("dispersed wavelength bounds cannot be resolved")
        return ((max(min_wave, lo), hi),)

    def _image_fraction(
        self,
        low: FloatArray[np.float64],
        high: FloatArray[np.float64],
        slit_xy: FloatArray[np.float64],
        waves: FloatArray[Float],
    ) -> FloatArray[np.float64]:
        """Integrate the retained point image separately for each ray-wavelength pair.

        Returns:
            A fresh (N, K) array of geometric and PSF fractions, without transmission factors.
        """
        mx, my = self.magnification_xy
        with np.errstate(over="ignore"):
            dx = self.dispersion_m_per_nm * (
                waves.astype(np.float64, copy=False) - self.reference_wavelength_nm
            )
            x = mx * slit_xy[:, :1] + dx
        y = my * slit_xy[:, 1:2]
        psf = self.optical_psf
        if isinstance(psf, IdealPointImage):
            return ((low[0] <= x) & (x < high[0]) & (low[1] <= y) & (y < high[1])).astype(
                np.float64
            )
        centres = np.empty((*x.shape, 2), dtype=np.float64)
        centres[..., 0], centres[..., 1] = x, y
        return gaussian_pixel_fraction(psf, low, high, centres.reshape(-1, 2)).reshape(x.shape)
