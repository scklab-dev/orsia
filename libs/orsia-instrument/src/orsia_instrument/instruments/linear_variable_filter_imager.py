"""Integrate the position-dependent transmission of a focal-plane linear variable filter."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..filters.linear_variable import LinearVariableFilter
from ..psf import GaussianPSF, OpticalPSF
from .filter_based_imager import FilterBasedImager
from .optical_instrument import (
    PixelOpticalSupport,
    intersect_wavelength_intervals,
    partition_axis,
    working_curve,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from datetime import datetime

    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float, FloatArray, FloatDType

    from ..components import EntranceOptics, FocalPlaneArray
    from .filter_based_imager import RegisteredFootprint
    from .optical_instrument import FieldWindow, SpectralKnots


@dataclass(frozen=True, slots=True)
class LinearVariableFilterImager(FilterBasedImager[LinearVariableFilter]):
    """Integrate the shifted filter profile over each illuminated active rectangle.

    A nonzero gradient requires IdealPointImage or GaussianPSF. A zero gradient uses
    the reference curve uniformly across the detector with any supported optical PSF.
    """

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Check the projected field and the wavelength profile across the active detector.

        Args:
            entrance: Objective that defines central projection.
            fpa: Detector whose active extents delimit the shifted wavelength profiles.

        Raises:
            ValueError: The projected field or shifted wavelengths are invalid, or the PSF
                cannot be integrated with a nonzero gradient.
        """
        FilterBasedImager.validate_attachment(self, entrance, fpa)
        lvf = self.filter
        if lvf.gradient_nm_per_m == 0:
            return
        if isinstance(self.optical_psf, OpticalPSF):
            raise ValueError("a nonuniform LVF requires IdealPointImage or GaussianPSF")
        axis = lvf.axis_index
        for placement in fpa.placements:
            rows, cols = placement.detector.shape_rc
            first, _ = placement.active_bounds_m((0, 0))
            _, last = placement.active_bounds_m((rows - 1, cols - 1))
            lvf.shifted_knots(np.array([first[axis], last[axis]], dtype=np.float64))

    def _fixed_filter_curve(self, pixel_rc: tuple[int, int]) -> SpectralCurve[Float] | None:
        lvf = self.filter
        return lvf.reference_transmission if lvf.gradient_nm_per_m == 0 else None

    def _prepare_filter(
        self, dtype: np.dtype[Float]
    ) -> tuple[LinearVariableFilter, tuple[FloatArray[Float], ...]]:
        lvf = self.filter
        if lvf.gradient_nm_per_m != 0:
            # Shift the original precision knots first; the integrator rounds the moving breaks.
            return lvf, ()
        curve = working_curve(lvf.reference_transmission, dtype)
        prepared = (
            lvf
            if curve is lvf.reference_transmission
            else replace(lvf, reference_transmission=curve)
        )
        return prepared, (curve.wavelength_nm,)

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
        lvf = self.filter
        if lvf.gradient_nm_per_m == 0:
            yield lvf.reference_transmission.evaluate(waves).astype(dtype, copy=False)
            yield self._psf_fraction(pixel, epoch, xy, times, waves, dtype)
            return
        psf = self.optical_psf
        if isinstance(psf, OpticalPSF):
            raise ValueError("a nonuniform LVF requires IdealPointImage or GaussianPSF")
        coupled = (
            lvf.gaussian_fraction(psf, pixel.bounds_m, xy, waves)
            if isinstance(psf, GaussianPSF)
            else lvf.point_fraction(self._bounded_image_xy(pixel, xy), waves)
        )
        yield coupled.astype(dtype)

    def _pixel_support(
        self,
        entrance: EntranceOptics,
        window: FieldWindow,
        bands: tuple[tuple[float, float], ...] | None,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        lvf = self.filter
        if lvf.gradient_nm_per_m == 0:
            return PixelOpticalSupport((window,), bands)
        bounds = window.x_bounds_m if lvf.axis == "x" else window.y_bounds_m
        windows = _lvf_windows(window, lvf, bands)
        bands_at, knots_at = self._lvf_spectrum_at(bounds, entrance, bands)
        return PixelOpticalSupport(windows, bands_at, spectral_knots_nm=knots_at)

    def _lvf_spectrum_at(
        self,
        bounds_m: tuple[float, float],
        entrance: EntranceOptics,
        bands: tuple[tuple[float, float], ...] | None,
    ) -> tuple[
        Callable[[FloatArray[Float], datetime, float], tuple[tuple[float, float], ...]],
        SpectralKnots,
    ]:
        """Build the local support and breaks from the same illuminated LVF interval.

        Returns:
            Ray-dependent callbacks for the optical bands and shifted wavelength knots.
        """
        lvf = self.filter
        low, high = bounds_m
        axis = lvf.axis_index
        psf = self.optical_psf
        radius = psf.support_radius_xy_m[axis] if isinstance(psf, GaussianPSF) else 0.0

        def shifted_at(ray: FloatArray[Float]) -> FloatArray[np.float64]:
            if ray[2] <= 0:
                return np.empty(0, dtype=np.float64)
            position = float((ray[axis] / ray[2]) * ray.dtype.type(entrance.focal_length_m))
            if radius == 0:
                edges = (min(max(position, low), high),)
            else:
                edges = (max(low, position - radius), min(high, position + radius))
                if edges[0] >= edges[1]:
                    return np.empty(0, dtype=np.float64)
            return lvf.shifted_knots(np.array(edges, dtype=np.float64))

        def bands_at(
            ray: FloatArray[Float], _epoch: datetime, _time_s: float
        ) -> tuple[tuple[float, float], ...]:
            shifted = shifted_at(ray)
            if not shifted.size:
                return ()
            union = ((float(shifted[:, 0].min()), float(shifted[:, -1].max())),)
            return intersect_wavelength_intervals(bands, union) or ()

        def knots_at(
            ray: FloatArray[Float],
            _epoch: datetime,
            _time_s: float,
            _bands: tuple[tuple[float, float], ...],
        ) -> FloatArray[np.float64]:
            return np.unique(shifted_at(ray))

        return bands_at, knots_at


def _lvf_windows(
    window: FieldWindow, lvf: LinearVariableFilter, bands: tuple[tuple[float, float], ...] | None
) -> tuple[FieldWindow, ...]:
    """Project the first and last passband contacts into the active rectangle.

    Returns:
        Windows of the active rectangle split along the gradient axis at projected contacts.
    """
    if bands is None:
        return (window,)
    if not bands:
        return ()
    grid = lvf.reference_transmission.wavelength_nm
    cuts = tuple(
        lvf.reference_position_m + (edge - float(wave)) / lvf.gradient_nm_per_m
        for band in bands
        for edge in band
        for wave in (grid[0], grid[-1])
    )
    if lvf.axis == "x":
        return tuple(replace(window, x_bounds_m=b) for b in partition_axis(window.x_bounds_m, cuts))
    return tuple(replace(window, y_bounds_m=b) for b in partition_axis(window.y_bounds_m, cuts))
