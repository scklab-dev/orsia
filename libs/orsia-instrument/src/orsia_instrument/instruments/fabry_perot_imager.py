"""Image through a Fabry-Perot etalon with resonances set by each ray's incidence angle."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..filters.fabry_perot import FabryPerotFilter
from ..projection import forward_slopes, slopes_to_focal_plane
from .filter_based_imager import FilterBasedImager
from .optical_instrument import PixelOpticalSupport, working_curve

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float, FloatArray, FloatDType

    from ..components import EntranceOptics
    from .filter_based_imager import RegisteredFootprint
    from .optical_instrument import FieldWindow, SpectralKnots


@dataclass(frozen=True, slots=True)
class FabryPerotImager(FilterBasedImager[FabryPerotFilter]):
    """Multiply the ray's Airy response and order sorter by the collected PSF mass."""

    def _fixed_filter_curve(self, pixel_rc: tuple[int, int]) -> SpectralCurve[Float]:
        return self.filter.order_sorting_transmission

    def _prepare_filter(
        self, dtype: np.dtype[Float]
    ) -> tuple[FabryPerotFilter, tuple[FloatArray[Float], ...]]:
        etalon = self.filter
        curve = working_curve(etalon.order_sorting_transmission, dtype)
        prepared = (
            etalon
            if curve is etalon.order_sorting_transmission
            else replace(etalon, order_sorting_transmission=curve)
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
        etalon = self.filter
        yield etalon.order_sorting_transmission.evaluate(waves).astype(dtype, copy=False)
        yield etalon.airy_fraction(xy, entrance.focal_length_m, waves).astype(dtype)
        yield self._psf_fraction(pixel, epoch, xy, times, waves, dtype)

    def _pixel_support(
        self,
        entrance: EntranceOptics,
        window: FieldWindow,
        bands: tuple[tuple[float, float], ...] | None,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        knots_at = (
            self._etalon_knots_at(entrance, working_dtype)
            if self.filter.reflectivity and bands
            else None
        )
        return PixelOpticalSupport((window,), bands, spectral_knots_nm=knots_at)

    def _etalon_knots_at(
        self,
        entrance: EntranceOptics,
        working_dtype: FloatDType[Float],
    ) -> SpectralKnots:
        etalon = self.filter

        def knots_at(
            ray: FloatArray[Float],
            _epoch: datetime,
            _time_s: float,
            bands: tuple[tuple[float, float], ...],
        ) -> FloatArray[np.float64]:
            if ray[2] <= 0:
                return np.empty(0, dtype=np.float64)
            _, slopes = forward_slopes(ray[None, :])
            xy = slopes_to_focal_plane(slopes, entrance.focal_length_m)
            return etalon.wavelength_partition(xy, entrance.focal_length_m, bands, working_dtype)

        return knots_at
