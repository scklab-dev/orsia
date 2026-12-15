"""Apply a fixed filter or a mosaic of fixed filters to the active detector pixels."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from orsia_foundations.curves import SpectralCurve

from ..filters.mosaic import FilterMosaic
from ..filters.optical_filter import OpticalFilter
from .filter_based_imager import (
    FilterBasedImager,
    pointwise_filter_fraction,
    prepare_optical_filter,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    import numpy as np

    from orsia_foundations.precision import Float, FloatArray

    from ..components import EntranceOptics, FocalPlaneArray
    from .filter_based_imager import RegisteredFootprint


@dataclass(frozen=True, slots=True)
class FixedFilterImager(FilterBasedImager[OpticalFilter | FilterMosaic]):
    """Use one OpticalFilter for the detector or one per block in a FilterMosaic.

    The receiving pixel selects the mounted filter. A callable transmission can depend on
    the native index of that pixel and the nominal image position.
    """

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Check the projected field and require any mosaic to cover the full detector.

        Args:
            entrance: Objective that defines central projection.
            fpa: Detector whose native shape must match the mosaic's covered shape, if any.

        Raises:
            ValueError: The projected field is invalid or mosaic coverage differs from the FPA.
        """
        FilterBasedImager.validate_attachment(self, entrance, fpa)
        filter_ = self.filter
        if isinstance(filter_, FilterMosaic) and any(
            filter_.detector_shape_rc != p.detector.shape_rc for p in fpa.placements
        ):
            raise ValueError("filter mosaic detector_shape_rc must match the FPA shape_rc")

    def filter_at(self, pixel_rc: tuple[int, int]) -> OpticalFilter:
        """Identify the channel at native (row, column) `pixel_rc`.

        Returns:
            The mounted filter shared by all pixels in the block.
        Raises:
            ValueError: The pixel lies outside a mosaic.
        """
        filter_ = self.filter
        return filter_.filter_at(pixel_rc) if isinstance(filter_, FilterMosaic) else filter_

    def _fixed_filter_curve(self, pixel_rc: tuple[int, int]) -> SpectralCurve[Float] | None:
        value = self.filter_at(pixel_rc).transmission
        return value if isinstance(value, SpectralCurve) else None

    def _prepare_filter(
        self, dtype: np.dtype[Float]
    ) -> tuple[OpticalFilter | FilterMosaic, tuple[FloatArray[Float], ...]]:
        filter_ = self.filter
        if isinstance(filter_, OpticalFilter):
            return prepare_optical_filter(filter_, dtype)

        knots: list[FloatArray[Float]] = []

        def prepare(block_filter: OpticalFilter) -> OpticalFilter:
            prepared, breaks = prepare_optical_filter(block_filter, dtype)
            knots.extend(breaks)
            return prepared

        mosaic = filter_._map_filters(prepare)
        return mosaic, tuple(knots)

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
        yield pointwise_filter_fraction(
            self.filter_at(pixel.pixel_rc), pixel, self._bounded_image_xy(pixel, xy), waves, dtype
        )
        yield self._psf_fraction(pixel, epoch, xy, times, waves, dtype)
