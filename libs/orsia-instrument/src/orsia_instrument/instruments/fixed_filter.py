"""Acquire uniform images, native mosaic snapshots or registered mosaic scans."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..filters import FilterMosaic, OpticalFilter
from ..level1.formation import coadd, planned_coverage
from ..optics.fixed_filter import FixedFilterOptics
from ..products import Channel
from .base import Instrument

if TYPE_CHECKING:
    import numpy as np

    from orsia_foundations.arrays import FloatDenseMatrix
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.pose import PoseTrack
    from orsia_foundations.precision import Float

    from ..acquisition.scheduling import AcquisitionPlan
    from ..camera.psf import GaussianPSF, IdealPointImage, OpticalPSF
    from .base import Swath


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class _FixedFilters[T = None](Instrument[T]):
    optical_psf: IdealPointImage | GaussianPSF | OpticalPSF
    internal_transmission: SpectralCurve[Float] | float = 1.0

    def _channel(self, camera, timing, i, rc, field):
        band = camera.instrument.filter_at(rc).band_id or timing.pixels.at(i).detector
        return Channel(band, field)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class FixedFilterImager[T = None](_FixedFilters[T]):
    """Record one image per exposure, with one radiance per native pixel.

    Attributes:
        filter: Uniform filter covering the whole detector.
        optical_psf: Point image at the detector.
        internal_transmission: Additional throughput fraction, constant or tabulated in nm.
    """

    filter: OpticalFilter

    def _optics(self):
        return FixedFilterOptics(
            self.filter, self.optical_psf, internal_transmission=self.internal_transmission
        )

    def _check_camera(self, camera):
        Instrument._check_camera(self, camera)
        if not isinstance(camera.instrument.filter, OpticalFilter):
            raise ValueError("a uniform image requires one filter; use MosaicImager for a mosaic")

    def _cycle(self, start, pixel, channel):
        return start, (pixel.row, pixel.col)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class MosaicImager[T = None](_FixedFilters[T]):
    """Read a repeated motif per exposure or scan the same ground cells in all bands.

    Attributes:
        mosaic: Mounted filters with one distinct identifier per filter object.
        optical_psf: Point image at the detector.
        internal_transmission: Additional throughput fraction, constant or tabulated in nm.
        pattern_rc: Snapshot motif height and width in native pixels. Each position
            retains its own view and radiance in read order.
        swath: Scan grid and coverage criterion, instead of a snapshot motif.
        bands: Optional scan cube order. Defaults to first occurrence in row-major order.
    """

    mosaic: FilterMosaic
    pattern_rc: tuple[int, int] | None = None
    swath: Swath | None = None
    bands: tuple[str, ...] | None = None

    def _optics(self):
        if (self.pattern_rc is None) == (self.swath is None):
            raise ValueError("specify pattern_rc for a snapshot or swath for a scan")
        if self.pattern_rc is not None and self.bands is not None:
            raise ValueError("band order applies only to a mosaic scan")
        return FixedFilterOptics(
            self.mosaic, self.optical_psf, internal_transmission=self.internal_transmission
        )

    def _check_camera(self, camera):
        Instrument._check_camera(self, camera)
        mosaic = camera.instrument.filter
        if not isinstance(mosaic, FilterMosaic):
            raise ValueError("MosaicImager requires a filter mosaic")
        rows, cols = camera.fpa.placement().detector.shape_rc
        height, width = self.pattern_rc or (rows, cols)
        if min(height, width) < 1 or rows % height or cols % width:
            raise ValueError("invalid motif")
        filters = {}
        for r in range(rows):
            for c in range(cols):
                current = mosaic.filter_at((r, c))
                if (
                    not current.band_id
                    or filters.setdefault(current.band_id, current) is not current
                ):
                    raise ValueError("each mosaic band must identify one filter")
                if self.pattern_rc is not None and current is not mosaic.filter_at(
                    (r % height, c % width)
                ):
                    raise ValueError("mosaic does not repeat the declared motif")
        if self.swath is not None:
            if self.bands is None:
                object.__setattr__(self, "bands", tuple(filters))
            elif set(self.bands) != filters.keys() or len(self.bands) != len(filters):
                raise ValueError("mosaic requires each named band exactly once")

    def _cycle(self, start, pixel, channel):
        assert self.pattern_rc is not None
        h, w = self.pattern_rc
        return start, (pixel.row // h, pixel.col // w)

    def _rows(self, axis, indices, scale, optics, basis, area):
        if self.bands is None:
            return Instrument._rows(self, axis, indices, scale, optics, basis, area)
        return [
            coadd(
                axis,
                [i for i in indices if axis.samples[i].channel.band == band],
                scale,
                area,
                band,
            )
            for band in self.bands
        ]

    def planned_coverage(
        self, plan: AcquisitionPlan, pose_track: PoseTrack
    ) -> FloatDenseMatrix[np.float64]:
        """Estimate common coverage from `plan` and predicted `pose_track`.

        Returns:
            Fractions by swath line and cross-track cell before radiometric admission.
        Raises:
            ValueError: This is a snapshot or the geometry is incompatible.
        """
        if self.swath is None:
            raise ValueError("planned coverage requires a mosaic scan")
        return planned_coverage(self, plan.resolve(), pose_track)
