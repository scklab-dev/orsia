"""Acquire multi-order Fabry-Perot measurements along a swath."""

from dataclasses import dataclass, field
from math import atan, hypot
from typing import TYPE_CHECKING, ClassVar

from ..channels import focal_center
from ..instrument import Instrument
from ..optics.fabry_perot import FabryPerotOptics
from ..products import Channel

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float

    from ..filters import FabryPerotFilter
    from ..instrument import Swath
    from ..psf import GaussianPSF, IdealPointImage, OpticalPSF


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class FabryPerotImager[T = None](Instrument[T]):
    """Keep each incidence-dependent integrated radiance on the observed ground cell.

    Attributes:
        filter: Etalon and order-sorting filter.
        optical_psf: Point image at the detector.
        internal_transmission: Additional throughput fraction, constant or tabulated in nm.
        swath: Ground cells and required coverage for the scan.
    """

    filter: FabryPerotFilter
    optical_psf: IdealPointImage | GaussianPSF | OpticalPSF
    internal_transmission: SpectralCurve[Float] | float = 1.0
    swath: Swath = field()
    modulated: ClassVar[bool] = True

    def _optics(self):
        return FabryPerotOptics(
            self.filter, self.optical_psf, internal_transmission=self.internal_transmission
        )

    def _channel(self, camera, timing, i, rc, field):
        focal = camera.entrance.focal_length_m
        x, y = focal_center(field, focal)
        return Channel(timing.pixels.at(i).detector, field, incidence_rad=atan(hypot(x, y) / focal))
