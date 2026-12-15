"""Scan a linear variable filter across the ground."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..channels import focal_center
from ..instrument import Instrument
from ..optics.linear_variable_filter import LinearVariableFilterOptics
from ..products import Channel

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float

    from ..filters import LinearVariableFilter
    from ..instrument import Swath
    from ..psf import GaussianPSF, IdealPointImage, OpticalPSF


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class LinearVariableFilterImager[T = None](Instrument[T]):
    """Keep a separate radiance for every filter position observed on each swath cell.

    Attributes:
        filter: Passband and spatial gradient along one focal-plane axis.
        optical_psf: Point image at the filter.
        internal_transmission: Additional throughput fraction, constant or tabulated in nm.
        swath: Ground cells and required coverage for the scan.
    """

    filter: LinearVariableFilter
    optical_psf: IdealPointImage | GaussianPSF | OpticalPSF
    internal_transmission: SpectralCurve[Float] | float = 1.0
    swath: Swath = field()

    def _optics(self):
        return LinearVariableFilterOptics(
            self.filter, self.optical_psf, internal_transmission=self.internal_transmission
        )

    def _channel(self, camera, timing, i, rc, field):
        xy = focal_center(field, camera.entrance.focal_length_m)
        return Channel(
            timing.pixels.at(i).detector, field, filter_m=xy[camera.instrument.filter.axis_index]
        )
