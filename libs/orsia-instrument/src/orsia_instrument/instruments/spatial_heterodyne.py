"""Reconstruct a spectrum from spatial fringes per field and exposure."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from ..level1.formation import reconstruct
from ..optics.model import FieldWindow
from ..optics.spatial_heterodyne import SHSPortRegion, SpatialHeterodyneOptics
from ..products import Channel
from .base import Instrument, Reconstruction

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class SpatialHeterodyneSpectrometer[T = None](Instrument[T]):
    """Reconstruct a spectrum from spatial fringes per field and exposure.

    Attributes:
        littrow_wavenumber_m_inv: Littrow vacuum wavenumber in m⁻¹.
        littrow_angle_rad: Littrow angle in radians, strictly between zero and pi/2.
        magnification: Signed nonzero scale from the grating plane to detector x.
        row_fields: One disjoint hard angular window per sky row, in increasing native row order
            within each region. Both projected axes must have finite, strictly increasing bounds.
            All fringe columns share the row field.
        transmission: Absolute filter transmission with finite characterised support.
        plus_region: Native pixel region for the plus port.
        minus_region: Optional minus port region, disjoint from and the same shape as
            the plus region. An omitted minus port is lost without redistribution.
        visibility: Fringe visibility in [0, 1].
        internal_transmission: Absolute throughput of the optics common to both outputs,
            excluding the objective, input filter, port split and detector collection.
            Use a constant or a SpectralCurve in vacuum nm with fractions in [0, 1].
            The default is 1.0.
        reconstruction: Vacuum wavenumber basis, window and rank threshold.
    """

    reconstruction: Reconstruction = field()
    modulated: ClassVar[bool] = True
    littrow_wavenumber_m_inv: float
    littrow_angle_rad: float
    magnification: float
    row_fields: tuple[FieldWindow, ...]
    transmission: SpectralCurve[Float]
    plus_region: SHSPortRegion
    minus_region: SHSPortRegion | None = None
    visibility: float = 1.0
    internal_transmission: SpectralCurve[Float] | float = field(default=1.0, kw_only=True)

    def _optics(self):
        return SpatialHeterodyneOptics(
            littrow_wavenumber_m_inv=self.littrow_wavenumber_m_inv,
            littrow_angle_rad=self.littrow_angle_rad,
            magnification=self.magnification,
            row_fields=self.row_fields,
            transmission=self.transmission,
            plus_region=self.plus_region,
            minus_region=self.minus_region,
            visibility=self.visibility,
            internal_transmission=self.internal_transmission,
        )

    def _channel(self, camera, timing, i, rc, field):
        model = camera.instrument
        band = timing.pixels.at(i).detector
        placement = camera.fpa.placement(band)
        return Channel(band, field, model.port_at(rc), fringe_m=model.fringe_pixel(placement, rc))

    def _rows(self, axis, indices, scale, optics, basis, area):
        sigma = self.reconstruction.wavenumbers_m_inv
        return reconstruct(
            self.reconstruction,
            axis,
            indices,
            scale,
            basis,
            ambiguous=sigma[0] < optics.littrow_wavenumber_m_inv < sigma[-1],
        )
