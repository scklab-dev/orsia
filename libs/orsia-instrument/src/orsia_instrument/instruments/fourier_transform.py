"""Reconstruct spectra from a stepped optical path difference sweep."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from ..formation import reconstruct
from ..instrument import Instrument
from ..optics.two_beam import InterferometerOutputPort, SteppedOPD, TwoBeamOptics
from .opd_sampling import fringe_channel

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float

    from ..instrument import Reconstruction, Swath


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class FourierTransformSpectrometer[T = None](Instrument[T]):
    """Invert a sweep across exposures for each field or registered swath cell.

    Attributes:
        sweep: Signed OPDs in metres and the times at which the path changes.
        reconstruction: Vacuum wavenumber basis, window and rank threshold.
        swath: Optional common ground support for a moving field.
        plus_port: Positive fringe output, if present.
        minus_port: Negative fringe output, if present.
        visibility: Fringe visibility in [0, 1].
        transmission: Absolute filter throughput, constant or tabulated in nm.
    """

    sweep: SteppedOPD
    reconstruction: Reconstruction = field()
    swath: Swath | None = None
    plus_port: InterferometerOutputPort | None = None
    minus_port: InterferometerOutputPort | None = None
    visibility: float = 1.0
    transmission: float | SpectralCurve[Float] = 1.0
    modulated: ClassVar[bool] = True

    def _optics(self):
        return TwoBeamOptics(
            opd_m=self.sweep,
            plus_port=self.plus_port,
            minus_port=self.minus_port,
            visibility=self.visibility,
            transmission=self.transmission,
        )

    def _check_camera(self, camera):
        Instrument._check_camera(self, camera)
        if not isinstance(camera.instrument.opd_m, SteppedOPD):
            raise ValueError("Fourier reconstruction requires a stepped OPD sweep")

    def _channel(self, camera, timing, i, rc, field):
        return fringe_channel(
            camera.instrument,
            timing.pixels.at(i).detector,
            timing,
            i,
            rc,
            field,
            camera.entrance.focal_length_m,
        )

    def _cycle(self, start, pixel, channel):
        return None, channel.field or (pixel.row, pixel.col)

    def _rows(self, l1a, indices, scale, optics, basis, area):
        return reconstruct(self.reconstruction, l1a, indices, scale, basis)
