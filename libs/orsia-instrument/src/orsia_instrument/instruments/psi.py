"""Collect successive interferometric measurements by band on a ground swath."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

from ..formation import coadd
from ..instrument import Instrument
from ..optics.multi_channel import InterferometerChannel, MultiChannelOptics
from ..optics.two_beam import (
    InterferometerOutputPort,
    LinearOPD,
    SteppedOPD,
    StripOPD,
    TwoBeamOptics,
)
from .opd_sampling import fringe_channel, selected_paths

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float

    from ..instrument import Swath


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class PSIBand:
    """Assign a spectral band and its path sampling to one detector region.

    Attributes:
        band_id: Unique identifier used for calibration and L1B labels.
        port: Detector region and projection for this band's image.
        pupil_fraction: Share of entrance flux in (0, 1].
        transmission: Absolute band filter transmission, constant or tabulated in nm.
        opd_m: Signed path in metres or temporal or spatial modulation law.
        paths_m: Ordered L1B targets in metres. Defaults to the distinct discrete
            paths. For a linear ramp, specify the target centre-ray paths.
        sign: Physical fringe sign of the installed port.
        visibility: Fringe visibility in [0, 1].
    """

    band_id: str
    port: InterferometerOutputPort
    pupil_fraction: float
    transmission: float | SpectralCurve[Float]
    opd_m: float | LinearOPD | SteppedOPD | StripOPD
    paths_m: tuple[float, ...] | None = None
    sign: Literal["+", "-"] = "+"
    visibility: float = 1.0

    _targets: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_targets", selected_paths(self.opd_m, self.paths_m))

    def _optical_channel(self):
        optics = TwoBeamOptics(
            opd_m=self.opd_m,
            plus_port=self.port if self.sign == "+" else None,
            minus_port=self.port if self.sign == "-" else None,
            transmission=self.transmission,
            visibility=self.visibility,
        )
        return InterferometerChannel(
            instrument=optics,
            row_bounds=self.port.row_bounds,
            column_bounds=self.port.column_bounds,
            pupil_fraction=self.pupil_fraction,
        )


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class PartiallySampledInterferometer[T = None](Instrument[T]):
    """Register successive views of each ground cell and coadd by band and OPD.

    Attributes:
        bands: Channels in L1B order. Each contributes one integrated radiance
            per requested signed OPD, including missing states as flagged components.
        swath: Ground cells and required coverage across all bands and paths.
    """

    bands: tuple[PSIBand, ...]
    swath: Swath = field()
    modulated: ClassVar[bool] = True

    def _optics(self):
        names = {band.band_id for band in self.bands}
        if not all(names) or len(names) != len(self.bands):
            raise ValueError("require unique nonempty PSI band identifiers")
        return MultiChannelOptics(channels=tuple(band._optical_channel() for band in self.bands))

    def _check_camera(self, camera):
        Instrument._check_camera(self, camera)
        channels = camera.instrument.channels
        if len(channels) != len(self.bands):
            raise ValueError("require one PSI channel per band")
        for channel in channels:
            model = channel.instrument
            if not isinstance(model, TwoBeamOptics) or (model.plus_port and model.minus_port):
                raise ValueError("successive PSI requires a single output per channel")

    def _channel(self, camera, timing, i, rc, field):
        for band, channel in zip(self.bands, camera.instrument.channels, strict=True):
            if channel._contains(rc):
                return fringe_channel(
                    channel.instrument,
                    band.band_id,
                    timing,
                    i,
                    rc,
                    field,
                    camera.entrance.focal_length_m,
                )
        raise ValueError("illuminated pixel outside PSI channels")

    def _rows(self, l1a, indices, scale, optics, basis, area):
        rows = []
        for band in self.bands:
            for path in band._targets:
                matched = [
                    i
                    for i in indices
                    if l1a.samples[i].channel.band == band.band_id
                    and l1a.samples[i].channel.opd_m == path
                ]
                rows.append(coadd(l1a, matched, scale, area, f"{band.band_id}:{path}"))
        return rows
