"""Measure one or more optical path differences without spectral reconstruction."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..acquisition.reads import MeasurementStatus as Status
from ..level1.formation import Row, reason_for, single
from ..optics.two_beam import (
    InterferometerOutputPort,
    LinearOPD,
    SteppedOPD,
    StripOPD,
    TwoBeamOptics,
)
from .base import Instrument
from .opd_sampling import fringe_channel, selected_paths

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float

    from .base import Swath


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class InterferometricImager[T = None](Instrument[T]):
    """Deliver one port or simultaneous sum and signed difference at each OPD.

    A constant path gives one image per exposure. A sequence groups the requested
    paths across exposures per field or on the specified ground grid.

    Attributes:
        opd_m: Signed path in metres or temporal or focal-plane modulation law.
        paths_m: Requested path order in metres. Defaults to the distinct discrete
            states in acquisition order. Supply explicit targets for a linear ramp.
        swath: Common ground support, required for strip modulation.
        plus_port: Positive fringe output, if present.
        minus_port: Negative fringe output, if present.
        visibility: Fringe visibility in [0, 1].
        transmission: Absolute filter throughput, constant or tabulated in nm.
    """

    opd_m: float | StripOPD | SteppedOPD | LinearOPD
    paths_m: tuple[float, ...] | None = None
    swath: Swath | None = None
    plus_port: InterferometerOutputPort | None = None
    minus_port: InterferometerOutputPort | None = None
    visibility: float = 1.0
    transmission: float | SpectralCurve[Float] = 1.0
    modulated: ClassVar[bool] = True

    _targets: tuple[float, ...] = field(init=False, repr=False)

    def _optics(self):
        object.__setattr__(self, "_targets", selected_paths(self.opd_m, self.paths_m))
        return TwoBeamOptics(
            opd_m=self.opd_m,
            plus_port=self.plus_port,
            minus_port=self.minus_port,
            visibility=self.visibility,
            transmission=self.transmission,
        )

    def _check_camera(self, camera):
        Instrument._check_camera(self, camera)
        law = camera.instrument.opd_m
        if isinstance(law, StripOPD) and self.swath is None:
            raise ValueError("strip OPDs require a swath")
        if self._fixed and not isinstance(law, (int, float)):
            raise ValueError("fixed OPD imaging requires a constant path")

    @property
    def _fixed(self):
        return isinstance(self.opd_m, (int, float)) and self.paths_m is None and self.swath is None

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
        return (start if self._fixed else None), channel.field or (pixel.row, pixel.col)

    def _rows(self, axis, indices, scale, optics, basis, area):
        if self._fixed:
            return _ports(axis, indices, scale, optics, "")
        return [
            row
            for path in self._targets
            for row in _ports(
                axis,
                [i for i in indices if axis.samples[i].channel.opd_m == path],
                scale,
                optics,
                str(path),
            )
        ]


def _ports(axis, indices, scale, optics, label):
    if optics.plus_port is None or optics.minus_port is None:
        if len(indices) != 1:
            return [
                Row(label or "port", {}, Status.AMBIGUOUS if indices else Status.NO_CONTRIBUTION)
            ]
        return [single(axis, indices[0], scale, label or "port")]
    by_port = {axis.samples[i].channel.port: i for i in indices}
    status = Status.NO_CONTRIBUTION
    plus = minus = {}
    if len(indices) == 2 and set(by_port) == {"+", "-"}:
        i, j = by_port["+"], by_port["-"]
        a, b = axis.samples[i], axis.samples[j]
        status = reason_for(a, scale[i]) or reason_for(b, scale[j])
        if not status and not _simultaneous(axis, a, b):
            status = Status.REGISTRATION_FAILED
        if not status:
            plus = {i: 1 / scale[i], j: 1 / scale[j]}
            minus = {i: 1 / scale[i], j: -1 / scale[j]}
    return [Row(label + "sum", plus, status), Row(label + "difference", minus, status)]


def _simultaneous(axis, a, b):
    t = axis.timing
    i, j = list(a.indices), list(b.indices)
    windows = t.windows
    tr = windows.transmittance
    return (
        a.channel.opd_m == b.channel.opd_m
        and a.channel.fields == b.channel.fields
        and np.array_equal(t.accumulation_bounds_s[i], t.accumulation_bounds_s[j])
        and np.array_equal(windows.bounds_s[i], windows.bounds_s[j])
        and (tr is None or np.array_equal(tr[i], tr[j]))
    )
