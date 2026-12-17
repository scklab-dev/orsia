"""Recover optical fields and modulation coordinates from placed detector pixels."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.time import TimeInterval

from ..acquisition.scheduling import _increment_starts
from ..products import Channel

if TYPE_CHECKING:
    from ..acquisition.scheduling import ReadSchedule
    from ..camera.model import GenericCamera
    from ..optics.model import OpticalInstrument


def resolve_channels(
    instrument, camera: GenericCamera[OpticalInstrument], timing: ReadSchedule
) -> tuple[Channel, ...]:
    """Identify scheduled optical states for `instrument` on `camera` and `timing`.

    Returns:
        One channel per scheduled increment, in read order.
    """
    return tuple(
        _channel(camera, timing, i, instrument, start)
        for i, start in enumerate(_increment_starts(timing))
    )


@dataclass(frozen=True, slots=True, eq=False)
class Viewing:
    """Index each native view by pixel and increment start time in seconds."""

    channels: dict[tuple[str, int, int], list[tuple[float, Channel]]]

    def _at(self, pixel, time):
        entries = self.channels[pixel.detector, pixel.row, pixel.col]
        i = bisect_right(entries, time, key=lambda item: item[0]) - 1
        return entries[max(i, 0)][1]

    def center_los(self, pixel, t_s):
        """Look up the `pixel` direction at `t_s`.

        Returns:
            Unit direction or None for unknown geometry.
        """
        direction = self._at(pixel, t_s).direction
        return None if direction is None else np.array(direction, dtype=np.float64)

    def field_boundary(self, pixel, t_s):
        """Trace the `pixel` geometric rectangle at `t_s`.

        Returns:
            One ordered ring of optical unit rays per window.
        """
        rings = []
        for a, b, c, d in self._at(pixel, t_s).fields:
            ring = np.array([[a, c, 1], [b, c, 1], [b, d, 1], [a, d, 1]], dtype=np.float64)
            rings.append(ring / np.linalg.norm(ring, axis=1, keepdims=True))
        return tuple(rings)


def _channel(camera, timing, i, instrument, start):
    pixel = timing.pixels.at(i)
    rc = pixel.row, pixel.col
    placement = camera.fpa.placement(pixel.detector)
    model = camera.instrument
    end = timing.accumulation_bounds_s[i, 1]
    support = model.optical_support(
        camera.entrance,
        placement,
        rc,
        exposure=TimeInterval(timing.epoch, start, end),
        working_dtype=np.float64,
    )
    field = _bounds(support.field_windows)
    if field is None:
        return Channel(pixel.detector, None)
    fields = tuple(_bounds((w,)) for w in support.field_windows)
    channel = instrument._channel(camera, timing, i, rc, field)
    return replace(channel, fields=fields, time_knots_s=support.time_knots_s)


def focal_center(field, focal):
    """Project the `field` centre with `focal` length in metres.

    Returns:
        Focal-plane x and y in metres.
    """
    a, b, c, d = field
    return (a + b) * focal / 2, (c + d) * focal / 2


def _bounds(windows):
    if not windows:
        return None
    u = [x / w.distance_m for w in windows for x in w.x_bounds_m]
    v = [y / w.distance_m for w in windows for y in w.y_bounds_m]
    return min(u), max(u), min(v), max(v)
