"""Resolve two-beam optical states on the scheduled read axis."""

import numpy as np

from ..level1.channels import focal_center
from ..optics.two_beam import LinearOPD, SteppedOPD, StripOPD
from ..products import Channel


def selected_paths(law, paths_m):
    """Return the requested signed `paths_m` or the distinct states of a discrete `law`.

    Returns:
        Distinct target paths in metres, in product order.
    Raises:
        ValueError: A ramp has no targets or the requested paths are not distinct and finite.
    """
    if paths_m is None:
        if isinstance(law, LinearOPD):
            raise ValueError("a continuous ramp requires target paths_m")
        if isinstance(law, SteppedOPD):
            return tuple(dict.fromkeys(law.paths_m))
        if isinstance(law, StripOPD):
            return tuple(dict.fromkeys(strip.opd_m for strip in law.strips))
        return (law,)
    if not paths_m or len(set(paths_m)) != len(paths_m) or not np.isfinite(paths_m).all():
        raise ValueError("require distinct finite OPDs")
    return tuple(paths_m)


def fringe_channel(model, band, timing, i, rc, field, focal):
    """Return `band` port and path for `model` at native `rc` and increment `i`.

    Use the open windows in `timing`, `field` slopes and `focal` length in metres.

    Returns:
        Channel with unknown path if the open windows span multiple OPDs.
    """
    _, y = focal_center(field, focal)
    return Channel(band, field, model.port_at(rc), _path(model.opd_m, timing, i, field, focal, y))


def _path(law, timing, i, field, focal, y):
    if isinstance(law, LinearOPD):
        return law.origin_m + y * law.gradient
    if isinstance(law, StripOPD):
        return next(
            (
                s.opd_m
                for s in law.strips
                if s.x_bounds_m[0] <= field[0] * focal and field[1] * focal <= s.x_bounds_m[1]
            ),
            None,
        )
    if not isinstance(law, SteppedOPD):
        return law
    paths = set()
    previous = timing._previous_read[i]
    for j, (start, stop) in enumerate(timing.windows.bounds_s[i]):
        if previous >= 0:
            start = max(start, timing.accumulation_bounds_s[previous, 1])
        transmissions = timing.windows.transmittance
        if start < stop and (transmissions is None or transmissions[i, j] > 0):
            paths.add(law.at(timing.epoch, start))
            paths.update(law.at(timing.epoch, t) for t in law.switch_times_s if start < t < stop)
    return paths.pop() if len(paths) == 1 else None
