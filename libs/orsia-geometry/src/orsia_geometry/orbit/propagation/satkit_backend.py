"""Internal SatKit adapter for numerical propagation; not a public API."""

from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.time import TimeInterval
from orsia_geometry.frames import CartesianStates

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

PRECOMPUTE_PADDING_S = 240.0
# SatKit 0.24.1's two precompute grids can each sample past their requested end.
PRECOMPUTE_TAIL_S = 2 * (60.0 + 3600.0)


def required_eop_interval(validity: TimeInterval) -> TimeInterval:
    """Bound the EOP dates sampled by RKV98 with automatic precomputation.

    Returns:
        A closed interval in the same epoch with both engine margins included.
    Raises:
        ValueError: The integration duration is not finite and positive.
    """
    duration_s = float(validity.stop_s) - float(validity.start_s)
    if not isfinite(duration_s) or duration_s <= 0:
        raise ValueError("integration duration must be finite and strictly positive")
    return TimeInterval(
        validity.epoch,
        validity.start_s - PRECOMPUTE_PADDING_S,
        validity.stop_s + (PRECOMPUTE_PADDING_S + PRECOMPUTE_TAIL_S),
    )


def integrate_arc(
    initial_state: CartesianStates,
    validity: TimeInterval,
    *,
    gravity_degree: int,
    gravity_order: int,
    use_sun_gravity: bool,
    use_moon_gravity: bool,
    abs_error: float,
    rel_error: float,
) -> Callable[[NDArray[np.float64]], CartesianStates]:
    """Check availability and integrate once.

    Returns:
        A GCRS evaluator for validated times in the original arc.
    Raises:
        ValueError: The integration duration is invalid.
        RuntimeError: Coverage is insufficient or the integration failed.
    """
    required = required_eop_interval(validity)

    # Computing the required interval must not load the native backend.
    try:
        import satkit

        origin = satkit.time.from_datetime(validity.epoch)
        coverage = satkit.frametransform.eop_coverage()
    except Exception as exc:
        raise RuntimeError(f"cannot read Earth orientation (EOP) coverage: {exc}") from exc
    if coverage is None:
        raise RuntimeError("no Earth orientation (EOP) table is available for integration")
    first, _, last = coverage
    available = TimeInterval(validity.epoch, (first - origin).seconds, (last - origin).seconds)
    if not available.contains(required):
        raise RuntimeError(
            f"EOP coverage {available} does not contain required interval {required}"
        )

    # Convert both endpoints from the same origin. Adding a separately rounded
    # duration to begin can move end by a native tick and break interpolation.
    begin = origin + satkit.duration(seconds=float(validity.start_s))
    end = origin + satkit.duration(seconds=float(validity.stop_s))
    if end <= begin:
        raise ValueError("integration arc must span distinct instants at microsecond resolution")
    if begin - satkit.duration(seconds=PRECOMPUTE_PADDING_S) < first:
        raise RuntimeError("EOP coverage does not contain the rounded start of the precompute grid")

    try:
        arc = satkit.propagate(
            begin=begin,
            end=end,
            pos=initial_state.positions_m[0],
            vel=initial_state.velocities_m_s[0],
            propsettings=satkit.propsettings(
                gravity_model=satkit.gravmodel.egm96,
                gravity_degree=gravity_degree,
                gravity_order=gravity_order,
                use_sun_gravity=use_sun_gravity,
                use_moon_gravity=use_moon_gravity,
                abs_error=abs_error,
                rel_error=rel_error,
                use_spaceweather=False,
                tide_model=satkit.tidemodel.none,
                use_relativistic_correction=False,
                integrator=satkit.integrator.rkv98,
                enable_interp=True,
                require_eop_coverage=True,
            ),
        )
    except Exception as exc:
        raise RuntimeError(f"numerical orbit integration failed: {exc}") from exc

    def evaluate(times_s: NDArray[np.float64]) -> CartesianStates:
        if not times_s.size:
            empty = np.empty((0, 3), dtype=np.float64)
            return CartesianStates(validity.epoch, "GCRS", times_s, empty, empty)

        dates, inverse = np.unique(times_s, return_inverse=True)
        try:
            instants = [origin + satkit.duration(seconds=float(t)) for t in dates]
            samples = arc.interp(instants)[inverse]
            return CartesianStates(validity.epoch, "GCRS", times_s, samples[:, :3], samples[:, 3:])
        except Exception as exc:
            raise RuntimeError(f"numerical orbit interpolation failed: {exc}") from exc

    return evaluate
