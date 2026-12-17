"""Internal SatKit adapter for orbit propagation; not a public API."""

from math import degrees, isfinite, tau
from typing import TYPE_CHECKING, cast

import numpy as np

from orsia_foundations.time import TimeInterval, validate_times
from orsia_geometry.frames import CartesianStates
from orsia_geometry.orbital_data import eop_coverage

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from orsia_geometry.orbit.elements import SGP4MeanElements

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

    available = eop_coverage(validity.epoch, allow_predictions=True)
    if not available.contains(required):
        raise RuntimeError(
            f"EOP coverage {available} does not contain required interval {required}"
        )

    import satkit

    origin = satkit.time.from_datetime(validity.epoch)
    # Convert both endpoints from the same origin. Adding a separately rounded
    # duration to begin can move end by a native tick and break interpolation.
    begin = origin + satkit.duration(seconds=float(validity.start_s))
    end = origin + satkit.duration(seconds=float(validity.stop_s))
    if end <= begin:
        raise ValueError("integration arc must span distinct instants at microsecond resolution")
    grid_start = begin - satkit.duration(seconds=PRECOMPUTE_PADDING_S)
    if (grid_start - origin).seconds < available.start_s:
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
        raise RuntimeError("numerical orbit integration failed") from exc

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
            raise RuntimeError("numerical orbit interpolation failed") from exc

    return evaluate


def prepare_sgp4(
    elements: SGP4MeanElements, validity: TimeInterval
) -> Callable[[NDArray[np.float64]], CartesianStates]:
    """Keep the native element set and time origin inside the evaluator.

    Returns:
        A TEME evaluator for times in the requested interval.
    Raises:
        ValueError: The mean elements cannot initialise SGP4.
    """
    import satkit

    try:
        origin = satkit.time.from_datetime(validity.epoch)
        native = satkit.TLE.from_omm(
            {
                "NORAD_CAT_ID": elements.norad_id,
                "EPOCH": elements.epoch.isoformat(),
                "ECCENTRICITY": elements.eccentricity,
                "INCLINATION": degrees(elements.inclination_rad),
                "RA_OF_ASC_NODE": degrees(elements.raan_rad),
                "ARG_OF_PERICENTER": degrees(elements.argument_of_perigee_rad),
                "MEAN_ANOMALY": degrees(elements.mean_anomaly_rad),
                "MEAN_MOTION": elements.mean_motion_rad_s / (tau / 86400),
                "BSTAR": elements.bstar_per_earth_radius,
                "MEAN_MOTION_DOT": elements.mean_motion_dot_rad_s2 / (2 * tau / 86400**2),
                "MEAN_MOTION_DDOT": elements.mean_motion_ddot_rad_s3 / (6 * tau / 86400**3),
            }
        )
    except Exception as exc:
        raise ValueError("cannot initialise SGP4 with the supplied elements and epoch") from exc

    def evaluate(times_s: NDArray[np.float64]) -> CartesianStates:
        validate_times(times_s, validity)
        if not times_s.size:
            empty = np.empty((0, 3), dtype=np.float64)
            return CartesianStates(validity.epoch, "TEME", times_s, empty, empty)
        try:
            instants = [origin + satkit.duration(seconds=float(t)) for t in times_s]
            positions, velocities, errors = satkit.sgp4(
                native,
                instants,
                gravconst=satkit.sgp4_gravconst.wgs72,
                # SatKit 0.24.1 misannotates the enum member as int.
                opsmode=cast(satkit.sgp4_opsmode, satkit.sgp4_opsmode.afspc),
                errflag=True,
            )
        except Exception as exc:
            raise ValueError("SGP4 propagation failed at requested times") from exc
        if (
            np.any(errors != 0)
            or not np.isfinite(positions).all()
            or not np.isfinite(velocities).all()
        ):
            raise ValueError("SGP4 cannot propagate the supplied mean elements at requested times")
        return CartesianStates(validity.epoch, "TEME", times_s, positions, velocities)

    return evaluate
