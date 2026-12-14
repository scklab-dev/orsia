"""Evaluate SGP4 in its native Earth-centred TEME frame."""

from dataclasses import dataclass, field
from math import degrees, tau
from typing import TYPE_CHECKING, cast

import numpy as np
import satkit

from orsia_foundations.time import validate_times
from orsia_geometry.frames import CartesianStates

if TYPE_CHECKING:
    from datetime import datetime

    from numpy.typing import NDArray

    from orsia_foundations.time import TimeInterval
    from orsia_geometry.orbit.elements import SGP4MeanElements


@dataclass(frozen=True, slots=True, init=False, eq=False)
class SGP4Propagator:
    """Propagate scalar GP mean elements with WGS72/AFSPC, without Earth orientation data.

    `validity` is selected by the caller and can have an epoch different from the
    element epoch. SatKit uses physical elapsed SI seconds across leap seconds.
    """

    elements: SGP4MeanElements
    validity: TimeInterval
    _native: satkit.TLE = field(repr=False)

    def __init__(self, elements: SGP4MeanElements, validity: TimeInterval) -> None:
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

        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "validity", validity)
        object.__setattr__(self, "_native", native)

    def __call__(self, times_s: NDArray[np.float64]) -> CartesianStates:
        """Propagate at elapsed times in the caller-selected interval.

        Returns:
            Native TEME states in request order, including repetitions.
        Raises:
            ValueError: Unsupported times or failed SGP4 propagation.
        """
        validate_times(times_s, self.validity)
        if not times_s.size:
            empty = np.empty((0, 3), dtype=np.float64)
            return CartesianStates(self.validity.epoch, "TEME", times_s, empty, empty)
        instants = _native_instants(times_s, epoch=self.validity.epoch)
        positions, velocities, errors = satkit.sgp4(
            self._native,
            instants,
            gravconst=satkit.sgp4_gravconst.wgs72,
            # SatKit 0.24.1 misannotates the enum member as int.
            opsmode=cast(satkit.sgp4_opsmode, satkit.sgp4_opsmode.afspc),
            errflag=True,
        )
        if (
            np.any(errors != 0)
            or not np.isfinite(positions).all()
            or not np.isfinite(velocities).all()
        ):
            raise ValueError("SGP4 cannot propagate the supplied mean elements at requested times")
        return CartesianStates(self.validity.epoch, "TEME", times_s, positions, velocities)


def _native_instants(times_s: NDArray[np.float64], *, epoch: datetime) -> list[satkit.time]:
    """Convert elapsed SI seconds to native instants, including across leap seconds.

    Returns:
        SatKit instants in query order.
    """
    origin = satkit.time.from_datetime(epoch)
    return [origin + satkit.duration(seconds=float(t)) for t in times_s]
