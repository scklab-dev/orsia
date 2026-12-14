"""Represent osculating and SGP4 mean orbital elements."""

import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.time import validate_utc_epoch

if TYPE_CHECKING:
    from orsia_geometry.frames import CartesianStates


@dataclass(frozen=True, slots=True)
class OsculatingElements:
    """GCRS elliptic osculating elements: semimajor axis in metres, all angles in radians."""

    semimajor_axis_m: float
    eccentricity: float
    inclination_rad: float
    raan_rad: float
    argument_of_periapsis_rad: float
    true_anomaly_rad: float

    def to_state(self, epoch: datetime, time_s: float = 0.0) -> CartesianStates:
        """Convert elliptic osculating elements without auxiliary data.

        Returns:
            One dated GCRS Cartesian state.
        Raises:
            ValueError: An element or the state date is invalid.
        """
        from satkit import kepler

        from orsia_geometry.frames import CartesianStates

        validate_utc_epoch(epoch)
        values = (
            self.semimajor_axis_m,
            self.eccentricity,
            self.inclination_rad,
            self.raan_rad,
            self.argument_of_periapsis_rad,
            self.true_anomaly_rad,
        )
        if (
            not all(math.isfinite(v) for v in values)
            or self.semimajor_axis_m <= 0
            or not 0 <= self.eccentricity < 1
            or not 0 <= self.inclination_rad <= math.pi
        ):
            raise ValueError("invalid elliptic osculating elements")
        p, v = kepler(*values).to_pv()
        return CartesianStates(
            epoch, "GCRS", np.array([time_s], dtype=np.float64), p[None, :], v[None, :]
        )


@dataclass(frozen=True, slots=True)
class SGP4MeanElements:
    """Retain one immutable scalar Earth-centred TEME/UTC SGP4 mean-element set.

    These are model-specific mean elements for classic SGP4, with WGS72/AFSPC
    propagation conventions. They are unsuitable as osculating Kepler elements.
    All numeric values must be finite. Epoch precision is one microsecond.

    Attributes:
        norad_id: Positive numeric NORAD catalogue identifier, at most 2147483647.
        epoch: Timezone-aware UTC element epoch.
        eccentricity: Dimensionless eccentricity in [0, 1).
        inclination_rad: Inclination in [0, pi] radians.
        raan_rad: Right ascension of the ascending node in [0, 2*pi) radians.
        argument_of_perigee_rad: Argument of perigee in [0, 2*pi) radians.
        mean_anomaly_rad: Mean anomaly in [0, 2*pi) radians.
        mean_motion_rad_s: Positive mean motion in radians per SI second.
        bstar_per_earth_radius: Signed B* drag parameter in inverse Earth radii.
        mean_motion_dot_rad_s2: Full first derivative of mean motion in rad/s².
            GP OMM/TLE stores half this derivative in rev/day²: multiply the
            source value by 2 * 2*pi / 86400².
        mean_motion_ddot_rad_s3: Full second derivative of mean motion in rad/s³.
            GP OMM/TLE stores one sixth in rev/day³: multiply the source value
            by 6 * 2*pi / 86400³. Classic SGP4 retains but does not use these
            two derivatives in its state calculation.
        object_name: Optional descriptive name; acquisition provenance is separate.

    Raises:
        ValueError: Identity, epoch or numerical values violate the supported domain.
    """

    norad_id: int
    epoch: datetime
    eccentricity: float
    inclination_rad: float
    raan_rad: float
    argument_of_perigee_rad: float
    mean_anomaly_rad: float
    mean_motion_rad_s: float
    bstar_per_earth_radius: float
    mean_motion_dot_rad_s2: float = 0.0
    mean_motion_ddot_rad_s3: float = 0.0
    object_name: str | None = None

    def __post_init__(self) -> None:
        """Check the supported physical domain of the SGP4 mean elements.

        Raises:
            ValueError: Identity, epoch or numerical support is invalid.
        """
        if not 0 < self.norad_id <= 2147483647:
            raise ValueError("NORAD identity must be positive and fit a signed 32-bit integer")
        validate_utc_epoch(self.epoch)
        values = (
            self.eccentricity,
            self.inclination_rad,
            self.raan_rad,
            self.argument_of_perigee_rad,
            self.mean_anomaly_rad,
            self.mean_motion_rad_s,
            self.bstar_per_earth_radius,
            self.mean_motion_dot_rad_s2,
            self.mean_motion_ddot_rad_s3,
        )
        if (
            not all(math.isfinite(v) for v in values)
            or not 0 <= self.eccentricity < 1
            or not 0 <= self.inclination_rad <= math.pi
            or not all(
                0 <= v < math.tau
                for v in (self.raan_rad, self.argument_of_perigee_rad, self.mean_anomaly_rad)
            )
            or self.mean_motion_rad_s <= 0
        ):
            raise ValueError("SGP4 mean elements outside supported finite domains")
