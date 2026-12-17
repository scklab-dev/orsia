"""Locate a geodetic target on the reference ellipsoid or a supplied terrain."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from orsia_geometry.earth.geodetic import to_geocentric
from orsia_geometry.earth.terrain import surface_heights

if TYPE_CHECKING:
    from orsia_foundations.pose import Vector3
    from orsia_geometry.earth.terrain import TerrainSurface


@dataclass(frozen=True, slots=True)
class GroundPoint:
    """WGS84 site.

    Attributes:
        lat_deg: Geodetic latitude in degrees, from -90 to 90.
        lon_deg: Finite longitude in degrees, positive east.
    """

    lat_deg: float
    lon_deg: float

    def __post_init__(self):
        if not -90 <= self.lat_deg <= 90 or not isfinite(self.lon_deg):
            raise ValueError("invalid WGS84 site")

    def itrf_m(self, dem: TerrainSurface | None = None) -> Vector3:
        """Locate the site at `dem` height or zero without terrain.

        Returns:
            Owned float64 ITRF XYZ metres.

        Raises:
            ValueError: The supplied terrain does not cover this point.
        """
        lat, lon = np.radians(np.array([self.lat_deg, self.lon_deg], dtype=np.float64))
        height = (
            np.float64(0)
            if dem is None
            else surface_heights(
                dem, np.array([lat], dtype=np.float64), np.array([lon], dtype=np.float64)
            )[0]
        )
        if not isfinite(height):
            raise ValueError("unknown site height")
        return to_geocentric(lat, lon, height)
