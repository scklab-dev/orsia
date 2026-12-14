"""Describe first ground contacts independently of viewing geometry and optics."""

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from .geolocation.rays import _ground_intercepts, _require_surface
from .geolocation.status import GeolocationStatus

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, MaskRC
    from orsia_foundations.pose import Vector3
    from orsia_foundations.radiometry import PupilRay
    from orsia_geometry.remap.grids.affine import RasterGrid

    from .earth.terrain import TerrainSurface


@dataclass(frozen=True, eq=False)
class TerrainTile:
    """One digital surface model tile with independent writable row/column arrays.

    Attributes:
        height_m: Float32 orthometric heights in metres, NaN where invalid.
        vertical_reference: Geoid to which the heights refer.
        grid: WGS84 grid in degrees. Pixel centres locate the point samples.
        valid: Boolean mask excluding nonfinite and tagged no-data samples.
    """

    height_m: FloatDenseMatrix[np.float32]
    vertical_reference: Literal["EGM2008"]
    grid: RasterGrid
    valid: MaskRC


class GroundHitStatus(IntEnum):
    """Interpret ground locations in native read order."""

    HIT = 0
    OFF_EARTH = 1
    UNKNOWN = 2
    MISSING_POSE = 3
    MISSING_OPTICS = 4
    NO_OPENING = 5
    NO_READ = 6


class Terrain(Protocol):
    """Return the first terrain intercept of an Earth-frame ray, never a fallback."""

    @property
    def horizontal_crs(self) -> str:
        """Horizontal CRS using x/y order and the CRS's native units."""
        ...

    @property
    def vertical_datum(self) -> str:
        """Datum for the height in metres; a known horizontal hit may lack height."""
        ...

    def intersect(
        self, ray: PupilRay, /
    ) -> Vector3 | Literal[GroundHitStatus.OFF_EARTH, GroundHitStatus.UNKNOWN]:
        """Return a ground point in x/y/height order or a contact status."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Wgs84Terrain:
    """Adapt the existing ellipsoid or prepared ellipsoidal-height terrain solver."""

    surface: TerrainSurface | Literal["ellipsoid"]

    def __post_init__(self) -> None:
        _require_surface(self.surface)

    @property
    def horizontal_crs(self) -> str:
        """WGS84 longitude and latitude in degrees."""
        return "EPSG:4326"

    @property
    def vertical_datum(self) -> str:
        """WGS84 ellipsoidal height."""
        return "WGS84 ellipsoid"

    def intersect(
        self, ray: PupilRay, /
    ) -> Vector3 | Literal[GroundHitStatus.OFF_EARTH, GroundHitStatus.UNKNOWN]:
        """Trace the first contact in ITRF; missing relief does not imply a hit.

        Returns:
            Longitude, latitude, and ellipsoidal height in degrees, degrees, and metres,
            or the declared status for a miss or unresolved contact.
        """
        status, ground = _ground_intercepts(
            self.surface, ray.origin_m[None, :], ray.unit_direction[None, :]
        )
        if status[0] == GeolocationStatus.OK:
            lat, lon, height = ground[0]
            return np.array([np.rad2deg(lon), np.rad2deg(lat), height], dtype=np.float64)
        return (
            GroundHitStatus.OFF_EARTH
            if status[0] == GeolocationStatus.MISS
            else GroundHitStatus.UNKNOWN
        )
