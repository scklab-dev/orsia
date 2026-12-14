"""Represent horizontal geographic positions in degrees."""

from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True, slots=True)
class GeographicPoint:
    """A horizontal position with the supplied longitude convention.

    Attributes:
        latitude_deg: Latitude in degrees north in [-90, 90].
        longitude_deg: Longitude in degrees east in [-180, 360].

    Equality compares the stored coordinates exactly. Use ``is_collocated_with``
    to compare positions across longitude conventions.
    """

    latitude_deg: float
    longitude_deg: float

    def __post_init__(self) -> None:
        """Check both coordinates before sharing the point.

        Raises:
            ValueError: Either coordinate is nonfinite or outside its allowed range.
        """
        if not -90 <= self.latitude_deg <= 90:
            raise ValueError("latitude_deg must be in [-90, 90]")
        if not -180 <= self.longitude_deg <= 360:
            raise ValueError("longitude_deg must be in [-180, 360]")

    def is_collocated_with(self, other: GeographicPoint) -> bool:
        """Compare horizontal positions across longitude conventions.

        Args:
            other: Position to compare with this point.

        Returns:
            True for equal latitudes and longitudes within 1e-10 degrees modulo 360.
        """
        delta = (self.longitude_deg - other.longitude_deg + 180) % 360 - 180
        return self.latitude_deg == other.latitude_deg and isclose(delta, 0, abs_tol=1e-10)
