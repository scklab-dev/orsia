"""Select point elevations with their native grid and vertical reference."""

from dataclasses import dataclass
from typing import Protocol

from orsia_data.errors import MissingCapability
from orsia_geometry.terrain import TerrainTile


@dataclass(frozen=True, eq=False)
class ElevationWindow:
    """Native WGS84 point heights.

    Attributes:
        tile: Owned float32 heights in metres, cropped grid and validity mask.
        bbox: Requested closed bounds in degrees (west, south, east, north).
            The tile grid describes the available points within these bounds.
    """

    tile: TerrainTile
    bbox: tuple[float, float, float, float]

    def elevations(self, bbox: tuple[float, float, float, float]) -> ElevationWindow:
        """Reuse this window for its original closed WGS84 bounds in degrees.

        Returns:
            This window with its original mask and support. Keep the arrays unchanged.

        Raises:
            MissingCapability: The requested bbox differs from the original selection.
        """
        if bbox != self.bbox:
            raise MissingCapability("cached elevations require the same requested area")
        return self


class ElevationSource(Protocol):
    """Provide digital surface heights on a requested WGS84 rectangle."""

    def elevations(self, bbox: tuple[float, float, float, float]) -> ElevationWindow:
        """Select heights within the closed west, south, east, north bbox in degrees."""
        ...
