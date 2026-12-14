"""Represent projected footprint polygons and their common planar frame."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray
from shapely import MultiPolygon, Polygon, STRtree

from orsia_geometry.earth.projection import _require_origin


@dataclass(frozen=True, eq=False, init=False)
class FootprintSupport:
    """Locate detector reads or image pixels by footprint in a local east/north frame.

    Attributes:
        origin_rad: WGS84 (latitude, longitude) origin in radians.
        footprints: Read-only object array indexed by `(read,)` or `(row, column)`.
            Each slot contains a valid 2D polygon or multipolygon in (east, north)
            metres, or `None` if the footprint is missing. This is independent of
            measured value validity.
    """

    origin_rad: tuple[float, float]
    footprints: NDArray[np.object_]

    def __init__(
        self,
        origin_rad: tuple[float, float],
        footprints: NDArray[np.object_]
        | tuple[Polygon | MultiPolygon | None, ...]
        | tuple[tuple[Polygon | MultiPolygon | None, ...], ...],
    ) -> None:
        """Snapshot one-dimensional slots or a rectangular image of slots.

        `origin_rad` specifies the local east/north frame. `footprints` supplies
        an object array, a tuple of read slots or a tuple of image rows.

        Raises:
            ValueError: Invalid origin, footprint geometry or array shape.
        """
        _require_origin(origin_rad)
        slots = np.array(footprints, dtype=np.object_, order="C")
        if slots.ndim not in (1, 2):
            raise ValueError("footprints must be one- or two-dimensional")
        for polygon in slots.flat:
            if polygon is not None:
                require_footprint(polygon)
        slots.setflags(write=False)
        object.__setattr__(self, "origin_rad", origin_rad)
        object.__setattr__(self, "footprints", slots)

    @cached_property
    def spatial_index(self) -> STRtree:
        """Return a cached bounding-box index over the footprints in C order.

        The geometry array is read-only. Missing slots do not match queries;
        the returned indices still address the original flat slots.
        """
        # STRtree excludes None from queries while preserving original indices.
        return _spatial_index(self.footprints.ravel(order="C"))


@dataclass(frozen=True, eq=False)
class ProjectedFootprints:
    """Associate ground footprints with the plane in which their coordinates are defined.

    Attributes:
        frame: A WGS84 (latitude, longitude) origin in radians for the local east/north
            frame of `project_orthographic`, or an explicit identifier for another projected
            coordinate system. String identifiers must match exactly; the identifier
            is not resolved and the caller must supply coordinates in that system.
        polygons: Valid 2D polygons or multipolygons by source ID, in (x, y) metres.
            The constructor snapshots the mapping and retains the immutable geometries.
    """

    frame: tuple[float, float] | str
    polygons: Mapping[int, Polygon | MultiPolygon]

    def __post_init__(self) -> None:
        _require_planar_frame(self.frame)
        polygons = dict(self.polygons)
        for polygon in polygons.values():
            require_footprint(polygon)
        object.__setattr__(self, "polygons", MappingProxyType(polygons))

    @cached_property
    def _index(self) -> tuple[tuple[int, ...], STRtree]:
        return tuple(self.polygons), _spatial_index(list(self.polygons.values()))

    def polygons_in(self, frame: tuple[float, float] | str) -> Mapping[int, Polygon | MultiPolygon]:
        """Check that `frame` matches the coordinate system of the footprints.

        Returns:
            Read-only mapping of geometries by source ID in the requested frame.
        Raises:
            ValueError: The requested frame differs; no reprojection is performed.
        """
        if self.frame != frame:
            raise ValueError("footprints and target must use the same coordinate system")
        return self.polygons

    def indexed_polygons_in(
        self, frame: tuple[float, float] | str
    ) -> tuple[tuple[int, ...], STRtree]:
        """Return source IDs and a cached bounding-box index in the requested frame.

        Index positions address the returned IDs in `polygons` order. The
        geometry array is read-only.

        Returns:
            The ordered IDs and their corresponding spatial index.
        Raises:
            ValueError: The requested frame differs; no reprojection is performed.
        """
        self.polygons_in(frame)
        return self._index


def require_footprint(polygon: Polygon | MultiPolygon) -> None:
    """Validate a polygon or multipolygon as a planar footprint.

    Raises:
        ValueError: `polygon` is invalid, is not 2D, or lacks finite positive area.
    """
    if (
        not isinstance(polygon, (Polygon, MultiPolygon))
        or polygon.has_z
        or polygon.has_m
        or not polygon.is_valid
        or not isfinite(polygon.area)
        or polygon.area <= 0
    ):
        raise ValueError("footprint must be a valid 2D polygon with finite positive area")


def _require_planar_frame(frame: tuple[float, float] | str) -> None:
    if isinstance(frame, str):
        if not frame.strip():
            raise ValueError("a projected coordinate system identifier must be nonblank")
    else:
        _require_origin(frame)


def _spatial_index(geometries: NDArray[np.object_] | list[Polygon | MultiPolygon]) -> STRtree:
    tree = STRtree(geometries)
    tree.geometries.setflags(write=False)
    return tree
