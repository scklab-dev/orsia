"""Represent ordered pixel contours and compare their unions in a metric plane."""

from dataclasses import dataclass
from enum import IntEnum
from math import prod
from typing import TYPE_CHECKING

import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
from shapely import MultiPolygon, Polygon, STRtree, area, intersection, union_all

from .remap.grids.affine import RasterGrid, _prepare_transform, _transform_xy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from orsia_foundations.arrays import (
        FloatDenseMatrix,
        IndexVector,
        MaskVector,
        UInt8RC,
        UInt8Vector,
    )

__all__ = [
    "AreaCoverage",
    "CellIntersections",
    "CoverageStatus",
    "FootprintOverlap",
    "PixelFootprintStatus",
    "PixelFootprints",
    "compare_footprints",
]


class PixelFootprintStatus(IntEnum):
    """Whether the supplied contours establish the measurement footprint."""

    COMPLETE = 0
    EMPTY = 1
    INCOMPLETE = 2
    INVALID = 3


@dataclass(frozen=True, slots=True, eq=False)
class PixelFootprints:
    """Exterior rings in horizontal CRS x/y units, grouped first by ring then pixel.

    Float64 vertices and intp offsets are copied in C order and made read-only,
    as are the uint8 per-pixel statuses. An image shape, if provided, uses C order.
    Rings need not repeat their first vertex. Components of one footprint are
    disjoint; their rings are simple exterior contours, without holes.
    """

    vertices_xy: FloatDenseMatrix[np.float64]
    polygon_offsets: IndexVector
    pixel_offsets: IndexVector
    status: UInt8Vector
    crs: str
    shape_rc: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        vertices, rings, pixels, status = (
            self.vertices_xy,
            self.polygon_offsets,
            self.pixel_offsets,
            self.status,
        )
        if (
            vertices.dtype != np.float64
            or vertices.ndim != 2
            or vertices.shape[1] != 2
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("vertices must be finite float64 x/y pairs")
        _check_offsets(rings, len(vertices))
        _check_offsets(pixels, len(rings) - 1)
        n = len(pixels) - 1
        if (
            status.dtype != np.uint8
            or status.shape != (n,)
            or np.any(status > PixelFootprintStatus.INVALID)
        ):
            raise ValueError("pixel footprints require one valid uint8 code per pixel")
        _check_shape(self.shape_rc, n)
        _horizontal_crs(self.crs)
        nonempty = pixels[1:] > pixels[:-1]
        if np.any((status == PixelFootprintStatus.COMPLETE) & ~nonempty) or np.any(
            (status == PixelFootprintStatus.EMPTY) & nonempty
        ):
            raise ValueError(
                "complete footprints require contours; known empty footprints have none"
            )
        if np.any(np.diff(rings) < 3):
            raise ValueError("each contour requires at least three vertices")
        for i in np.flatnonzero(nonempty & (status != PixelFootprintStatus.INVALID)):
            contours, _ = _rings_at(self, int(i))
            geom = _polygon(contours)
            if not geom.is_valid or not 0 < geom.area < np.inf:
                raise ValueError(
                    "each footprint requires simple positive-area disjoint exterior rings"
                )
        for name in ("vertices_xy", "polygon_offsets", "pixel_offsets", "status"):
            object.__setattr__(self, name, _snapshot(getattr(self, name)))

    def contours_at(self, position: int) -> tuple[FloatDenseMatrix[np.float64], ...]:
        """Obtain the retained exterior rings of one pixel in their stored order.

        Returns:
            Read-only views of the rings, in source CRS x/y units.
        Raises:
            IndexError: The position is not on the footprint axis.
        """
        if not 0 <= position < self.status.size:
            raise IndexError("position is outside the footprint axis")
        return _rings_at(self, position)[0]

    @classmethod
    def from_contours(
        cls,
        contours: Sequence[tuple[FloatDenseMatrix[np.float64], ...]],
        status: UInt8Vector,
        crs: str,
        *,
        shape_rc: tuple[int, int] | None = None,
    ) -> PixelFootprints:
        """Pack per-pixel rings without changing their order or precision.

        Returns:
            Footprints with flat vertex and offset arrays.
        Raises:
            ValueError: A contour or the flattened footprint contract is invalid.
        """
        vertices = []
        polygon_offsets, pixel_offsets = [0], [0]
        for pixel in contours:
            for ring in pixel:
                if ring.dtype != np.float64 or ring.ndim != 2 or ring.shape[1] != 2:
                    raise ValueError("contour must be a float64 x/y matrix")
                vertices.append(ring)
                polygon_offsets.append(polygon_offsets[-1] + len(ring))
            pixel_offsets.append(len(vertices))
        return cls(
            np.concatenate(vertices) if vertices else np.empty((0, 2), dtype=np.float64),
            np.array(polygon_offsets, dtype=np.intp),
            np.array(pixel_offsets, dtype=np.intp),
            status,
            crs,
            shape_rc,
        )


class CoverageStatus(IntEnum):
    """Distinguish unknown coverage from known zero and unusable target area."""

    COMPLETE = 0
    INCOMPLETE = 1
    INVALID_TARGET = 2
    NONPOSITIVE_AREA = 3
    UNRESOLVED_PROJECTION = 4


@dataclass(frozen=True, slots=True, eq=False)
class AreaCoverage:
    """Aligned C-order target cell and known union areas in square metres."""

    known_union_m2: FloatDenseMatrix[np.float64]
    cell_m2: FloatDenseMatrix[np.float64]
    status_rc: UInt8RC

    def __post_init__(self) -> None:
        union, cell, status = self.known_union_m2, self.cell_m2, self.status_rc
        if (
            status.dtype != np.uint8
            or status.ndim != 2
            or np.any(status > CoverageStatus.UNRESOLVED_PROJECTION)
        ):
            raise ValueError("coverage requires a matrix of uint8 coverage codes")
        for matrix in (union, cell):
            if (
                matrix.dtype != np.float64
                or matrix.shape != status.shape
                or np.isinf(matrix).any()
                or np.any(matrix < 0)
            ):
                raise ValueError(
                    "coverage areas must be nonnegative float64 or NaN on the target shape"
                )
        known = status == CoverageStatus.COMPLETE
        if not (np.isfinite(union[known]).all() and (cell[known] > 0).all()):
            raise ValueError("complete coverage requires known areas and a positive cell area")
        area_known = np.isfinite(union) & np.isfinite(cell)
        if np.any(union[area_known] - cell[area_known] > 1e-12 * cell[area_known]):
            raise ValueError("covered area cannot exceed target cell area")
        for name in ("known_union_m2", "cell_m2", "status_rc"):
            object.__setattr__(self, name, _snapshot(getattr(self, name)))

    @property
    def fraction_rc(self) -> FloatDenseMatrix[np.float64]:
        """Known union divided by cell area on complete rows, NaN otherwise."""
        result = np.full(self.cell_m2.shape, np.nan, dtype=np.float64)
        np.divide(
            self.known_union_m2,
            self.cell_m2,
            out=result,
            where=self.status_rc == CoverageStatus.COMPLETE,
        )
        return np.minimum(result, 1)


@dataclass(frozen=True, slots=True)
class FootprintOverlap:
    """Planar areas in m²; `None` denotes an unknown area, not zero."""

    area_a_m2: float | None
    area_b_m2: float | None
    common_m2: float | None

    @property
    def fractions_a_b(self) -> tuple[float | None, float | None]:
        """Common area as a fraction of each positive known union, in input order."""
        a, b, common = self.area_a_m2, self.area_b_m2, self.common_m2
        return (
            None if common is None or not a else common / a,
            None if common is None or not b else common / b,
        )


def compare_footprints(
    a: PixelFootprints,
    b: PixelFootprints,
    *,
    area_crs: str,
    use_a: MaskVector | None = None,
    use_b: MaskVector | None = None,
) -> FootprintOverlap:
    """Compare unions without a raster, using only the selected measurement footprints.

    Returns:
        Individual union areas and their common area. A known empty union
        establishes zero common area even when the other union is unknown.
    Raises:
        ValueError: A CRS or mask is invalid or the planar areas are not finite.
    """
    crs = metric_area_crs(area_crs)
    polys_a, polys_b = _selected_union(a, crs, use_a), _selected_union(b, crs, use_b)
    area_a = None if polys_a is None else float(polys_a.area)
    area_b = None if polys_b is None else float(polys_b.area)
    common = None
    if area_a == 0 or area_b == 0:
        common = 0.0
    elif polys_a is not None and polys_b is not None:
        common = float(area(intersection(polys_a, polys_b)))
    if any(value is not None and not np.isfinite(value) for value in (area_a, area_b, common)):
        raise ValueError("footprint comparison areas must be finite")
    return FootprintOverlap(area_a, area_b, common)


def metric_area_crs(name: str) -> CRS:
    """Return the projected, two-dimensional CRS for all planar area operations.

    Returns:
        A projected CRS with both axis units in metres.
    Raises:
        ValueError: The CRS cannot be used for planar metric areas.
    """
    crs = _horizontal_crs(name)
    if not crs.is_projected or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info):
        raise ValueError("area CRS must be projected with both axes in metres")
    return crs


def project_regions(
    supports: PixelFootprints | RasterGrid,
    area_crs: CRS,
    first: int,
    stop: int,
    *,
    use: MaskVector | None = None,
) -> tuple[np.ndarray[tuple[int], np.dtype[np.object_]], UInt8Vector]:
    """Project a contiguous range of footprints or nominal raster cells to a plane.

    The area operation uses straight edges between transformed vertices. The
    caller supplies contours and a chart suitable for this approximation; ambiguous
    geographic wraps, nonfinite transformations and invalid projected contours
    are not silently repaired.

    Returns:
        Polygons (or `None`) and coverage codes. An empty footprint has known zero
        area, but does not delimit a positive-area target cell.
    """
    source = _horizontal_crs(supports.crs)
    transform = (
        None
        if source.equals(area_crs, ignore_axis_order=True)
        else _prepare_transform(source, area_crs)
    )
    parts = np.full(stop - first, None, dtype=np.object_)
    codes = np.full(stop - first, CoverageStatus.COMPLETE, dtype=np.uint8)
    indices = range(first, stop) if use is None else np.flatnonzero(use[first:stop]) + first
    for index in indices:
        rings, status = _rings_at(supports, int(index))
        poly, code = _project_one(rings, status, source, transform)
        parts[index - first], codes[index - first] = poly, code
    return parts, codes


def _project_one(
    rings: tuple[FloatDenseMatrix[np.float64], ...],
    status: PixelFootprintStatus,
    source: CRS,
    transform: Transformer | None,
) -> tuple[Polygon | MultiPolygon | None, CoverageStatus]:
    if status == PixelFootprintStatus.INVALID:
        return None, CoverageStatus.INVALID_TARGET
    code = (
        CoverageStatus.INCOMPLETE
        if status == PixelFootprintStatus.INCOMPLETE
        else CoverageStatus.COMPLETE
    )
    if not rings:
        return None, code
    projected = []
    for ring in rings:
        if source.is_geographic and _crosses_wrap(ring, source):
            return None, CoverageStatus.UNRESOLVED_PROJECTION
        if transform is not None:
            x, y = _transform_xy(transform, ring[:, 0], ring[:, 1], "footprints to area CRS")
            ring = np.column_stack((x, y))
        if not np.isfinite(ring).all():
            return None, CoverageStatus.UNRESOLVED_PROJECTION
        projected.append(ring)
    geom = _polygon(tuple(projected))
    if geom.area == 0:
        return None, CoverageStatus.NONPOSITIVE_AREA
    if not geom.is_valid or not np.isfinite(geom.area):
        return None, CoverageStatus.UNRESOLVED_PROJECTION
    return geom, code


def _rings_at(
    supports: PixelFootprints | RasterGrid, index: int
) -> tuple[tuple[FloatDenseMatrix[np.float64], ...], PixelFootprintStatus]:
    if isinstance(supports, RasterGrid):
        r, c = divmod(index, supports.shape[1])
        r = np.array([r, r, r + 1, r + 1], dtype=np.float64)
        c = np.array([c, c + 1, c + 1, c], dtype=np.float64)
        a, b, x, d, e, y = supports.affine
        return (
            np.column_stack((a * c + b * r + x, d * c + e * r + y)),
        ), PixelFootprintStatus.COMPLETE
    status = PixelFootprintStatus(supports.status[index])
    start, stop = supports.pixel_offsets[index : index + 2]
    return tuple(
        supports.vertices_xy[supports.polygon_offsets[j] : supports.polygon_offsets[j + 1]]
        for j in range(start, stop)
    ), status


def _selected_union(support: PixelFootprints, crs: CRS, use: MaskVector | None):
    if use is None:
        use = np.ones(support.status.size, dtype=np.bool_)
    if use.dtype != np.bool_ or use.shape != support.status.shape:
        raise ValueError("footprint mask must be Boolean with one entry per pixel")
    if not use.any():
        return union_all([])
    parts, codes = project_regions(support, crs, 0, len(use), use=use)
    if np.any(codes[use] != CoverageStatus.COMPLETE):
        return None
    return union_all(parts[use])  # GEOS ignores None; an all-empty union is known empty.


def _check_offsets(offsets: IndexVector, size: int) -> None:
    if (
        offsets.dtype != np.intp
        or offsets.ndim != 1
        or not offsets.size
        or offsets[0] != 0
        or offsets[-1] != size
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("offsets must be nondecreasing intp boundaries covering the axis")


def _check_shape(shape: tuple[int, int] | None, size: int) -> None:
    if shape is not None and (
        len(shape) != 2 or any(type(i) is not int or i <= 0 for i in shape) or prod(shape) != size
    ):
        raise ValueError("footprint shape must have one cell per pixel in C order")


def _polygon(rings: tuple[FloatDenseMatrix[np.float64], ...]) -> Polygon | MultiPolygon:
    polygons = [Polygon(ring) for ring in rings]
    return polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)


def _horizontal_crs(name: str) -> CRS:
    try:
        crs = CRS.from_user_input(name)
    except ProjError as exc:
        raise ValueError(f"invalid horizontal CRS {name!r}") from exc
    if not (crs.is_projected or crs.is_geographic) or len(crs.axis_info) != 2:
        raise ValueError("footprint CRS must be two-dimensional and horizontal")
    return crs


def _crosses_wrap(ring: FloatDenseMatrix[np.float64], crs: CRS) -> bool:
    axis = next(axis for axis in crs.axis_info if axis.direction in ("east", "west"))
    lon = ring[:, 0] * axis.unit_conversion_factor
    return bool(np.any(np.abs(lon) > np.pi) or np.any(np.abs(lon - np.roll(lon, 1)) >= np.pi))


def _snapshot[A: np.ndarray](array: A) -> A:
    retained = array.copy(order="C")
    retained.setflags(write=False)
    return retained


class CellIntersections:
    """Measure projected source overlaps and common coverage of a raster cell."""

    def __init__(self, source: PixelFootprints, target: RasterGrid):
        """Project `source` contours to the metric plane of `target` once.

        Raises:
            ValueError: The target has no usable metric area.
        """
        crs = metric_area_crs(target.crs)
        polygons, status = project_regions(source, crs, 0, len(source.status))
        polygons[status != CoverageStatus.COMPLETE] = None
        self.status = _snapshot(status)
        self._source = polygons
        self._index = STRtree(polygons)
        self._cells, codes = project_regions(target, crs, 0, prod(target.shape))
        if np.any(codes != CoverageStatus.COMPLETE):
            raise ValueError("unusable target cell")

    def fractions(self, cell: int) -> dict[int, float]:
        """Measure positive intersections with row-major `cell`.

        Returns:
            Source position to fraction of cell area, excluding unknown footprints.
        """
        polygon = self._cells[cell]
        positions = np.sort(self._index.query(polygon))
        areas = area(intersection(polygon, self._source[positions]))
        return {
            int(i): float(a / polygon.area) for i, a in zip(positions, areas, strict=True) if a > 0
        }

    def common(self, cell: int, groups: Sequence[Sequence[int]]) -> float:
        """Intersect `cell` with each union of admitted source positions in `groups`.

        Returns:
            Fraction of the target covered by every group. Empty groups give zero.
        """
        region = self.common_region(cell, groups)
        return min(1.0, float(region.area / self._cells[cell].area))

    def common_region(self, cell: int, groups: Sequence[Sequence[int]]):
        """Clip the intersection of group unions to row-major `cell`.

        Returns:
            Immutable Shapely geometry in target metres, with holes. Unknown
            sources contribute no area. Consult read-only uint8 `status` in
            source order (CoverageStatus) before interpreting this lower bound.
        """
        covered = self._cells[cell] if groups else Polygon()
        for group in groups:
            if not group or covered.is_empty:
                return Polygon()
            covered = intersection(covered, union_all(self._source[list(group)]))
        return covered
