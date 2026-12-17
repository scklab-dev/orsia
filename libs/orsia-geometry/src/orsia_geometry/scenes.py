"""Find continuous scenes along straight scan lines in a projected metric grid."""

from dataclasses import dataclass
from math import hypot, isfinite
from typing import TYPE_CHECKING

from shapely import LineString, Point, Polygon, box, get_coordinates, line_merge, union_all
from shapely.affinity import affine_transform

from .remap.grids.affine import _prepare_transform

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from .footprints import CellIntersections
    from .geolocation.target import GroundPoint
    from .remap.grids.affine import RasterGrid


@dataclass(frozen=True, slots=True)
class Scene:
    """Connected scene in scan coordinates relative to the first grid corner.

    Attributes:
        start_m: First along-track cut.
        stop_m: Last along-track cut.
        left_m: Left edge at the site, positive across to the right.
        right_m: Right edge at the site.
        along_error_m: Site minus scene centre along track.
        across_error_m: Site minus local segment centre across track.
        positions: Source positions contributing positive area, in source order.
    """

    start_m: float
    stop_m: float
    left_m: float
    right_m: float
    along_error_m: float
    across_error_m: float
    positions: tuple[int, ...]

    @property
    def cost(self) -> float:
        """Sum of absolute offsets normalized by length and local width."""
        return abs(self.along_error_m) / (self.stop_m - self.start_m) + abs(self.across_error_m) / (
            self.right_m - self.left_m
        )


def continuous_scenes(
    grid: RasterGrid,
    overlaps: CellIntersections,
    groups: dict[int, Sequence[Sequence[int]]],
    site: GroundPoint,
    length_m: float | None,
    *,
    along_margin_pct: float,
    across_margin_pct: float,
) -> Iterator[Scene]:
    """Find connected scenes containing `site` in `grid` scan coordinates.

    Use `overlaps` and admitted source `groups` by row-major cell. The grid
    advances along the reference path by row and to the right by column.
    Omit `length_m` with None for as many lines as columns. Both
    `along_margin_pct` and `across_margin_pct` are inclusive percentages.

    Yields:
        Scenes in ascending start order for the supplied polygon model.
    Raises:
        ValueError: Nonorthogonal scan grid or invalid length or margins.
    """
    if length_m is not None and not 0 < length_m < float("inf"):
        raise ValueError("require positive finite length")
    if not all(isfinite(x) and x >= 0 for x in (along_margin_pct, across_margin_pct)):
        raise ValueError("invalid margins")
    transform, step, width = _scan_axes(grid)
    x, y = _prepare_transform("EPSG:4326", grid.crs).transform(site.lon_deg, site.lat_deg)
    if not isfinite(x + y):
        return
    point = affine_transform(Point(x, y), transform)
    regions = {
        i: affine_transform(overlaps.common_region(i, g), transform) for i, g in groups.items()
    }
    common = union_all(list(regions.values()))
    if not common.covers(point):
        return
    length = length_m if length_m is not None else grid.shape[1] * step
    for start in _starts(
        common, point.x, length, grid.shape, step, length_m is None, along_margin_pct
    ):
        stop = start + length
        along = point.x - (start + length / 2)
        if abs(along) > length * along_margin_pct / 100:
            continue
        for part, left, right in _sections(common, point, start, stop, width):
            across = point.y - (left + right) / 2
            if abs(across) <= (right - left) * across_margin_pct / 100:
                positions = _positions(overlaps, groups, regions, part, transform)
                yield Scene(start, stop, left, right, along, across, positions)


def _scan_axes(grid):
    a, b, c, d, e, f = grid.affine
    step, pitch = hypot(b, e), hypot(a, d)
    if abs(a * b + d * e) > 1e-12 * step * pitch:
        raise ValueError("scan grid must be orthogonal")
    return (
        (
            b / step,
            e / step,
            a / pitch,
            d / pitch,
            -(b * c + e * f) / step,
            -(a * c + d * f) / pitch,
        ),
        step,
        pitch * grid.shape[1],
    )


def _starts(region, s, length, shape, step, square, margin):
    if square:
        return [
            i * step for i in range(shape[0] - shape[1] + 1) if i * step <= s <= i * step + length
        ]
    centre = s - length / 2
    lower = max(0.0, s - length, centre - length * margin / 100)
    upper = min(step * shape[0] - length, s, centre + length * margin / 100)
    if upper < lower:
        return []
    # Topology can change when either cut crosses a contour vertex.
    events = {lower, upper, min(max(centre, lower), upper)}
    for value in get_coordinates(region)[:, 0]:
        events.update(float(v) for v in (value, value - length) if lower < v < upper)
    edges = sorted(events)
    events.update((a + b) / 2 for a, b in zip(edges, edges[1:], strict=False))
    return sorted(events)


def _sections(common, point, start, stop, width):
    def cut(t):
        return LineString([(t, -1), (t, width + 1)])

    clipped = common.intersection(box(start, -1, stop, width + 1))
    for part in _polygons(clipped):
        if not part.covers(point) or not all(
            part.intersection(cut(t)).length > 0 for t in (start, stop)
        ):
            continue
        lines = line_merge(part.intersection(cut(point.x)))
        for line in getattr(lines, "geoms", (lines,)):
            if line.length > 0 and line.covers(point):
                yield part, line.bounds[1], line.bounds[3]


def _polygons(region):
    if isinstance(region, Polygon):
        yield region
    else:
        for part in getattr(region, "geoms", ()):
            yield from _polygons(part)


def _positions(overlaps, groups, regions, part, transform):
    positions = set()
    for cell, by_band in groups.items():
        used = regions[cell].intersection(part)
        if used.area > 0:
            for group in by_band:
                for i in group:
                    source = affine_transform(overlaps.common_region(cell, [[i]]), transform)
                    if used.intersection(source).area > 0:
                        positions.add(i)
    return tuple(sorted(positions))
