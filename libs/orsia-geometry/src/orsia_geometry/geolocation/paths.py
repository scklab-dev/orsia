"""Construct straight reflected paths in a local Cartesian scene with flat or gridded terrain."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from orsia_foundations.arrays import FloatVector
from orsia_foundations.pose import Vector3
from orsia_foundations.radiometry import PupilRay


@dataclass(frozen=True, eq=False)
class LocalSceneFrame:
    """An ITRF anchor (m) and the proper rotation from local (x, y, up) to ITRF.

    This is a Cartesian frame, not a conversion between altitude datums. The
    origin and rotation are owned read-only snapshots.
    """

    origin_itrf_m: Vector3
    local_to_itrf: np.ndarray[tuple[int, int], np.dtype[np.float64]]

    def __post_init__(self) -> None:
        rotation = self.local_to_itrf
        if (
            rotation.dtype != np.float64
            or rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.allclose(
                rotation.T @ rotation, np.eye(3, dtype=np.float64), rtol=0, atol=1e-10
            )
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError("local_to_itrf must be a proper float64 rotation")
        origin = self.origin_itrf_m
        if origin.dtype != np.float64 or origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("scene origin must be a finite float64 vector of length 3")
        object.__setattr__(self, "origin_itrf_m", _snapshot(origin))
        object.__setattr__(self, "local_to_itrf", _snapshot(rotation))


@dataclass(frozen=True, eq=False)
class SolarPathGeometry:
    """Intersecting paths, outward from a common surface point in one local frame.

    The first vertex of both paths is the impact. Successive `(x, y, z)` rows
    are segment endpoints in metres; the last vertex is the end of atmospheric
    support, or the pupil itself if inside. Incidence cosine is relative to the
    upward normal. Arrays returned by `flat_reflection_paths` are read-only.
    """

    sun_vertices_m: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    view_vertices_m: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    incidence_cosine: float

    def __post_init__(self) -> None:
        for name in ("sun_vertices_m", "view_vertices_m"):
            points = getattr(self, name)
            if (
                points.dtype != np.float64
                or points.ndim != 2
                or points.shape[1] != 3
                or points.shape[0] < 2
                or not np.isfinite(points).all()
                or np.any(np.all(points[1:] == points[:-1], axis=1))
            ):
                raise ValueError("each path needs finite float64 vertices and nonzero segments")
            object.__setattr__(self, name, _snapshot(points))
        if not np.array_equal(self.sun_vertices_m[0], self.view_vertices_m[0]):
            raise ValueError("slant paths must start at the same impact")
        if not 0 < self.incidence_cosine <= 1:
            raise ValueError("illuminated path incidence cosine must be in (0, 1]")


@dataclass(frozen=True, eq=False)
class LocalTerrain:
    """Piecewise-planar relief in the scene frame, not a resampling of WGS84 terrain.

    ``x_m`` and ``y_m`` are increasing node axes in metres. ``height_m`` is in
    `(y, x)` order in the same vertical datum. Each rectangle is split on the
    diagonal from its low-x, low-y corner to its high-x, high-y corner. A
    triangle with a NaN vertex and locations outside the grid have no height.
    ``ceiling_m`` is an attested height bound even where the height is unknown.
    All arrays are independent read-only float64 snapshots.
    """

    x_m: FloatVector[np.float64]
    y_m: FloatVector[np.float64]
    height_m: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    ceiling_m: float

    def __post_init__(self) -> None:
        """Validate and snapshot the terrain.

        Raises:
            ValueError: Invalid coordinates, height array or ceiling.
        """
        for name in ("x_m", "y_m", "height_m"):
            array = getattr(self, name)
            if array.dtype != np.float64:
                raise ValueError("local terrain arrays must be float64")
            object.__setattr__(self, name, _snapshot(array))
        _require_edges(self.x_m, minimum=2)
        _require_edges(self.y_m, minimum=2)
        height = self.height_m
        if (
            height.shape != (self.y_m.size, self.x_m.size)
            or np.isinf(height).any()
            or not np.isfinite(self.ceiling_m)
            or np.any(height > self.ceiling_m)
        ):
            raise ValueError("terrain heights must match (y, x) and be NaN or below the ceiling")


class TerrainPathStatus(Enum):
    """Geometry outcome when a pair of illuminated paths cannot be supplied."""

    MISS = auto()
    SHADOW = auto()
    UNKNOWN_SURFACE = auto()
    UNKNOWN_ILLUMINATION = auto()


def flat_reflection_paths(
    ray: PupilRay,
    frame: LocalSceneFrame,
    sun_direction_local: Vector3,
    interfaces_m: FloatVector,
    *,
    horizontal_edges_m: tuple[FloatVector, FloatVector] | None = None,
) -> SolarPathGeometry | None:
    """Intersect a pupil ray and a parallel solar beam with the horizontal surface.

    The first and last altitude interfaces are the flat ground and top of the
    atmosphere. Optional local x and y boundaries split the paths across cells;
    outside the horizontal boundaries paths are retained for the background.
    The view path is clipped at the pupil, including for a pupil inside the
    atmosphere. This model does not resolve terrain occultation or refraction.

    Returns:
        Two ordered local vertex arrays, or None for a known miss or darkness.

    Raises:
        ValueError: Invalid coordinates, directions or boundaries, a pupil at
            or below ground, or path segments not representable in float64.
    """
    _require_edges(interfaces_m, minimum=2)
    if horizontal_edges_m is not None:
        for edges in horizontal_edges_m:
            _require_edges(edges, minimum=0)
    _require_sun_direction(sun_direction_local)
    rotation = frame.local_to_itrf.T
    pupil = rotation @ (ray.origin_m - frame.origin_itrf_m)
    outward = -(rotation @ ray.unit_direction)
    height = float(pupil[2] - interfaces_m[0])
    if not np.isfinite(pupil).all() or not (np.isfinite(height) and height > 0):
        raise ValueError("pupil must be finite and above the flat surface")
    sun_cosine = float(sun_direction_local[2])
    if outward[2] <= 0 or sun_cosine <= 0:
        return None
    view_to_pupil = height / float(outward[2])
    impact = pupil - view_to_pupil * outward
    impact[2] = interfaces_m[0]
    depth = float(interfaces_m[-1] - interfaces_m[0])
    boundaries = (
        (*horizontal_edges_m, interfaces_m[1:-1])
        if horizontal_edges_m is not None
        else ((), (), interfaces_m[1:-1])
    )
    sun = _vertices(impact, sun_direction_local, depth / sun_cosine, boundaries)
    view = _vertices(impact, outward, min(view_to_pupil, depth / float(outward[2])), boundaries)
    return SolarPathGeometry(sun, view, min(1.0, sun_cosine))


def terrain_reflection_paths(
    ray: PupilRay,
    frame: LocalSceneFrame,
    sun_direction_local: Vector3,
    interfaces_m: FloatVector,
    terrain: LocalTerrain,
    *,
    horizontal_edges_m: tuple[FloatVector, FloatVector] | None = None,
) -> SolarPathGeometry | TerrainPathStatus:
    """Trace direct solar paths over piecewise-planar Cartesian terrain.

    The first atmospheric interface is at or below all known terrain heights;
    the last is above the attested ceiling. The view search covers the ray down
    to the first interface. A missing triangle before the first hit gives
    ``UNKNOWN_SURFACE``, and a hit on a facet edge, where this API does not assign a normal, also
    gives this status. A known back-facing surface or a verified terrain block
    gives ``SHADOW``. Solar clearance is traced up to the ceiling, not just in
    the impact cell. Missing support below the ceiling makes clearance unknown.
    Locally incident, non-ascending solar rays have unresolved distant horizons.
    Horizontal edges, if given, split the paths independently of the relief grid.

    Returns:
        Two ordered local paths with the actual incidence cosine, or a status.

    Raises:
        ValueError: Invalid boundaries, direction or terrain extent.
    """
    _require_edges(interfaces_m, minimum=2)
    if np.any(terrain.height_m < interfaces_m[0]) or interfaces_m[-1] <= terrain.ceiling_m:
        raise ValueError("atmospheric interfaces must enclose the terrain and its ceiling")
    boundaries = ((), (), interfaces_m[1:-1])
    if horizontal_edges_m is not None:
        for edges in horizontal_edges_m:
            _require_edges(edges, minimum=0)
        boundaries = (*horizontal_edges_m, interfaces_m[1:-1])
    _require_sun_direction(sun_direction_local)
    rotation = frame.local_to_itrf.T
    pupil = rotation @ (ray.origin_m - frame.origin_itrf_m)
    inward = rotation @ ray.unit_direction
    if inward[2] >= 0:
        return (
            TerrainPathStatus.MISS
            if pupil[2] > terrain.ceiling_m
            else TerrainPathStatus.UNKNOWN_SURFACE
        )
    if not np.isfinite(pupil).all() or pupil[2] <= interfaces_m[0]:
        return TerrainPathStatus.UNKNOWN_SURFACE
    end = (interfaces_m[0] - pupil[2]) / inward[2]
    contact = _terrain_first_contact(terrain, pupil, inward, float(end))
    if isinstance(contact, TerrainPathStatus):
        # A descending ray on fully supported relief must intersect before
        # the floor. No bracket in that case is not evidence for a miss.
        return TerrainPathStatus.UNKNOWN_SURFACE
    distance, facet = contact
    impact = pupil + distance * inward
    if not facet.contains_interior(impact):
        return TerrainPathStatus.UNKNOWN_SURFACE
    cosine = facet.cosine(sun_direction_local)
    illumination = _illumination(terrain, impact, sun_direction_local, cosine)
    if illumination is not None:
        return illumination
    depth = float(interfaces_m[-1] - impact[2])
    sun = _vertices(impact, sun_direction_local, depth / float(sun_direction_local[2]), boundaries)
    view = _vertices(impact, -inward, min(distance, depth / float(-inward[2])), boundaries)
    return SolarPathGeometry(sun, view, min(1.0, cosine))


@dataclass(frozen=True, eq=False)
class _Facet:
    corner: Vector3
    dx_dy: tuple[float, float]
    gradient: tuple[float, float]

    def clearance(self, point: Vector3) -> float:
        x, y, z = point - self.corner
        return float(z - self.gradient[0] * x - self.gradient[1] * y)

    def slope(self, direction: Vector3) -> float:
        gx, gy = self.gradient
        return float(direction[2] - gx * direction[0] - gy * direction[1])

    def cosine(self, direction: Vector3) -> float:
        return float(self.slope(direction) / np.hypot(np.hypot(*self.gradient), 1))

    def contains_interior(self, point: Vector3) -> bool:
        x, y = (point[:2] - self.corner[:2]) / self.dx_dy
        margin = 32 * np.finfo(np.float64).eps
        return margin < x < 1 - margin and margin < y < 1 - margin and abs(x - y) > margin


def _illumination(
    terrain: LocalTerrain,
    impact: Vector3,
    direction: Vector3,
    cosine: float,
) -> TerrainPathStatus | None:
    if cosine <= 0:
        return TerrainPathStatus.SHADOW
    if direction[2] <= 0:
        return TerrainPathStatus.UNKNOWN_ILLUMINATION
    reach = float((terrain.ceiling_m - impact[2]) / direction[2])
    if reach <= 0:
        return None
    blocker = _terrain_first_contact(terrain, impact, direction, reach, ignore_launch=True)
    if blocker is TerrainPathStatus.MISS:
        return None
    if blocker is TerrainPathStatus.UNKNOWN_SURFACE:
        return TerrainPathStatus.UNKNOWN_ILLUMINATION
    return TerrainPathStatus.SHADOW


def _terrain_first_contact(
    terrain: LocalTerrain,
    origin: Vector3,
    direction: Vector3,
    end: float,
    *,
    ignore_launch: bool = False,
) -> tuple[float, _Facet] | TerrainPathStatus:
    if not (np.isfinite(end) and end > 0 and np.isfinite(origin).all()):
        return TerrainPathStatus.UNKNOWN_SURFACE
    ceiling = np.array([terrain.ceiling_m], dtype=np.float64)
    edges = _crossings(origin, direction, end, (terrain.x_m, terrain.y_m, ceiling))
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mid = origin + (a + (b - a) * 0.5) * direction
        if mid[2] > terrain.ceiling_m:
            continue
        cell = _terrain_cell(terrain, mid)
        if cell is None:
            return TerrainPathStatus.UNKNOWN_SURFACE
        for left, right, facet in _terrain_sections(terrain, origin, direction, cell, a, b):
            if facet is None:
                return TerrainPathStatus.UNKNOWN_SURFACE
            # Both height and ray are affine in each triangle. A sign change or
            # contact at the right boundary is sufficient; no along-ray sampling.
            launch = ignore_launch and left == 0
            f0 = 0.0 if launch else facet.clearance(origin + left * direction)
            f1 = (
                (right - left) * facet.slope(direction)
                if launch
                else facet.clearance(origin + right * direction)
            )
            if not np.isfinite((f0, f1)).all():
                return TerrainPathStatus.UNKNOWN_SURFACE
            if f0 <= 0 and not launch:
                return TerrainPathStatus.UNKNOWN_SURFACE if left == 0 else (float(left), facet)
            if f1 <= 0:
                fraction = f0 / (f0 - f1) if f0 > 0 else 0.0
                return float(left + fraction * (right - left)), facet
    return TerrainPathStatus.MISS


def _terrain_sections(
    terrain: LocalTerrain,
    origin: Vector3,
    direction: Vector3,
    cell: tuple[int, int],
    a: np.float64,
    b: np.float64,
) -> Iterator[tuple[np.float64, np.float64, _Facet | None]]:
    ix, iy = cell
    base = np.array([terrain.x_m[ix], terrain.y_m[iy]], dtype=np.float64)
    dx, dy = terrain.x_m[ix + 1] - base[0], terrain.y_m[iy + 1] - base[1]
    offset = origin[:2] - base
    diagonal_speed = direction[0] / dx - direction[1] / dy
    diagonal_start = offset[0] / dx - offset[1] / dy
    diagonal = -diagonal_start / diagonal_speed if diagonal_speed != 0 else np.float64(np.inf)
    ts = (a, diagonal, b) if a < diagonal < b else (a, b)
    for left, right in zip(ts[:-1], ts[1:], strict=True):
        lower = diagonal_start + (left + (right - left) * 0.5) * diagonal_speed >= 0
        yield left, right, _terrain_facet(terrain, ix, iy, float(dx), float(dy), bool(lower))


def _terrain_cell(terrain: LocalTerrain, point: Vector3) -> tuple[int, int] | None:
    indices = []
    for axis, value in zip((terrain.x_m, terrain.y_m), point[:2], strict=True):
        if not axis[0] <= value <= axis[-1]:
            return None
        indices.append(min(int(np.searchsorted(axis, value, side="right")) - 1, axis.size - 2))
    return indices[0], indices[1]


def _terrain_facet(
    terrain: LocalTerrain,
    ix: int,
    iy: int,
    dx: float,
    dy: float,
    lower: bool,
) -> _Facet | None:
    h = terrain.height_m
    z0, z1 = h[iy, ix], h[iy + 1, ix + 1]
    zm = h[iy, ix + 1] if lower else h[iy + 1, ix]
    if not np.all(np.isfinite((z0, z1, zm))):
        return None
    rise = float(zm - z0), float(z1 - zm)
    gx, gy = rise if lower else rise[::-1]
    corner = np.array([terrain.x_m[ix], terrain.y_m[iy], z0], dtype=np.float64)
    return _Facet(corner, (dx, dy), (gx / dx, gy / dy))


def _require_sun_direction(direction: Vector3) -> None:
    if (
        direction.dtype != np.float64
        or direction.shape != (3,)
        or not np.isfinite(direction).all()
        or not np.isclose(np.linalg.norm(direction), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("solar direction must be a float64 unit vector pointing toward the Sun")


def _vertices(
    impact: Vector3,
    direction: Vector3,
    end: float,
    boundaries: tuple[FloatVector | tuple[()], ...],
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    if not (np.isfinite(end) and end > 0 and np.isfinite(impact).all()):
        raise ValueError("path length and impact must be finite")
    s = _crossings(impact, direction, end, boundaries)
    return impact + s[:, None] * direction


def _crossings(
    origin: Vector3,
    direction: Vector3,
    end: float,
    boundaries: tuple[FloatVector | tuple[()], ...],
) -> FloatVector[np.float64]:
    crossings = [np.array([0, end], dtype=np.float64)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for coordinate, speed, edges in zip(origin, direction, boundaries, strict=True):
            if speed != 0 and len(edges):
                s = (np.asarray(edges, dtype=np.float64) - coordinate) / speed
                crossings.append(s[(0 < s) & (s < end)])
    return np.unique(np.concatenate(crossings))


def _require_edges(edges: FloatVector, *, minimum: int) -> None:
    if (
        edges.ndim != 1
        or edges.size < minimum
        or not np.isfinite(edges).all()
        or np.any(edges[1:] <= edges[:-1])
    ):
        raise ValueError("boundaries must be finite increasing vectors")


def _snapshot[A: np.ndarray](array: A) -> A:
    retained = array.copy()
    retained.flags.writeable = False
    return retained
