"""Locate dated physical-pixel centres and sampled angular footprints."""

from dataclasses import dataclass
from enum import Enum
from math import ceil, isfinite
from typing import TYPE_CHECKING, Protocol

import numpy as np
from shapely import MultiPolygon, Polygon, union_all

from orsia_foundations.indexing import checked_positions
from orsia_foundations.radiometry import PupilRay
from orsia_foundations.time import validate_utc_epoch

from .footprints import (
    PixelFootprints,
    PixelFootprintStatus,
    _crosses_wrap,
    _horizontal_crs,
    _snapshot,
)
from .geolocation.pose import _validate_rotations, _validate_vectors
from .remap.grids.affine import _prepare_transform, _transform_xy
from .terrain import GroundHitStatus

if TYPE_CHECKING:
    from datetime import datetime

    from pyproj import CRS, Transformer

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, IndexVector, UInt8Vector
    from orsia_foundations.image import PixelAddress, PixelAddresses
    from orsia_foundations.pose import OpticalFrame, PoseTrack, Vector3
    from orsia_foundations.timebase import OpticalWindows

    from .terrain import Terrain


@dataclass(frozen=True, slots=True, eq=False)
class LineOfSight:
    """One read-only float64 unit vector in a specific optical frame."""

    unit_direction: Vector3
    optical_frame: OpticalFrame

    def __post_init__(self) -> None:
        _check_unit_rows(self.unit_direction[None, :])
        object.__setattr__(self, "unit_direction", _snapshot(self.unit_direction))


@dataclass(frozen=True, slots=True, eq=False)
class LinesOfSight:
    """Dated-read order of optical directions; index -1 represents a row of NaNs."""

    unit_directions: FloatDenseMatrix[np.float64]
    optical_frames: tuple[OpticalFrame, ...]
    frame_index: IndexVector

    def __post_init__(self) -> None:
        directions, index = self.unit_directions, self.frame_index
        frames = tuple(self.optical_frames)
        if index.dtype != np.intp or index.ndim != 1 or directions.shape != (index.size, 3):
            raise ValueError("visées must have one intp frame index per direction triple")
        if (
            np.any((index < -1) | (index >= len(frames)))
            or not np.isnan(directions[index < 0]).all()
        ):
            raise ValueError("visées require a known frame or an explicit unknown direction")
        _check_unit_rows(directions[index >= 0])
        object.__setattr__(self, "unit_directions", _snapshot(directions))
        object.__setattr__(self, "frame_index", _snapshot(index))
        object.__setattr__(self, "optical_frames", frames)

    def at(self, position: int) -> LineOfSight | None:
        """Read the visée and its frame at the explicit input position.

        Returns:
            The visée, or `None` when the direction is unknown.
        Raises:
            IndexError: The position is not on the visée axis.
        """
        if not 0 <= position < self.frame_index.size:
            raise IndexError("position is outside the visée axis")
        index = self.frame_index[position]
        if index == -1:
            return None
        return LineOfSight(self.unit_directions[position], self.optical_frames[index])


class MissingBoundary(Enum):
    """Reasons why a field boundary cannot be established."""

    OUTSIDE_CHARACTERIZATION = "outside_characterization"
    INCOMPLETE_CHARACTERIZATION = "incomplete_characterization"


class InstrumentViewingGeometry(Protocol):
    """Supply directions for physical pixels in the shared optical frame."""

    @property
    def optical_frame(self) -> OpticalFrame:
        """Input frame of the pose rotations."""
        ...

    def center_los(self, pixel: PixelAddress, t_s: float) -> Vector3 | None:
        """Return a unit optical direction or `None` for an unknown centre."""
        ...

    def field_boundary(
        self,
        pixel: PixelAddress,
        t_s: float,
    ) -> tuple[FloatDenseMatrix[np.float64], ...] | MissingBoundary:
        """Return direction rings oriented about the outward look direction.

        Positive circulation by the right-hand rule about the look direction
        denotes an exterior; negative circulation denotes a hole. An exterior
        inside a hole adds back its enclosed region, subject to nested holes.
        Consecutive unit vectors are joined by the shorter great-circle arc.
        An empty tuple establishes a known empty field, unlike `MissingBoundary`.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class GroundLocations:
    """Ordered float64 x/y/height triples and uint8 statuses, retained read-only.

    Coordinates use horizontal CRS x/y axis order. A `HIT` has finite x/y and a
    height that may be NaN. Other statuses do not carry a coordinate. The height
    unit and datum are explicit even when the height is unavailable.
    """

    xyz: FloatDenseMatrix[np.float64]
    status: UInt8Vector
    crs: str
    vertical_datum: str
    axis_units: tuple[str, str, str]

    def __post_init__(self) -> None:
        xyz, status = self.xyz, self.status
        if status.dtype != np.uint8 or status.ndim != 1 or np.any(status > GroundHitStatus.NO_READ):
            raise ValueError("ground locations require one known uint8 status per point")
        if xyz.dtype != np.float64 or xyz.shape != (status.size, 3):
            raise ValueError("ground locations require one float64 coordinate triple per point")
        hit = status == GroundHitStatus.HIT
        if (
            not np.isfinite(xyz[hit, :2]).all()
            or np.isinf(xyz[hit, 2]).any()
            or not np.isnan(xyz[~hit]).all()
        ):
            raise ValueError("ground coordinates must agree with the hit status")
        units = tuple(self.axis_units)
        if len(units) != 3 or units[:2] != _xy_units(_horizontal_crs(self.crs)):
            raise ValueError("ground x/y units must match the horizontal CRS axes")
        if not self.vertical_datum or not units[2]:
            raise ValueError("ground coordinates require a vertical datum and unit")
        object.__setattr__(self, "xyz", _snapshot(xyz))
        object.__setattr__(self, "status", _snapshot(status))
        object.__setattr__(self, "axis_units", units)

    def wgs84_xy(self) -> FloatDenseMatrix[np.float64]:
        """Convert usable horizontal positions to WGS84 longitude/latitude degrees.

        Returns:
            Aligned coordinate pairs; a miss or local transform failure stays NaN.
        """
        transformer = _prepare_transform(self.crs, "EPSG:4326")
        lon, lat = _transform_xy(transformer, self.xyz[:, 0], self.xyz[:, 1], "ground to WGS84")
        usable = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
        return np.column_stack((np.where(usable, lon, np.nan), np.where(usable, lat, np.nan)))


@dataclass(frozen=True, slots=True)
class FootprintDiscretization:
    """Bound sample spacings in radians and seconds and resolved chord error in metres."""

    angular_step_rad: float
    time_step_s: float
    ground_tolerance_m: float

    def __post_init__(self) -> None:
        if any(
            not isfinite(x) or x <= 0
            for x in (self.angular_step_rad, self.time_step_s, self.ground_tolerance_m)
        ):
            raise ValueError(
                "footprint discretization requires positive finite steps and tolerance"
            )


def locate_centers(
    pixels: PixelAddresses,
    times_s: Float64Vector,
    viewing: InstrumentViewingGeometry,
    pose: PoseTrack,
    surface: Terrain,
    *,
    epoch_utc: datetime,
) -> GroundLocations:
    """Trace central pupil rays at supplied times; an unknown ray does not erase other hits.

    Returns:
        Ground contacts in pixel order, in the terrain horizontal CRS and vertical datum.
    Raises:
        ValueError: Inputs, optical frames, epoch or a provider output are invalid.
    """
    _check_pose(viewing, pose, epoch_utc)
    n = len(pixels.rc)
    if times_s.dtype != np.float64 or times_s.shape != (n,) or not np.isfinite(times_s).all():
        raise ValueError("centre times must be a finite float64 vector aligned to pixels")
    crs = _horizontal_crs(surface.horizontal_crs)
    xyz = np.full((n, 3), np.nan, dtype=np.float64)
    codes = np.full(n, GroundHitStatus.MISSING_POSE, dtype=np.uint8)
    for i, t in enumerate(times_s):
        if not pose.validity.start_s <= t <= pose.validity.stop_s:
            continue
        direction = viewing.center_los(pixels.at(i), float(t))
        if direction is None:
            codes[i] = GroundHitStatus.MISSING_OPTICS
            continue
        _check_unit_rows(direction[None, :])
        hit = _intersect(surface, _pose_at(pose, float(t)), direction)
        if isinstance(hit, GroundHitStatus):
            codes[i] = hit
        else:
            codes[i], xyz[i] = GroundHitStatus.HIT, hit
    return GroundLocations(
        xyz, codes, surface.horizontal_crs, surface.vertical_datum, (*_xy_units(crs), "metre")
    )


def locate_footprints(
    pixels: PixelAddresses,
    windows: OpticalWindows,
    viewing: InstrumentViewingGeometry,
    pose: PoseTrack,
    surface: Terrain,
    boundary: FootprintDiscretization,
    *,
    epoch_utc: datetime,
    positions: IndexVector | None = None,
) -> PixelFootprints:
    """Union the resolved instantaneous footprints sampled in each half-open exposure.

    A known lack of opening yields `EMPTY`; unknown required samples yield
    `INCOMPLETE`, retaining any other resolved patches. A union with a hole is
    `INVALID` with no contour. No hull closes gaps between disjoint components.
    Angular refinement checks ground chord error at sampled midpoints, not a
    global bound. The terrain CRS must be continuous over the traced contours.

    Returns:
        Contours in the terrain CRS, in native or explicitly selected order.
    Raises:
        ValueError: Windows, positions, pose conventions or angular geometry are invalid.
    """
    _check_pose(viewing, pose, epoch_utc)
    n = len(pixels.rc)
    if windows.bounds_s.shape[0] != n:
        raise ValueError("optical windows must align to the full pixel axis")
    indices = np.arange(n, dtype=np.intp) if positions is None else checked_positions(positions, n)
    horizontal_crs = surface.horizontal_crs
    statuses = np.empty(indices.size, dtype=np.uint8)
    if not indices.size:
        return PixelFootprints.from_contours((), statuses, horizontal_crs)
    crs = _horizontal_crs(horizontal_crs)
    tracer = _Trace(viewing, pose, surface, boundary, crs, _prepare_transform(crs, "EPSG:4978"))
    contours = []
    for output, i in enumerate(indices):
        rings, status = tracer.footprint(pixels.at(int(i)), windows.bounds_s[i])
        contours.append(rings)
        statuses[output] = status
    return PixelFootprints.from_contours(contours, statuses, horizontal_crs)


@dataclass(frozen=True, slots=True, eq=False)
class _Trace:
    viewing: InstrumentViewingGeometry
    pose: PoseTrack
    surface: Terrain
    rule: FootprintDiscretization
    crs: CRS
    metric: Transformer

    def footprint(self, pixel: PixelAddress, bounds: FloatDenseMatrix[np.float64]):
        patches, unknown = [], False
        for start, stop in bounds:
            if start == stop:
                continue
            last = np.nextafter(stop, start)
            count = _count(float(stop - start), self.rule.time_step_s)
            for time in np.unique(np.linspace(start, last, count + 1, dtype=np.float64)):
                patch = self.patch(pixel, float(time))
                if patch is None:
                    unknown = True
                else:
                    patches.append(patch)
        union = union_all(patches)
        if union.is_empty:
            return (), PixelFootprintStatus.INCOMPLETE if unknown else PixelFootprintStatus.EMPTY
        polygons = tuple(union.geoms) if isinstance(union, MultiPolygon) else (union,)
        if not union.is_valid:
            return (), PixelFootprintStatus.INVALID
        rings = []
        for polygon in polygons:
            if not isinstance(polygon, Polygon) or len(polygon.interiors):
                return (), PixelFootprintStatus.INVALID
            rings.append(np.asarray(polygon.exterior.coords, dtype=np.float64)[:-1])
        status = PixelFootprintStatus.INCOMPLETE if unknown else PixelFootprintStatus.COMPLETE
        return tuple(rings), status

    def patch(self, pixel: PixelAddress, time: float):
        if not self.pose.validity.start_s <= time <= self.pose.validity.stop_s:
            return None
        rings = self.viewing.field_boundary(pixel, time)
        if isinstance(rings, MissingBoundary):
            return None
        if not rings:
            return Polygon()
        for ring in rings:
            _check_unit_rows(ring)
            if len(ring) < 3:
                raise ValueError("angular rings require at least three unit directions")
        look = rings[0].mean(axis=0)
        if any(np.any(ring @ look <= 0) for ring in rings):
            raise ValueError("angular rings must share one forward hemisphere")
        contact = _Contact(self.surface, _pose_at(self.pose, time), self.metric, self.rule)
        exteriors, holes = [], []
        for ring in rings:
            reached = contact.ring(ring)
            if reached is None or (self.crs.is_geographic and _crosses_wrap(reached, self.crs)):
                return None
            poly = Polygon(reached)
            if not poly.is_valid or poly.area <= 0:
                return None
            signed = float(np.sum(np.cross(ring, np.roll(ring, -1, axis=0)) @ look))
            if signed == 0:
                return None
            (exteriors if signed > 0 else holes).append(poly)
        return _oriented_patch(exteriors, holes)


def _oriented_patch(exteriors: list[Polygon], holes: list[Polygon]):
    domain = union_all(exteriors)
    if domain.is_empty or any(not domain.contains(hole) for hole in holes):
        return None
    if not holes:
        return domain
    # A hole removes only what is not covered by an exterior nested within it.
    # Deeper holes still make their own cuts, independent of input ring order.
    cuts = []
    for hole in holes:
        islands = [p for p in exteriors if hole.contains(p) and not hole.equals(p)]
        cuts.append(hole.difference(union_all(islands)) if islands else hole)
    return domain.difference(union_all(cuts))


@dataclass(frozen=True, slots=True, eq=False)
class _Contact:
    surface: Terrain
    pose: tuple[Vector3, FloatDenseMatrix[np.float64]]
    metric: Transformer
    rule: FootprintDiscretization

    def ring(self, rays: FloatDenseMatrix[np.float64]) -> FloatDenseMatrix[np.float64] | None:
        if np.array_equal(rays[0], rays[-1]):
            rays = rays[:-1]
        points = []
        for a, b in zip(rays, np.roll(rays, -1, axis=0), strict=True):
            segment = self.edge(a, b, 0)
            if segment is None:
                return None
            points.extend(segment)
        return np.array(points, dtype=np.float64) if len(points) >= 3 else None

    def edge(self, a: Vector3, b: Vector3, depth: int) -> list[Float64Vector] | None:
        angle = float(2 * np.arcsin(min(1, np.linalg.norm(a - b) / 2)))
        if angle == 0:
            return []
        middle = a + b
        middle = middle / np.linalg.norm(middle)
        xy = None if angle > self.rule.angular_step_rad else self.check_chord(a, middle, b)
        if xy is not None and not np.isfinite(xy).all():
            return None
        if xy is not None:
            return [xy]
        if depth >= 20:
            return None
        left = self.edge(a, middle, depth + 1)
        if left is None:
            return None
        right = self.edge(middle, b, depth + 1)
        return None if right is None else left + right

    def check_chord(self, a: Vector3, middle: Vector3, b: Vector3) -> Float64Vector | None:
        locations = [_intersect(self.surface, self.pose, ray) for ray in (a, middle, b)]
        if any(isinstance(point, GroundHitStatus) for point in locations):
            return np.full(2, np.nan, dtype=np.float64)
        coordinates = np.array(locations, dtype=np.float64)[:, :2]
        x, y = coordinates.T
        metric = np.array(
            self.metric.transform(x.tolist(), y.tolist(), [0.0, 0.0, 0.0]), dtype=np.float64
        ).T
        if not np.isfinite(metric).all():
            return np.full(2, np.nan, dtype=np.float64)
        start, midpoint, end = metric
        delta = end - start
        length = float(delta @ delta)
        weight = np.clip((midpoint - start) @ delta / length, 0, 1) if length > 0 else 0
        error = np.linalg.norm((midpoint - start) - weight * delta)
        return coordinates[0] if error <= self.rule.ground_tolerance_m else None


def _intersect(surface: Terrain, pose, direction: Vector3):
    origin, rotation = pose
    hit = surface.intersect(PupilRay(origin, rotation @ direction, "ITRF"))
    if isinstance(hit, GroundHitStatus):
        if hit not in (GroundHitStatus.OFF_EARTH, GroundHitStatus.UNKNOWN):
            raise ValueError("terrain must return a point, OFF_EARTH or UNKNOWN")
    elif (
        hit.dtype != np.float64
        or hit.shape != (3,)
        or not np.isfinite(hit[:2]).all()
        or np.isinf(hit[2])
    ):
        raise ValueError("terrain must return finite float64 x/y and finite or unknown height")
    return hit


def _check_pose(viewing: InstrumentViewingGeometry, pose: PoseTrack, epoch: datetime) -> None:
    validate_utc_epoch(epoch)
    if (
        pose.validity.epoch != epoch
        or pose.optical_frame is not viewing.optical_frame
        or pose.earth_frame != "ITRF"
    ):
        raise ValueError(
            "viewing and pose must use the same optical frame and UTC epoch and an ITRF pose"
        )


def _pose_at(pose: PoseTrack, time: float) -> tuple[Vector3, FloatDenseMatrix[np.float64]]:
    origin, rotation = pose.at(time)
    _validate_vectors(origin, (3,), "pupil origin")
    _validate_rotations(rotation, (3, 3))
    return origin, rotation


def _check_unit_rows(rows: FloatDenseMatrix[np.float64]) -> None:
    if (
        rows.dtype != np.float64
        or rows.ndim != 2
        or rows.shape[1] != 3
        or not np.allclose(np.linalg.norm(rows, axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("optical directions must be float64 unit vectors")


def _count(span: float, step: float) -> int:
    n = span / step
    if not isfinite(n) or n > 1_000_000:
        raise ValueError(
            "footprint discretization exceeds one million time subdivisions per window"
        )
    return max(1, ceil(n))


def _xy_units(crs: CRS) -> tuple[str, str]:
    first, second = crs.axis_info
    if first.direction in ("north", "south") and second.direction in ("east", "west"):
        first, second = second, first
    return first.unit_name, second.unit_name
