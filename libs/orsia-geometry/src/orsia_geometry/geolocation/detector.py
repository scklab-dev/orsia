"""Map detector coordinates and ground points at a supplied exposure time."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.time import validate_times
from orsia_geometry.earth.geodetic import to_geocentric
from orsia_geometry.earth.terrain import TerrainSurface, surface_heights, validate_coordinates
from orsia_geometry.geolocation.pose import _optical_poses
from orsia_geometry.geolocation.rays import (
    GroundLocations,
    _require_surface,
    _unit_vectors,
    _visibility,
    rays_to_ground,
)
from orsia_geometry.geolocation.status import GeolocationStatus

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix
    from orsia_foundations.detector_mapping import DetectorCoordinates, OpticalDirections
    from orsia_foundations.image import PixelCoordinates
    from orsia_geometry.geolocation.pose import OpticalPoseModel


class DetectorProjection(Protocol):
    """Nominal or calibrated mapping between detector coordinates and optical directions.

    Use the same optical axes and projection domain in both directions. Each result row k
    corresponds to input row k and its exposure time times_s[k]. The boolean mask valid
    defines which rows have usable projection values. A false row keeps its place and its
    values are ignored, regardless of whether they are NaN.
    """

    def pixels_to_directions(
        self, pixels_rc: PixelCoordinates, times_s: Float64Vector
    ) -> OpticalDirections:
        """Map continuous detector coordinates to optical-frame unit directions.

        Args:
            pixels_rc: Float64 (N, 2) coordinates in (row, column) order, with (0, 0) at
                the centre of the first pixel.
            times_s: Float64 (N,) exposure times in elapsed SI seconds from the pose model epoch.

        Returns:
            OpticalDirections with optical unit directions towards the scene and a
            validity mask, in input order.
        """
        ...

    def directions_to_pixels(
        self, directions_i: FloatDenseMatrix[np.float64], times_s: Float64Vector
    ) -> DetectorCoordinates:
        """Map optical-frame unit directions to continuous detector coordinates.

        Args:
            directions_i: Float64 (N, 3) optical-frame unit directions in (x, y, z) order,
                pointing from the instrument towards the scene.
            times_s: Float64 (N,) exposure times in elapsed SI seconds from the pose model epoch.

        Returns:
            DetectorCoordinates with continuous (row, column) coordinates and a
            validity mask, in input order.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class DetectorLocations:
    """Detector coordinates of visible ground points and their status.

    Construction retains both arrays without copying or changing their writeability.

    Attributes:
        pixels_rc: Float64 (..., 2) continuous (row, column) in detector pixels, with
            (0, 0) at the centre of the first pixel. Both are NaN outside `GeolocationStatus.OK`.
        status: Int8 `GeolocationStatus` codes of shape (...), one per coordinate pair.
    """

    pixels_rc: NDArray[np.float64]
    status: NDArray[np.int8]


def detector_to_ground(
    pixels_rc: NDArray[np.float64] | NDArray[np.float32],
    times_s: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
    *,
    pose_model: OpticalPoseModel,
    detector: DetectorProjection,
    surface: TerrainSurface | Literal["ellipsoid"],
) -> GroundLocations:
    """Locate first ground intercepts for detector coordinates at supplied exposure times.

    Args:
        pixels_rc: Finite continuous (row, column) coordinates, shape (..., 2).
        times_s: Exposure times in elapsed SI seconds from `pose_model.validity.epoch`,
            broadcast to the pixel leading axes.
        pose_model: Optical origins and axes in ITRF.
        detector: Detector ray mapping called once on flattened (row, column) coordinates
            if nonempty.
        surface: Prepared TerrainSurface or "ellipsoid" for zero ellipsoidal height.

    Returns:
        GroundLocations in input order. Status is `OK` for an intercept, `OUT_OF_FIELD`
        for an unsupported pixel, `MISS` for a clear ray, or `INDETERMINATE` when the
        intercept cannot be resolved. A DEM intercept is the midpoint of a ray bracket
        of width at most 1 cm.

    Raises:
        ValueError: Invalid input, broadcast shape, or detector mapping or pose output.
        RuntimeError: Native frame evaluation or required Earth orientation fails.
        Callback exceptions propagate unchanged.
    """
    _require_surface(surface)
    pixels = np.asarray(pixels_rc, dtype=np.float64)
    if pixels.ndim == 0 or pixels.shape[-1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("pixels must be finite with shape (..., 2)")
    shape = pixels.shape[:-1]
    times = np.broadcast_to(np.asarray(times_s, dtype=np.float64), shape).reshape(-1)
    validate_times(times, pose_model.validity)
    status = np.full(times.size, GeolocationStatus.OUT_OF_FIELD, dtype=np.int8)
    ground = np.full((times.size, 3), np.nan, dtype=np.float64)
    if times.size:
        projected = detector.pixels_to_directions(pixels.reshape(-1, 2).copy(), times.copy())
        valid = projected.valid
        rays = _valid_projection_values(valid, projected.directions_i, times.size, 3)
        if rays.size:
            located = rays_to_ground(rays, times[valid], pose_model=pose_model, surface=surface)
            status[valid], ground[valid] = located.status, located.ground_llh
    return GroundLocations(ground.reshape((*shape, 3)), status.reshape(shape))


def ground_to_detector(
    latitude_rad: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
    longitude_rad: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
    times_s: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
    *,
    pose_model: OpticalPoseModel,
    detector: DetectorProjection,
    surface: TerrainSurface | Literal["ellipsoid"],
) -> DetectorLocations:
    """Project ground points onto a detector and test visibility at the supplied times.

    Args:
        latitude_rad: Finite WGS84 latitude in radians, within [-pi/2, pi/2].
        longitude_rad: Finite WGS84 longitude in radians, periodic with period 2 pi.
        times_s: Elapsed SI seconds from pose_model.validity.epoch. Angles and times must broadcast.
        pose_model: Optical origins and axes in ITRF.
        detector: Detector ray mapping called at most once, on optical directions to targets
            with a known height and a finite nonzero range.
        surface: Prepared TerrainSurface or "ellipsoid" for zero target height.
            Use the same surface for both mappings.

    Returns:
        DetectorLocations on the broadcast axes. Status is `OK` for a visible, supported
        target, `OUT_OF_FIELD` for an unsupported direction, `OCCLUDED` when a nearer
        intercept blocks the view, or `INDETERMINATE` when height, direction or visibility
        cannot be established.

    Raises:
        ValueError: Invalid input, broadcast shape, or detector mapping or pose output.
        RuntimeError: Native frame evaluation or required Earth orientation fails.
        Callback exceptions propagate unchanged.
    """
    _require_surface(surface)
    lat, lon, times = np.broadcast_arrays(
        np.asarray(latitude_rad, dtype=np.float64),
        np.asarray(longitude_rad, dtype=np.float64),
        np.asarray(times_s, dtype=np.float64),
    )
    shape = times.shape
    lat, lon, times = lat.reshape(-1), lon.reshape(-1), times.reshape(-1)
    validate_times(times, pose_model.validity)
    known, targets = _prepare_targets(surface, lat, lon)
    status = np.full(times.size, GeolocationStatus.INDETERMINATE, dtype=np.int8)
    pixels = np.full((times.size, 2), np.nan, dtype=np.float64)
    if known.size:
        status[known], pixels[known] = _project_targets(
            pose_model, detector, surface, targets, times[known]
        )
    return DetectorLocations(pixels.reshape((*shape, 2)), status.reshape(shape))


def field_visibility(
    latitude_rad: float,
    longitude_rad: float,
    times_s: Float64Vector,
    *,
    fields: tuple[tuple[float, float, float, float], ...],
    pose_model: OpticalPoseModel,
    surface: TerrainSurface | Literal["ellipsoid"],
) -> NDArray[np.int8]:
    """Test a ground point against a union of angular rectangles.

    Args:
        latitude_rad: WGS84 latitude in radians.
        longitude_rad: WGS84 longitude in radians.
        times_s: Borrowed (N,) elapsed SI seconds at the pose epoch.
        fields: Half-open bounds (x0,x1,y0,y1) in optical x/z and y/z, z > 0.
        pose_model: Optical origins and axes in ITRF.
        surface: Target height and intervening terrain, or the zero-height ellipsoid.
    Returns:
        New (N,) GeolocationStatus codes. OK means inside a field and visible.
    Raises:
        ValueError: Invalid coordinates, times or field bounds.
    """
    _require_surface(surface)
    validate_times(times_s, pose_model.validity)
    lat = np.array([latitude_rad], dtype=np.float64)
    lon = np.array([longitude_rad], dtype=np.float64)
    known, point = _prepare_targets(surface, lat, lon)
    status = np.full(times_s.size, GeolocationStatus.INDETERMINATE, dtype=np.int8)
    if not fields:
        status.fill(GeolocationStatus.OUT_OF_FIELD)
    if not known.size or not fields or not times_s.size:
        return status
    targets = np.broadcast_to(point, (times_s.size, 3))
    origins, distance, candidate, direction, optical = _directions(pose_model, targets, times_s)
    x, y, z = optical.T
    valid = np.zeros(len(candidate), dtype=np.bool_)
    for a, b, c, d in fields:
        if not (a < b and c < d and np.isfinite((a, b, c, d)).all()):
            raise ValueError("require ordered finite field bounds")
        valid |= (z > 0) & (x >= a * z) & (x < b * z) & (y >= c * z) & (y < d * z)
    status[candidate[~valid]] = GeolocationStatus.OUT_OF_FIELD
    indices = candidate[valid]
    if indices.size:
        status[indices] = _visibility(
            surface, origins[indices], direction[valid], distance[indices], targets[indices]
        )
    return status


def _prepare_targets(
    surface: TerrainSurface | Literal["ellipsoid"],
    lat: NDArray[np.float64],
    lon: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    validate_coordinates(lat, lon)
    heights = (
        surface_heights(surface, lat, lon)
        if isinstance(surface, TerrainSurface)
        else np.zeros_like(lat)
    )
    known = np.flatnonzero(np.isfinite(heights))
    return known, to_geocentric(lat[known], lon[known], heights[known])


def _project_targets(
    pose_model: OpticalPoseModel,
    detector: DetectorProjection,
    surface: TerrainSurface | Literal["ellipsoid"],
    targets: NDArray[np.float64],
    times: NDArray[np.float64],
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    origins, distance, candidate, direction, optical = _directions(pose_model, targets, times)
    status = np.full(times.size, GeolocationStatus.INDETERMINATE, dtype=np.int8)
    pixels = np.full((times.size, 2), np.nan, dtype=np.float64)
    if not candidate.size:
        return status, pixels
    projected = detector.directions_to_pixels(optical, times[candidate])
    valid = projected.valid
    coordinates = _valid_projection_values(valid, projected.pixels_rc, candidate.size, 2)
    status[candidate[~valid]] = GeolocationStatus.OUT_OF_FIELD
    indices = candidate[valid]
    if indices.size:
        visible = _visibility(
            surface, origins[indices], direction[valid], distance[indices], targets[indices]
        )
        status[indices] = visible
        ok = visible == GeolocationStatus.OK
        pixels[indices[ok]] = coordinates[ok]
    return status, pixels


def _valid_projection_values(
    valid: NDArray[np.bool_], values: NDArray[np.float64], count: int, components: int
) -> NDArray[np.float64]:
    if valid.dtype != np.bool_ or valid.shape != (count,):
        raise ValueError("detector mapping must return a Boolean mask of shape (N,)")
    if values.shape != (count, components):
        raise ValueError("detector mapping values must have shape (N, components)")
    selected = np.asarray(values[valid], dtype=np.float64)
    if not np.isfinite(selected).all():
        raise ValueError("valid detector mapping values must be finite")
    return selected


def _directions(pose_model, targets, times):
    origins, rotations = _optical_poses(pose_model, times)
    displacement = targets - origins
    distance = np.linalg.norm(displacement, axis=-1)
    candidate = np.flatnonzero(np.isfinite(distance) & (distance > 0))
    direction = displacement[candidate] / distance[candidate, None]
    optical = _unit_vectors(np.einsum("nji,nj->ni", rotations[candidate], direction))
    return origins, distance, candidate, direction, optical
