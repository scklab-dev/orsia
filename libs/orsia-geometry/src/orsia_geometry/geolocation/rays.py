"""Trace first ground contacts of dated optical-frame rays."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.time import validate_times
from orsia_geometry.earth.ellipsoid import WGS84_SEMIAXES_M, intersect_ellipsoid
from orsia_geometry.earth.geodetic import from_geocentric
from orsia_geometry.earth.terrain import (
    CONTACT_TOLERANCE_M,
    TerrainContactStatus,
    TerrainSurface,
    terrain_contacts,
)
from orsia_geometry.geolocation.pose import _optical_poses
from orsia_geometry.geolocation.status import GeolocationStatus

if TYPE_CHECKING:
    from orsia_foundations.radiometry import PupilRay
    from orsia_geometry.geolocation.pose import OpticalPoseModel


@dataclass(frozen=True, slots=True, eq=False)
class GroundLocations:
    """First ground contacts and their status on the input sample axes.

    Construction retains both arrays without copying or changing their writeability.

    Attributes:
        ground_llh: Float64 (..., 3) WGS84 latitude and longitude in radians and
            ellipsoidal height in metres. All three are NaN outside `GeolocationStatus.OK`.
        status: Int8 `GeolocationStatus` codes of shape (...), one per coordinate triple.
    """

    ground_llh: NDArray[np.float64]
    status: NDArray[np.int8]


def rays_to_ground(
    directions_i: NDArray[np.float64],
    times_s: float | np.float64 | NDArray[np.float64],
    *,
    pose_model: OpticalPoseModel,
    surface: TerrainSurface | Literal["ellipsoid"],
) -> GroundLocations:
    """Locate the first contact of each dated optical ray with the selected surface.

    Args:
        directions_i: Finite float64 unit directions (..., 3) in optical (x, y, z)
            axes, pointing from the optical origin towards the scene.
        times_s: Elapsed SI seconds from pose_model.validity.epoch, broadcast to the leading
            ray axes. The closed interval pose_model.validity includes both endpoints.
        pose_model: Optical origins and axes in ITRF in the common UTC epoch.
        surface: Prepared TerrainSurface or "ellipsoid" for zero ellipsoidal height.

    Returns:
        GroundLocations in input order. Status is `OK` for a first contact, `MISS`
        for established absence of a contact, or `INDETERMINATE` when the contact
        cannot be resolved.
        A terrain hit is the midpoint of a range bracket at most 1 cm wide along
        the ray. Missing terrain does not trigger a fallback to the ellipsoid.
    Raises:
        ValueError: Invalid directions, broadcast shape, time, surface or pose output.
        RuntimeError: Native frame evaluation or required Earth orientation fails.
    """
    _require_surface(surface)
    if directions_i.dtype != np.float64 or directions_i.ndim == 0 or directions_i.shape[-1] != 3:
        raise ValueError("optical directions must be float64 with shape (..., 3)")
    shape = directions_i.shape[:-1]
    rays = directions_i.reshape(-1, 3)
    if not np.allclose(np.linalg.norm(rays, axis=-1), 1, atol=1e-10, rtol=0):
        raise ValueError("rays must be finite optical unit directions")
    times = np.broadcast_to(np.asarray(times_s, dtype=np.float64), shape).reshape(-1)
    validate_times(times, pose_model.validity)
    if not times.size:
        return GroundLocations(
            np.empty((*shape, 3), dtype=np.float64), np.empty(shape, dtype=np.int8)
        )
    origins, rotations = _optical_poses(pose_model, times)
    directions = _unit_vectors(np.einsum("nij,nj->ni", rotations, rays))
    status, ground = _ground_intercepts(surface, origins, directions)
    return GroundLocations(ground.reshape((*shape, 3)), status.reshape(shape))


def pupil_ground_contact(
    ray: PupilRay, *, surface: TerrainSurface | Literal["ellipsoid"]
) -> GroundLocations:
    """Locate the first ground contact of a pupil ray already expressed in ITRF.

    `surface` selects a prepared terrain model or the WGS84 ellipsoid at zero height.

    Returns:
        A WGS84 coordinate triple and scalar status in `GroundLocations`. A miss
        or indeterminate contact has NaN coordinates. Terrain uses the same range
        bracket as `rays_to_ground` and does not fall back to the ellipsoid.
    Raises:
        ValueError: The surface representation is invalid.
    """
    _require_surface(surface)
    status, ground = _ground_intercepts(surface, ray.origin_m[None, :], ray.unit_direction[None, :])
    return GroundLocations(ground[0], status.reshape(()))


def _unit_vectors(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _ground_intercepts(
    surface: TerrainSurface | Literal["ellipsoid"],
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    if not isinstance(surface, TerrainSurface):
        hit, points = intersect_ellipsoid(origins, directions)
        status = np.where(hit, np.int8(GeolocationStatus.OK), np.int8(GeolocationStatus.MISS))
        ground = np.full_like(points, np.nan)
        ground[hit] = from_geocentric(points[hit])
        ground[hit, 2] = 0
        return status, ground
    contact, brackets = terrain_contacts(surface, origins, directions)
    hit = contact == TerrainContactStatus.OK
    status = np.full(contact.shape, GeolocationStatus.INDETERMINATE, dtype=np.int8)
    status[contact == TerrainContactStatus.MISS] = GeolocationStatus.MISS
    status[hit] = GeolocationStatus.OK
    ranges = brackets[hit].mean(axis=1)
    ground = np.full_like(origins, np.nan)
    ground[hit] = from_geocentric(origins[hit] + ranges[:, None] * directions[hit])
    return status, ground


def _visibility(
    surface: TerrainSurface | Literal["ellipsoid"],
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    distances: NDArray[np.float64],
    targets: NDArray[np.float64],
) -> NDArray[np.int8]:
    if not isinstance(surface, TerrainSurface):
        return _ellipsoid_visibility(origins, directions, targets)
    _, brackets = terrain_contacts(surface, origins, directions, targets=distances)
    return np.where(
        distances - brackets[:, 1] > CONTACT_TOLERANCE_M,
        np.int8(GeolocationStatus.OCCLUDED),
        np.where(
            distances - brackets[:, 0] <= CONTACT_TOLERANCE_M,
            np.int8(GeolocationStatus.OK),
            np.int8(GeolocationStatus.INDETERMINATE),
        ),
    )


def _ellipsoid_visibility(
    origins: NDArray[np.float64], directions: NDArray[np.float64], targets: NDArray[np.float64]
) -> NDArray[np.int8]:
    axes = np.asarray(WGS84_SEMIAXES_M, dtype=np.float64)
    # A supporting plane at the ellipsoid target separates near and far sides.
    incidence = np.sum(directions * (targets / axes**2), axis=-1) * axes[0]
    outside = np.linalg.norm(origins / axes, axis=-1) > 1
    undefined = ~outside | (np.abs(incidence) <= np.float64(1e-12))
    return np.where(
        undefined,
        np.int8(GeolocationStatus.INDETERMINATE),
        np.where(incidence < 0, np.int8(GeolocationStatus.OK), np.int8(GeolocationStatus.OCCLUDED)),
    )


def _require_surface(surface: TerrainSurface | Literal["ellipsoid"]) -> None:
    if not isinstance(surface, TerrainSurface) and not (
        isinstance(surface, str) and surface == "ellipsoid"
    ):
        raise ValueError('surface must be a TerrainSurface or "ellipsoid"')
