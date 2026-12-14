"""Solve the time of a single planar pushbroom scan-plane crossing."""

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from orsia_geometry.geolocation.detector import _prepare_targets, _project_targets
from orsia_geometry.geolocation.pose import _optical_poses
from orsia_geometry.geolocation.rays import _require_surface
from orsia_geometry.geolocation.status import GeolocationStatus

if TYPE_CHECKING:
    from orsia_foundations.precision import Float
    from orsia_foundations.time import TimeInterval
    from orsia_geometry.earth.terrain import TerrainSurface
    from orsia_geometry.geolocation.detector import DetectorProjection
    from orsia_geometry.geolocation.pose import OpticalPoseModel

_TIME_TOL_S = 1e-10
_PLANE_TOL = 1e-10
_ENDPOINT_TOL = 32 * float(np.finfo(np.float64).eps)
_PIXEL_TOL = 1e-7
_MAX_STEPS = 128


@dataclass(frozen=True, slots=True, eq=False)
class ScanPlaneCrossings:
    """Visible crossings of a fixed detector scan plane and their status.

    Construction retains the arrays without copying or changing their writeability.
    Time and pixel coordinates are NaN outside `GeolocationStatus.OK`.

    Attributes:
        times_s: Float64 crossing times of shape S, in elapsed SI seconds from the pose epoch.
        pixels_rc: Float64 continuous detector coordinates of shape S + (2,), in (row, column)
            order and pixel units, with (0, 0) at the centre of the first pixel.
        status: Int8 `GeolocationStatus` codes of shape S, one per target.
    """

    times_s: NDArray[np.float64]
    pixels_rc: NDArray[np.float64]
    status: NDArray[np.int8]


def solve_scan_plane_crossing(
    latitude_rad: NDArray[Float] | float | np.float64,
    longitude_rad: NDArray[Float] | float | np.float64,
    *,
    pose_model: OpticalPoseModel,
    detector: DetectorProjection,
    surface: TerrainSurface | Literal["ellipsoid"],
    scan_interval: TimeInterval,
    detector_row: int,
    scan_plane_normal_i: tuple[float, float, float],
) -> ScanPlaneCrossings:
    """Find when ground targets cross a fixed detector row in a single planar sweep.

    For a fixed column, use `solve_scan_plane_crossing_at_column`.

    Args:
        latitude_rad: Finite WGS84 latitude in [-pi/2, pi/2], in radians.
        longitude_rad: Finite WGS84 longitude in radians, periodic with period 2 pi.
            Broadcast with latitude_rad to the target shape S.
        pose_model: Optical origins and axes in ITRF.
        detector: Projection at the resolved exposure times.
        surface: Prepared TerrainSurface or "ellipsoid" for zero ellipsoidal height.
        scan_interval: Closed interval of positive duration within the pose validity,
            at the same epoch. For each target,
            the signed normalized plane residual must be continuous and strictly
            monotone over this closed interval. The caller guarantees this condition.
        detector_row: Nonnegative index of the fixed physical detector row whose
            rays lie in the declared scan plane throughout the sweep.
        scan_plane_normal_i: Unit normal to that plane in optical (x, y, z) axes.
            Either orientation gives the same crossing.

    Returns:
        ScanPlaneCrossings on the target axes. A visible crossing on the declared
        row is `OK`. `OUT_OF_FIELD` means no crossing in the interval or a rejected
        detector projection; `OCCLUDED` means a nearer surface blocks the view.
        `INDETERMINATE` means unknown height, unresolved crossing or visibility,
        or a projected row more than 1e-7 detector pixels from the declared row.
    Raises:
        ValueError: Invalid inputs or malformed detector or pose outputs.
        TypeError: The detector row is not an integer index.
        RuntimeError: Native frame evaluation or required Earth orientation fails.
    """
    return _solve_scan_plane_crossing(
        latitude_rad,
        longitude_rad,
        pose_model,
        detector,
        surface,
        scan_interval,
        (0, detector_row),
        scan_plane_normal_i,
    )


def solve_scan_plane_crossing_at_column(
    latitude_rad: NDArray[Float] | float | np.float64,
    longitude_rad: NDArray[Float] | float | np.float64,
    *,
    pose_model: OpticalPoseModel,
    detector: DetectorProjection,
    surface: TerrainSurface | Literal["ellipsoid"],
    scan_interval: TimeInterval,
    detector_column: int,
    scan_plane_normal_i: tuple[float, float, float],
) -> ScanPlaneCrossings:
    """Find when ground targets cross a fixed detector column in a single planar sweep.

    Args:
        latitude_rad: Finite WGS84 latitude in [-pi/2, pi/2], in radians.
        longitude_rad: Finite WGS84 longitude in radians, periodic with period 2 pi.
            Broadcast with latitude_rad to the target shape S.
        pose_model: Optical origins and axes in ITRF.
        detector: Projection at the resolved exposure times. For a slit spectrometer,
            bind one wavelength when constructing this projection, before calling the solver.
        surface: Prepared TerrainSurface or "ellipsoid" for zero ellipsoidal height.
        scan_interval: Same epoch, pose validity and single-sweep conditions as
            `solve_scan_plane_crossing`.
        detector_column: Nonnegative index of the fixed physical detector column whose
            rays lie in the declared scan plane for the supplied projection throughout the sweep.
        scan_plane_normal_i: Unit normal to that plane in optical (x, y, z) axes.
            Either orientation gives the same crossing.

    Returns:
        ScanPlaneCrossings with the same statuses as `solve_scan_plane_crossing`,
        but checking column agreement within 1e-7 detector pixels instead of row.
        The continuous detector row is returned without rounding.
    Raises:
        ValueError: Invalid inputs or malformed detector or pose outputs.
        TypeError: The detector column is not an integer index.
        RuntimeError: Native frame evaluation or required Earth orientation fails.
    """
    return _solve_scan_plane_crossing(
        latitude_rad,
        longitude_rad,
        pose_model,
        detector,
        surface,
        scan_interval,
        (1, detector_column),
        scan_plane_normal_i,
    )


def _solve_scan_plane_crossing(
    latitude_rad: NDArray[Float] | float | np.float64,
    longitude_rad: NDArray[Float] | float | np.float64,
    pose_model: OpticalPoseModel,
    detector: DetectorProjection,
    surface: TerrainSurface | Literal["ellipsoid"],
    scan_interval: TimeInterval,
    fixed_rc: tuple[Literal[0, 1], int],
    scan_plane_normal_i: tuple[float, float, float],
) -> ScanPlaneCrossings:
    _require_surface(surface)
    if scan_interval.start_s == scan_interval.stop_s:
        raise ValueError("scan interval must contain two strictly increasing times")
    if not pose_model.validity.contains(scan_interval):
        raise ValueError("scan interval must lie within the pose validity interval")
    bounds = np.array((scan_interval.start_s, scan_interval.stop_s), dtype=np.float64)
    normal = np.asarray(scan_plane_normal_i, dtype=np.float64)
    if normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1, atol=1e-10, rtol=0):
        raise ValueError("scan plane normal must be an optical unit vector")
    axis, coordinate = fixed_rc
    coordinate = index(coordinate)
    if coordinate < 0:
        name = "row" if axis == 0 else "column"
        raise ValueError(f"detector {name} must be nonnegative")

    lat, lon = np.broadcast_arrays(
        np.asarray(latitude_rad, dtype=np.float64), np.asarray(longitude_rad, dtype=np.float64)
    )
    known, targets = _prepare_targets(surface, lat.ravel(), lon.ravel())
    status = np.full(lat.size, GeolocationStatus.INDETERMINATE, dtype=np.int8)
    times = np.full(lat.size, np.nan, dtype=np.float64)
    pixels = np.full((lat.size, 2), np.nan, dtype=np.float64)
    if known.size:
        sweep_status, crossings = _crossing_times(pose_model, targets, bounds, normal)
        status[known] = sweep_status
        located = np.flatnonzero(np.isfinite(crossings))
        if located.size:
            projected_status, rc = _project_targets(
                pose_model, detector, surface, targets[located], crossings[located]
            )
            supported = projected_status == GeolocationStatus.OK
            on_coordinate = np.abs(rc[:, axis] - coordinate) <= _PIXEL_TOL
            projected_status[supported & ~on_coordinate] = GeolocationStatus.INDETERMINATE
            status[known[located]] = projected_status
            ok = supported & on_coordinate
            accepted = known[located[ok]]
            times[accepted], pixels[accepted] = crossings[located[ok]], rc[ok]
    return ScanPlaneCrossings(
        times.reshape(lat.shape), pixels.reshape((*lat.shape, 2)), status.reshape(lat.shape)
    )


def _plane_residual(
    pose_model: OpticalPoseModel,
    targets: NDArray[np.float64],
    times: NDArray[np.float64],
    normal_i: NDArray[np.float64],
) -> NDArray[np.float64]:
    origins, rotations = _optical_poses(pose_model, times)
    normal = rotations @ normal_i
    delta = targets - origins
    length = np.linalg.norm(delta, axis=1)
    residual = np.einsum("ni,ni->n", delta, normal)
    return np.divide(
        residual, length, out=np.full_like(length, np.nan), where=np.isfinite(length) & (length > 0)
    )


def _crossing_times(
    pose_model: OpticalPoseModel,
    targets: NDArray[np.float64],
    bounds: NDArray[np.float64],
    normal: NDArray[np.float64],
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    lo = np.full(len(targets), bounds[0], dtype=np.float64)
    hi = np.full_like(lo, bounds[1])
    f_lo = _plane_residual(pose_model, targets, lo, normal)
    f_hi = _plane_residual(pose_model, targets, hi, normal)
    defined = np.isfinite(f_lo) & np.isfinite(f_hi)
    at_lo, at_hi = np.abs(f_lo) <= _ENDPOINT_TOL, np.abs(f_hi) <= _ENDPOINT_TOL
    interior = defined & ~at_lo & ~at_hi
    bracketed = np.signbit(f_lo) != np.signbit(f_hi)
    status = np.full(lo.shape, GeolocationStatus.INDETERMINATE, dtype=np.int8)
    status[interior & ~bracketed] = GeolocationStatus.OUT_OF_FIELD
    times = np.full_like(lo, np.nan)
    times[defined & at_lo & ~at_hi] = bounds[0]
    times[defined & at_hi & ~at_lo] = bounds[1]
    solve = interior & bracketed
    if np.any(solve):
        times[solve] = _bisect(
            pose_model, targets[solve], normal, lo[solve], hi[solve], f_lo[solve]
        )
    return status, times


def _bisect(
    pose_model: OpticalPoseModel,
    targets: NDArray[np.float64],
    normal: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    lower_residual: NDArray[np.float64],
) -> NDArray[np.float64]:
    times = np.full_like(lower, np.nan)
    negative = np.signbit(lower_residual)
    active = np.arange(lower.size, dtype=np.intp)
    for _ in range(_MAX_STEPS):
        lo, hi = lower[active], upper[active]
        # Halve before adding or subtracting to avoid overflow on wide intervals.
        mid = np.clip(lo * 0.5 + hi * 0.5, lo, hi)
        half_width = hi * 0.5 - lo * 0.5
        residual = _plane_residual(pose_model, targets[active], mid, normal)
        converged = (residual == 0) | (
            (half_width <= _TIME_TOL_S * 0.5) & (np.abs(residual) <= _PLANE_TOL)
        )
        times[active[converged]] = mid[converged]
        advance = ~converged & np.isfinite(residual) & (lo < mid) & (mid < hi)
        same = np.signbit(residual) == negative[active]
        lower[active[advance & same]] = mid[advance & same]
        upper[active[advance & ~same]] = mid[advance & ~same]
        active = active[advance]
        if not active.size:
            break
    return times
