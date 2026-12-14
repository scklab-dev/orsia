"""Define the WGS84 reference ellipsoid and intersect rays with its surface.

The defining semimajor axis and inverse flattening follow NGA's WGS 84
Defining Parameters table: https://earth-info.nga.mil/index.php?action=wgs84&dir=wgs84
GeographicLib's Constants::WGS84_a and Constants::WGS84_f independently
implement these values: https://github.com/geographiclib/geographiclib/blob/main/include/GeographicLib/Constants.hpp
The remaining values derive from those definitions. Lengths are metres;
flattening and inverse flattening are dimensionless. The immutable semiaxes
tuple follows ITRF Cartesian x, y, z order, with z along the polar axis.
This reference surface has ellipsoidal height zero and excludes terrain.
"""

from typing import Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "WGS84_FLATTENING",
    "WGS84_INVERSE_FLATTENING",
    "WGS84_SEMIAXES_M",
    "WGS84_SEMIMAJOR_AXIS_M",
    "WGS84_SEMIMINOR_AXIS_M",
    "intersect_ellipsoid",
]

WGS84_SEMIMAJOR_AXIS_M: Final = np.float64(6378137.0)
WGS84_INVERSE_FLATTENING: Final = np.float64(298.257223563)
WGS84_FLATTENING: Final = 1 / WGS84_INVERSE_FLATTENING
WGS84_SEMIMINOR_AXIS_M: Final = WGS84_SEMIMAJOR_AXIS_M * (1 - WGS84_FLATTENING)
WGS84_SEMIAXES_M: Final[tuple[np.float64, np.float64, np.float64]] = (
    WGS84_SEMIMAJOR_AXIS_M,
    WGS84_SEMIMAJOR_AXIS_M,
    WGS84_SEMIMINOR_AXIS_M,
)


def intersect_ellipsoid(
    origins_m: NDArray[np.float64],
    directions: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Find forward intersections with WGS84 at ellipsoidal height zero.

    Args:
        origins_m: Finite (...,3) Earth-centred ITRF x/y/z origins in metres.
        directions: Matching unit (...,3) ITRF directions toward the scene.

    Returns:
        Owned writable Boolean hit mask (...) and float64 ITRF points (...,3)
        in metres. The nearest nonnegative distance is selected; surface origins
        hit at zero and inside origins use the forward exit. Misses have NaN
        coordinates. Tangencies hit when the float64 discriminant is nonnegative;
        no horizon snapping is applied. Inputs remain unchanged. The fixed
        reference ellipsoid excludes terrain and atmospheric ray bending.

    Raises:
        ValueError: Ray shapes, finite values or unit directions are invalid.
    """
    axes = np.asarray(WGS84_SEMIAXES_M, dtype=np.float64)
    _validate_rays(origins_m, directions)
    origin = origins_m / axes
    direction = directions / axes
    a = np.sum(direction**2, axis=-1)
    b = np.sum(origin * direction, axis=-1)
    c = np.sum(origin**2, axis=-1) - 1
    return _quadratic_hits(origins_m, directions, a, b, c)


def _validate_rays(origins: NDArray[np.float64], directions: NDArray[np.float64]) -> None:
    """Require finite matching ray arrays with unit directions.

    Raises:
        ValueError: The ray arrays do not satisfy the contract.
    """
    if (
        origins.ndim < 1
        or origins.shape[-1] != 3
        or directions.shape != origins.shape
        or not np.isfinite(origins).all()
        or not np.isfinite(directions).all()
        or not np.allclose(np.linalg.norm(directions, axis=-1), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("rays need matching finite (...,3) origins and unit directions")


def _quadratic_hits(
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    discriminant = b**2 - a * c
    root = np.sqrt(np.maximum(discriminant, 0))
    q = -b - np.copysign(root, b)
    first = q / a
    second = np.divide(c, q, out=np.zeros_like(c), where=q != 0)
    near, far = np.minimum(first, second), np.maximum(first, second)
    distance = np.where(near >= 0, near, far)
    hit = (discriminant >= 0) & (distance >= 0)
    points = np.where(hit[..., None], origins + distance[..., None] * directions, np.nan)
    return np.array(hit, copy=True), points
