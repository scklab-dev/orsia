"""Convert between WGS84 geodetic coordinates and compatible terrestrial axes.

The conversions use the ellipsoid geometry of EPSG method 9602. Heights are
measured along the ellipsoid normal. These operations do not change datum.
"""

import numpy as np
from numpy.typing import NDArray

from orsia_geometry.earth.ellipsoid import WGS84_FLATTENING, WGS84_SEMIMAJOR_AXIS_M

__all__ = ["to_geocentric", "from_geocentric"]

_E2 = WGS84_FLATTENING * (2 - WGS84_FLATTENING)
_LATITUDE_TOLERANCE_RAD = np.float64(2e-16)


def to_geocentric(
    latitude: np.float32 | np.float64 | NDArray[np.float32] | NDArray[np.float64],
    longitude: np.float32 | np.float64 | NDArray[np.float32] | NDArray[np.float64],
    height: np.float32 | np.float64 | NDArray[np.float32] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert geodetic coordinates to compatible terrestrial Cartesian coordinates.

    Args:
        latitude: Geodetic latitude in radians, within [-pi/2, pi/2].
        longitude: Longitude in radians.
        height: Ellipsoidal height in metres.

    Returns:
        ITRF-compatible x/y/z metres in float64. The shape is the broadcast shape
        of the three inputs followed by a final axis of length 3.

    Raises:
        ValueError: The input shapes do not broadcast together.
    """
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    h = np.asarray(height, dtype=np.float64)
    s = np.sin(lat)
    normal_radius = WGS84_SEMIMAJOR_AXIS_M / np.sqrt(1 - _E2 * s**2)
    p = (normal_radius + h) * np.cos(lat)
    x, y, z = p * np.cos(lon), p * np.sin(lon), (normal_radius * (1 - _E2) + h) * s
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def from_geocentric(xyz: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert compatible terrestrial Cartesian coordinates to geodetic coordinates.

    Args:
        xyz: Compatible terrestrial x/y/z in metres, shape (..., 3). Each point
            must be finite, with radius from 6 million to 1 billion metres.

    Returns:
        An array of the same shape in float64, with latitude and longitude in
        radians and ellipsoidal height in metres on the last axis.

    Raises:
        ValueError: The input does not have a final axis of length 3.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim == 0 or xyz.shape[-1] != 3:
        raise ValueError("Cartesian coordinates must have shape (..., 3)")
    single = xyz.ndim == 1
    x, y, z = xyz if single else np.moveaxis(xyz, -1, 0)
    p = np.hypot(x, y)
    latitude = np.arctan2(z, p * (1 - _E2))
    for _ in range(10):
        s = np.sin(latitude)
        prime_vertical = WGS84_SEMIMAJOR_AXIS_M / np.sqrt(1 - _E2 * s**2)
        update = np.arctan2(z + _E2 * prime_vertical * s, p)
        converged = np.abs(update - latitude) <= _LATITUDE_TOLERANCE_RAD
        latitude = update
        if converged if single else np.all(converged):
            break
    s = np.sin(latitude)
    height = p * np.cos(latitude) + z * s - WGS84_SEMIMAJOR_AXIS_M * np.sqrt(1 - _E2 * s**2)
    coordinates = (latitude, np.arctan2(y, x), height)
    return np.array(coordinates, dtype=np.float64) if single else np.stack(coordinates, axis=-1)
