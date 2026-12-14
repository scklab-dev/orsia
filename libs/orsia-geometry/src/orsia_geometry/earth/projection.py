"""Project WGS84 ground points onto a local orthographic plane."""

from math import pi

import numpy as np
from numpy.typing import NDArray

from orsia_geometry.earth.geodetic import to_geocentric


def _require_origin(origin_rad: tuple[float, float]) -> None:
    lat, lon = origin_rad
    if not (-pi / 2 < lat < pi / 2 and -pi <= lon < pi):
        raise ValueError("ground origin must be nonpolar with longitude in [-pi, pi)")


def project_orthographic(
    ground: NDArray[np.float64], *, origin_rad: tuple[float, float]
) -> NDArray[np.float64]:
    """Project WGS84 ground points onto the fixed east/north axes.

    Args:
        origin_rad: WGS84 (latitude, longitude) of the nonpolar origin, in radians.
        ground: Finite (..., 3) latitude rad, longitude rad and ellipsoidal height m
            on the origin-facing hemisphere. The map uses the zero-height ellipsoid.

    Returns:
        Float64 (..., 2) east/north metres. Areas on the chart are planar approximations.

    Raises:
        ValueError: Invalid shape, coordinates, or a sample outside the origin-facing hemisphere.
    """
    if ground.ndim == 0 or ground.shape[-1] != 3 or not np.isfinite(ground).all():
        raise ValueError("ground points must be finite with shape (..., 3)")
    lat, lon, _ = np.moveaxis(ground, -1, 0)
    if np.any(np.abs(lat) > pi / 2):
        raise ValueError("ground latitude is outside [-pi/2, pi/2]")
    _require_origin(origin_rad)
    a, b = map(np.float64, origin_rad)
    sa, ca, sb, cb = np.sin(a), np.cos(a), np.sin(b), np.cos(b)
    east = np.array([-sb, cb, 0], dtype=np.float64)
    north = np.array([-sa * cb, -sa * sb, ca], dtype=np.float64)
    # Test the geodetic normals, so the chart also works across the longitude seam.
    if np.any(np.sin(lat) * sa + np.cos(lat) * ca * np.cos(lon - b) <= 0):
        raise ValueError("ground points are outside the origin-facing hemisphere")
    delta = to_geocentric(lat, lon, np.float64(0)) - to_geocentric(a, b, np.float64(0))
    return np.stack((delta @ east, delta @ north), axis=-1)
