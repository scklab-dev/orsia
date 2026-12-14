"""Evaluate direct Lambertian reflection with distinct solar and viewing paths."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.arrays import FloatVector
from orsia_foundations.precision import Float, FloatArray
from orsia_foundations.radiometry import PointwisePupilRadiance, PupilRay, RadianceStatus
from orsia_radiative.irradiance import SolarIrradianceSpectrum, solar_distance_scale
from orsia_radiative.paths import direct_surface_radiance, integrate_path_optical_depth

from .radiance import _PointwiseField, _sample_nm, _scaled_irradiance

if TYPE_CHECKING:
    from orsia_foundations.grid import SpectralGrid
    from orsia_foundations.pose import Vector3
    from orsia_foundations.radiometry import PupilTimeBreaks
    from orsia_geometry.geolocation.paths import SolarPathGeometry


type _LocalPoints = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type PathGeometryAt = Callable[
    [PupilRay, float], SolarPathGeometry | Literal["zero"] | RadianceStatus
]
type ExtinctionAt[P: Float] = Callable[
    [_LocalPoints, float, SpectralGrid[P]], FloatArray[P] | RadianceStatus
]


@dataclass(frozen=True, eq=False)
class DirectSolarSurface[P: Float]:
    """Surface spectrum (dimensionless Lambertian reflectance) and local Sun distance in m."""

    reflectance: FloatArray[P]
    sun_distance_m: float


type DirectSolarSurfaceAt[P: Float] = Callable[
    [Vector3, float, SpectralGrid[P]], DirectSolarSurface[P] | RadianceStatus
]


@dataclass(frozen=True, eq=False)
class SlantOpticalDepths[P: Float]:
    """Separate dimensionless `(point,)` depths on the requested grid."""

    sun: FloatArray[P]
    view: FloatArray[P]


def slant_optical_depths[P: Float](
    geometry: SolarPathGeometry,
    grid: SpectralGrid[P],
    t_s: float,
    extinction_at: ExtinctionAt[P],
    *,
    samples_per_segment: int,
) -> SlantOpticalDepths[P] | RadianceStatus:
    """Integrate extinction independently on the two paths by Gauss quadrature.

    The provider receives local `(x, y, z)` locations in metres at one elapsed SI
    time. It returns a finite nonnegative `(location, point)` coefficient in
    m^-1 (including direct-beam scattering losses) or a status. It must include
    the background even outside the support of a local excess. Split known
    discontinuities in the supplied paths; one sample per constant segment is exact.

    Returns:
        Independent slant depths, or an availability status from the provider.
    """
    return _slant_depths(geometry, grid, t_s, extinction_at, *_quadrature(samples_per_segment))


def solar_direct_radiance[P: Float](
    geometry_at: PathGeometryAt,
    surface_at: DirectSolarSurfaceAt[P],
    extinction_at: ExtinctionAt[P],
    grid: SpectralGrid[P],
    solar_spectrum: SolarIrradianceSpectrum[P],
    *,
    reference_distance_m: float,
    samples_per_segment: int,
    time_breaks: PupilTimeBreaks | None = None,
) -> PointwisePupilRadiance:
    """Bind a scene whose only contribution is solar direct surface reflection.

    Providers share a local frame and epoch. `time_breaks` declares that UTC epoch
    and fixed temporal breaks, if any. The geometry provider resolves the
    first surface impact, normal and visibility; it returns ``"zero"`` for a
    confirmed miss or shadow, not for unestablished geometry. The surface and
    extinction providers are not needed in those known zero cases. The field
    snapshots the irradiance table and delegates each atmospheric integration
    before applying the already-oblique transmissions. No diffuse term is included.

    Returns:
        A field returning W m^-2 sr^-1 nm^-1 at all requested wavelengths, or a status.

    Raises:
        ValueError: Invalid distance, spectral table, or quadrature size.
    """
    nodes, weights = _quadrature(samples_per_segment)
    solar_distance_scale(reference_distance=reference_distance_m, sun_distance=reference_distance_m)
    source = SolarIrradianceSpectrum(
        solar_spectrum.wavelengths_nm, solar_spectrum.irradiance_per_nm
    )
    if source.wavelengths_nm.size < 2:
        raise ValueError("the irradiance table needs at least two wavelengths")

    def evaluate(ray: PupilRay, t_s: float, query: FloatVector) -> FloatVector | RadianceStatus:
        geometry = geometry_at(ray, t_s)
        if isinstance(geometry, RadianceStatus):
            return geometry
        if geometry == "zero":
            return np.zeros(query.shape, dtype=grid.points.dtype)
        surface = surface_at(geometry.sun_vertices_m[0], t_s, grid)
        if isinstance(surface, RadianceStatus):
            return surface
        irradiance = _scaled_irradiance(source, grid, reference_distance_m, surface.sun_distance_m)
        if irradiance is None:
            return RadianceStatus.MISSING_IRRADIANCE
        depths = _slant_depths(geometry, grid, t_s, extinction_at, nodes, weights)
        if isinstance(depths, RadianceStatus):
            return depths
        result = direct_surface_radiance(
            grid,
            solar_optical_depth=depths.sun,
            viewing_optical_depth=depths.view,
            reflectance=surface.reflectance,
            irradiance=irradiance,
            incidence_cosine=geometry.incidence_cosine,
        )
        return _sample_nm(result, query)

    return _PointwiseField(evaluate, time_breaks)


def _quadrature(count: int) -> tuple[FloatArray[np.float64], FloatArray[np.float64]]:
    if type(count) is not int or count < 1:
        raise ValueError("samples_per_segment must be a positive integer")
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (nodes + 1) / 2, weights / 2


def _slant_depths[P: Float](
    geometry: SolarPathGeometry,
    grid: SpectralGrid[P],
    t_s: float,
    extinction_at: ExtinctionAt[P],
    nodes: FloatArray[np.float64],
    weights: FloatArray[np.float64],
) -> SlantOpticalDepths[P] | RadianceStatus:
    sun = _path_depth(geometry.sun_vertices_m, grid, t_s, extinction_at, nodes, weights)
    if isinstance(sun, RadianceStatus):
        return sun
    view = _path_depth(geometry.view_vertices_m, grid, t_s, extinction_at, nodes, weights)
    if isinstance(view, RadianceStatus):
        return view
    return SlantOpticalDepths(sun, view)


def _path_depth[P: Float](
    vertices: _LocalPoints,
    grid: SpectralGrid[P],
    t_s: float,
    extinction_at: ExtinctionAt[P],
    nodes: FloatArray[np.float64],
    weights: FloatArray[np.float64],
) -> FloatArray[P] | RadianceStatus:
    displacements = np.diff(vertices, axis=0)
    locations = (vertices[:-1, None, :] + nodes[None, :, None] * displacements[:, None, :]).reshape(
        -1, 3
    )
    locations.flags.writeable = False
    extinction = extinction_at(locations, t_s, grid)
    if isinstance(extinction, RadianceStatus):
        return extinction
    distances = np.hypot(np.hypot(displacements[:, 0], displacements[:, 1]), displacements[:, 2])
    with np.errstate(over="ignore", under="ignore"):
        lengths = (distances[:, None] * weights).ravel().astype(grid.points.dtype)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("quadrature lengths must remain finite and positive in spectral precision")
    result = integrate_path_optical_depth(grid, lengths, extinction)
    if not isinstance(result, np.ndarray):
        raise ValueError("a pointwise extinction provider must supply ordinary coefficients")
    return result
