"""Prepare direct solar reflection over a local terrain and layered atmosphere."""

from copy import deepcopy
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.radiometry import (
    PupilTimeBreaks,
    RadianceSegment,
    RadianceStatus,
    TabulatedRadianceSpectrum,
)
from orsia_geometry.geolocation.paths import (
    TerrainPathStatus,
    flat_reflection_paths,
    terrain_reflection_paths,
)
from orsia_radiative.paths import direct_surface_radiance

from .direct import _quadrature, _slant_depths
from .radiance import _sample_nm, _scaled_irradiance, _validate_query
from .surface import ReconstructedSurface, SyntheticSurface

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import FloatVector
    from orsia_foundations.pose import Vector3
    from orsia_foundations.precision import Float, FloatArray
    from orsia_foundations.radiometry import PupilRay
    from orsia_foundations.time import TimeInterval
    from orsia_geometry.geolocation.paths import LocalSceneFrame, LocalTerrain
    from orsia_radiative.column import AtmosphericOptics
    from orsia_radiative.irradiance import SolarIrradianceSpectrum
    from orsia_radiative.radiance import SpectralRadiance

    from .direct import ExtinctionAt
    from .surface import ReflectanceMap


@dataclass(frozen=True, eq=False)
class LayeredExtinction[P: Float]:
    """Prepare a horizontally uniform background plus a local extinction field.

    Attributes:
        interfaces_m: Increasing local heights from bottom to top in metres.
        optics: Vertical depths on these layers and a vacuum nm grid. Preparation
            snapshots the grid and total extinction per metre. The supplied optics
            are not retained.
        excess: Optional stable in-memory model of additional extinction in m-1,
            at local xyz points and elapsed seconds. It supplies explicit zeros
            outside a known perturbation or a status where information is missing.
        grid: Independent calculation grid with read-only arrays.

    The background is constant within each layer. Dual depths are not supported.
    Invalid interfaces, depths or spectral coordinates raise ValueError.
    """

    interfaces_m: FloatVector
    grid: SpectralGrid[P]
    excess: ExtinctionAt[P] | None
    _background: FloatArray[P]

    def __init__(
        self,
        interfaces_m: FloatVector,
        optics: AtmosphericOptics[P],
        *,
        excess: ExtinctionAt[P] | None = None,
    ) -> None:
        grid = optics.grid
        if grid.coordinate != SpectralCoordinate.WAVELENGTH_NM:
            raise ValueError("prepared reflection requires a vacuum nm grid")
        require_float_dtype(interfaces_m.dtype)
        heights = interfaces_m.copy()
        if heights.ndim != 1 or not np.isfinite(heights).all() or not (np.diff(heights) > 0).all():
            raise ValueError("layer interfaces must be finite and increasing")
        depth = optics.absorption_depth
        if not isinstance(depth, np.ndarray) or depth.shape[0] + 1 != heights.size:
            raise ValueError("expected one ordinary absorption depth per layer and wavelength")
        total = depth.copy()
        for component in (
            optics.rayleigh_depth,
            None if optics.aerosol is None else optics.aerosol.extinction_depth,
        ):
            if component is not None:
                if not isinstance(component, np.ndarray):
                    raise ValueError("expected ordinary scattering and aerosol depths")
                total += component
        total /= np.diff(heights.astype(np.float64))[:, None]
        if not np.isfinite(total).all():
            raise ValueError("layer extinction must be representable in grid precision")
        sampled = SpectralGrid(
            grid.coordinate, grid.points, breaks=grid.breaks, coverage=grid.coverage
        )
        for array in (sampled.points, sampled.integration_weights, heights, total):
            array.flags.writeable = False
        object.__setattr__(self, "grid", sampled)
        object.__setattr__(self, "interfaces_m", heights)
        object.__setattr__(self, "_background", total)
        object.__setattr__(self, "excess", excess)

    def _extinction(
        self,
        points: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        t_s: float,
        grid: SpectralGrid[P],
    ) -> FloatArray[P] | RadianceStatus:
        # Geometry splits paths at all interfaces and quadrature nodes lie inside segments.
        layer = np.searchsorted(self.interfaces_m[1:-1], points[:, 2], side="right")
        values = self._background[layer]
        if self.excess is not None:
            extra = self.excess(points, t_s, grid)
            if isinstance(extra, RadianceStatus):
                return extra
            if extra.shape != values.shape or extra.dtype != values.dtype or np.any(extra < 0):
                raise ValueError("excess must be nonnegative and aligned with location and grid")
            values += extra
        return values


@dataclass(frozen=True, eq=False)
class Illumination[P: Float]:
    """A parallel solar beam held fixed over the scene interval.

    Attributes:
        direction: Local float64 unit vector from the ground to the Sun, copied.
        distance_m: Actual distance to the Sun in m.
        spectrum: Read-only snapshot of the beam-normal table in W m-2 nm-1.
        reference_m: Distance in m at which the table applies.
    """

    direction: Vector3
    distance_m: float
    spectrum: SolarIrradianceSpectrum[P]
    reference_m: float

    def __post_init__(self) -> None:
        direction = self.direction.copy()
        if (
            direction.dtype != np.float64
            or direction.shape != (3,)
            or not np.isclose(np.linalg.norm(direction), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("expected a local float64 unit solar direction")
        direction.flags.writeable = False
        object.__setattr__(self, "direction", direction)
        spectrum = deepcopy(self.spectrum)
        for array in (
            spectrum.wavelengths_nm,
            spectrum.irradiance_per_nm,
            spectrum.uncertainty_per_nm,
            spectrum.bandwidth_nm,
        ):
            if array is not None:
                array.flags.writeable = False
        object.__setattr__(self, "spectrum", spectrum)


@dataclass(frozen=True, eq=False)
class PreparedSolarScene[P: Float]:
    """Bind stable physical fields for repeated requests by multiple instruments.

    Attributes:
        frame: Common Cartesian scene frame in metres.
        validity: Closed interval relative to a UTC epoch, in SI seconds.
        atmosphere: Prepared layer properties and optional perturbation.
        surface: Stable physical reflection model, evaluated on the atmospheric grid.
        sun: Fixed illumination. Preparation snapshots the scaled irradiance.
        samples_per_segment: Positive number of Gauss nodes per smooth segment.
        terrain: Optional local relief in the frame's vertical datum. Without it
            the first atmospheric interface is the reflecting plane.
        time_breaks: Exposure subdivision times at the limits of validity.

    Incompatible frames, support, terrain or sampling raise ValueError. Application
    callbacks must use this frame and epoch and must not perform I/O during evaluation.
    """

    frame: LocalSceneFrame
    validity: TimeInterval
    atmosphere: LayeredExtinction[P]
    surface: ReflectanceMap
    sun: Illumination[P]
    samples_per_segment: int
    terrain: LocalTerrain | None = None
    time_breaks: PupilTimeBreaks = field(init=False)
    _radiance: Callable[
        [PupilRay, float], SpectralRadiance[P] | Literal["zero"] | RadianceStatus
    ] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        surface = self.surface
        if (
            isinstance(surface, (SyntheticSurface, ReconstructedSurface))
            and surface.validity is not None
            and not surface.validity.contains(self.validity)
        ):
            raise ValueError("surface validity must cover the scene interval")
        if isinstance(surface, ReconstructedSurface) and not (
            np.array_equal(surface.frame.origin_itrf_m, self.frame.origin_itrf_m)
            and np.array_equal(surface.frame.local_to_itrf, self.frame.local_to_itrf)
        ):
            raise ValueError("surface and solar paths must share a local frame")
        heights = self.atmosphere.interfaces_m
        if self.terrain is not None and (
            np.any(self.terrain.height_m < heights[0]) or heights[-1] <= self.terrain.ceiling_m
        ):
            raise ValueError("atmospheric interfaces must enclose the terrain and its ceiling")
        grid = self.atmosphere.grid
        irradiance = _scaled_irradiance(
            self.sun.spectrum, grid, self.sun.reference_m, self.sun.distance_m
        )
        if irradiance is None or not np.isfinite(irradiance).all():
            raise ValueError("solar irradiance must cover the calculation grid")
        quadrature = _quadrature(self.samples_per_segment)
        limits = tuple(sorted({self.validity.start_s, self.validity.stop_s}))
        breaks = PupilTimeBreaks(self.validity.epoch, limits)
        object.__setattr__(self, "time_breaks", breaks)

        validity, frame, terrain = self.validity, self.frame, self.terrain
        direction, extinction = self.sun.direction, self.atmosphere._extinction

        def evaluate(
            ray: PupilRay, t_s: float
        ) -> SpectralRadiance[P] | Literal["zero"] | RadianceStatus:
            if not validity.contains_time(t_s):
                return RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
            if terrain is None:
                paths = flat_reflection_paths(ray, frame, direction, heights)
            else:
                paths = terrain_reflection_paths(ray, frame, direction, heights, terrain)
            if paths is None or isinstance(paths, TerrainPathStatus):
                if paths is TerrainPathStatus.UNKNOWN_SURFACE:
                    return RadianceStatus.MISSING_SURFACE
                if paths is TerrainPathStatus.UNKNOWN_ILLUMINATION:
                    return RadianceStatus.UNKNOWN_ILLUMINATION
                return "zero"
            reflectance = surface.reflectance(paths.sun_vertices_m[0], t_s, paths, grid.points)
            if isinstance(reflectance, RadianceStatus):
                return reflectance
            depths = _slant_depths(paths, grid, t_s, extinction, *quadrature)
            if isinstance(depths, RadianceStatus):
                return depths
            return direct_surface_radiance(
                grid,
                solar_optical_depth=depths.sun,
                viewing_optical_depth=depths.view,
                reflectance=reflectance,
                irradiance=irradiance,
                incidence_cosine=paths.incidence_cosine,
            )

        object.__setattr__(self, "_radiance", evaluate)

    def tabulated_spectrum(
        self, ray: PupilRay, t_s: float
    ) -> TabulatedRadianceSpectrum | Literal["zero"] | RadianceStatus:
        """Compute the native spectrum for a pupil ray at elapsed time `t_s` in seconds.

        Returns:
            Read-only segments on the atmosphere grid in nm and W m-2 sr-1 nm-1,
            a known zero contribution or the reason the spectrum is unavailable.
        Raises:
            ValueError: The time is nonfinite or the physical inputs are invalid.
        """
        if not np.isfinite(t_s):
            raise ValueError("elapsed scene time must be finite")
        result = self._radiance(ray, t_s)
        if isinstance(result, (RadianceStatus, str)):
            return result
        grid, density = result.grid, result.density
        assert isinstance(density, np.ndarray)
        segments = tuple(
            RadianceSegment(grid.points[a:b], density[a:b])
            for a, b in pairwise((0, *grid.breaks, grid.points.size))
        )
        return TabulatedRadianceSpectrum(grid.coordinate, segments)

    def spectrum(
        self, ray: PupilRay, t_s: float, lambda_nm: FloatVector
    ) -> FloatVector | RadianceStatus:
        """Evaluate a pupil ray at elapsed seconds and positive vacuum wavelengths in nm.

        Returns:
            Direct spectral radiance in W m-2 sr-1 nm-1 in query order (including
            repeats) or one availability status. A shadow zeros only this term.
        """
        _validate_query(t_s, lambda_nm)
        result = self._radiance(ray, t_s)
        if isinstance(result, RadianceStatus):
            return result
        if isinstance(result, str):
            return np.zeros(lambda_nm.shape, dtype=self.atmosphere.grid.points.dtype)
        return _sample_nm(result, lambda_nm)
