"""Evaluate column fields and their sum at the entrance pupil."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np

from orsia_foundations.arrays import FloatVector
from orsia_foundations.constants import NM_PER_CM
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.precision import Float, FloatArray, require_float_dtype
from orsia_foundations.radiometry import (
    HasPupilTimeBreaks,
    HasRadianceTerms,
    PointwisePupilRadiance,
    PupilRadiance,
    PupilRay,
    PupilTimeBreaks,
    RadianceStatus,
    TabulatedPupilRadiance,
)
from orsia_radiative import solar, thermal
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.irradiance import SolarIrradianceSpectrum, solar_distance_scale
from orsia_radiative.radiance import SpectralRadiance


@dataclass(frozen=True, eq=False)
class SolarSceneColumn[P: Float]:
    """Optics and Lambertian surface at the same ray and time, borrowed for the query.

    Reflectance is dimensionless, on the optics grid, and the Sun distance is in metres.
    Angles use the solver's outward directions and relative azimuth.
    """

    optics: AtmosphericOptics[P]
    angles: solar.SolarAngles
    sun_distance_m: float
    reflectance: FloatArray[P]


@dataclass(frozen=True, eq=False)
class ThermalSceneColumn[P: Float]:
    """Absorbing column and surface at the same ray and time, borrowed for the query.

    Temperatures are in kelvins, with layers ordered as in the optics. Emissivity
    is dimensionless and on the optics grid. The view cosine lies in (0, 1].
    """

    optics: AtmosphericOptics[P]
    layer_temperatures_k: FloatArray[P]
    surface_temperature_k: float
    emissivity: FloatArray[P]
    view_zenith_cosine: float


type SolarSceneColumnAt[P: Float] = Callable[
    [PupilRay, float, FloatVector], SolarSceneColumn[P] | Literal["zero"] | RadianceStatus
]
type ThermalSceneColumnAt[P: Float] = Callable[
    [PupilRay, float, FloatVector], ThermalSceneColumn[P] | Literal["zero"] | RadianceStatus
]


@dataclass(frozen=True, eq=False)
class _PointwiseField:
    evaluate: Callable[[PupilRay, float, FloatVector], FloatVector | RadianceStatus]
    time_breaks: PupilTimeBreaks | None = None

    def spectrum(
        self, ray: PupilRay, t_s: float, lambda_nm: FloatVector
    ) -> FloatVector | RadianceStatus:
        _validate_query(t_s, lambda_nm)
        query = lambda_nm.view()
        query.flags.writeable = False
        return self.evaluate(ray, t_s, query)


@dataclass(frozen=True, eq=False, kw_only=True)
class _CompositeField(_PointwiseField):
    radiance_terms: tuple[PupilRadiance, ...]


def solar_radiance[P: Float](
    solar_column_at: SolarSceneColumnAt[P],
    solar_spectrum: SolarIrradianceSpectrum[P],
    *,
    reference_distance_m: float,
    controls: solar.ScatteringDiscretization,
    time_breaks: PupilTimeBreaks | None = None,
) -> PointwisePupilRadiance:
    """Bind a column provider, a beam-normal irradiance table and explicit solver controls.

    `time_breaks` declares the shared UTC epoch and fixed temporal breaks, if any.
    Otherwise the provider uses the caller's epoch. Return ``"zero"`` from the
    provider only when the contribution is known to vanish (not merely because
    direct sunlight is absent when computing diffuse light). The field snapshots
    the table, passes the column's angles and supplied controls unchanged, and
    does not extrapolate irradiance or radiance.

    Returns:
        A field returning W m^-2 sr^-1 nm^-1 at all requested wavelengths in
        request order, or one status if they cannot all be calculated.

    Raises:
        ValueError: Invalid reference irradiance, distance, controls or column.
    """
    solar_distance_scale(reference_distance=reference_distance_m, sun_distance=reference_distance_m)
    if not isinstance(controls, solar.ScatteringDiscretization):
        raise ValueError("supply explicit solar scattering controls")
    source = SolarIrradianceSpectrum(
        solar_spectrum.wavelengths_nm, solar_spectrum.irradiance_per_nm
    )
    if source.wavelengths_nm.size < 2:
        raise ValueError("the irradiance table needs at least two wavelengths")

    def evaluate(ray: PupilRay, t_s: float, query: FloatVector) -> FloatVector | RadianceStatus:
        column = solar_column_at(ray, t_s, query)
        if isinstance(column, RadianceStatus):
            return column
        if column == "zero":
            return np.zeros(query.shape, dtype=source.wavelengths_nm.dtype)
        irradiance = _scaled_irradiance(
            source, column.optics.grid, reference_distance_m, column.sun_distance_m
        )
        if irradiance is None:
            return RadianceStatus.MISSING_IRRADIANCE
        result = solar.radiance(
            column.optics,
            angles=column.angles,
            irradiance=irradiance,
            surface_reflectance=column.reflectance,
            controls=controls,
        )
        return _sample_nm(result, query)

    return _PointwiseField(evaluate, time_breaks)


def thermal_radiance[P: Float](
    thermal_column_at: ThermalSceneColumnAt[P],
    *,
    time_breaks: PupilTimeBreaks | None = None,
) -> PointwisePupilRadiance:
    """Bind an absorbing column provider to the thermal solver for queries at the pupil.

    The provider determines whether a ray without surface impact is outside the
    model or proves zero emission. It must not infer zero from the miss alone.
    `time_breaks` declares the shared UTC epoch and fixed temporal breaks, if any.

    Returns:
        A field returning W m^-2 sr^-1 nm^-1 at all requested wavelengths in
        request order, or the provider's status if a necessary input is missing.
    """

    def evaluate(ray: PupilRay, t_s: float, query: FloatVector) -> FloatVector | RadianceStatus:
        column = thermal_column_at(ray, t_s, query)
        if isinstance(column, RadianceStatus):
            return column
        if column == "zero":
            return np.zeros_like(query)
        result = thermal.radiance(
            column.optics,
            layer_temperatures_k=column.layer_temperatures_k,
            surface_temperature_k=column.surface_temperature_k,
            surface_emissivity=column.emissivity,
            view_zenith_cosine=column.view_zenith_cosine,
        )
        return _sample_nm(result, query)

    return _PointwiseField(evaluate, time_breaks)


def sample_table(field: TabulatedPupilRadiance) -> PointwisePupilRadiance:
    """Adapt a native pupil table to point queries or sums with physical contributions.

    Args:
        field: Stable in-memory provider of segmented native radiance spectra.

    Returns:
        A field interpolating linearly in the table coordinate, using the segment
        on the higher-coordinate side at a shared endpoint. Results are float64
        W m-2 sr-1 nm-1. A gap or extrapolation invalidates the whole query.

    Raises:
        ValueError: A density cannot be represented after conversion to per nm.
    """

    def evaluate(ray: PupilRay, t_s: float, query: FloatVector) -> FloatVector | RadianceStatus:
        table = field.tabulated_spectrum(ray, t_s)
        if isinstance(table, RadianceStatus):
            return table
        if table == "zero":
            return np.zeros(query.shape, dtype=np.float64)
        nm = query.astype(np.float64, copy=False)
        inverse = table.coordinate is SpectralCoordinate.WAVENUMBER_CM1
        with np.errstate(over="ignore"):
            native = NM_PER_CM / nm if inverse else nm
        values = np.full(query.shape, np.nan, dtype=np.float64)
        for segment in table.segments:
            points = segment.points
            # Compare support in query space. Two adjacent wavelengths can round
            # to the same wavenumber on opposite sides of a discontinuity.
            if inverse:
                with np.errstate(over="ignore"):
                    lower = NM_PER_CM / np.float64(points[-1])
                    upper = NM_PER_CM / np.float64(points[0])
                inside = (nm >= lower) & (nm <= upper)
            else:
                inside = (nm >= points[0]) & (nm <= points[-1])
            values[inside] = np.interp(native[inside], points, segment.density)
        if np.isnan(values).any():
            return RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
        if inverse:
            with np.errstate(over="ignore", invalid="ignore"):
                values *= native / nm
            if not np.isfinite(values).all():
                raise ValueError("table density exceeds finite support per nm")
        return values

    return _CompositeField(
        evaluate,
        field.time_breaks if isinstance(field, HasPupilTimeBreaks) else None,
        radiance_terms=(field,),
    )


def sum_radiance(terms: tuple[PointwisePupilRadiance, ...]) -> PointwisePupilRadiance:
    """Add required contributions without assuming radiance outside a term's support.

    Select physically distinct terms. All use the same pupil ray, elapsed time
    and wavelength query. Accumulate in float64, returning the widest term dtype.
    The sum declares the union of the terms' fixed time breaks at their common epoch.

    Returns:
        The sum in request order, or the first unavailable term's status.

    Raises:
        ValueError: No term is supplied, declared epochs differ, a term returns invalid
            densities, or the sum exceeds finite support in its output dtype.
    """
    terms = tuple(terms)
    if not terms:
        raise ValueError("a radiance sum needs at least one term")

    def evaluate(ray: PupilRay, t_s: float, query: FloatVector) -> FloatVector | RadianceStatus:
        total = np.zeros(query.shape, dtype=np.float64)
        wide = False
        with np.errstate(over="ignore"):
            for term in terms:
                value = term.spectrum(ray, t_s, query)
                if isinstance(value, RadianceStatus):
                    return value
                require_float_dtype(value.dtype)
                if value.shape != query.shape or not np.all(np.isfinite(value) & (value >= 0)):
                    raise ValueError(
                        "every term must return finite nonnegative radiance at all points"
                    )
                wide |= value.dtype == np.float64
                total += value
            result = total if wide else total.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("summed radiance exceeds finite support in its output dtype")
        return result

    contributions = tuple(
        item
        for term in terms
        for item in (term.radiance_terms if isinstance(term, HasRadianceTerms) else (term,))
    )
    return _CompositeField(evaluate, _combined_time_breaks(terms), radiance_terms=contributions)


def _validate_query(t_s: float, lambda_nm: FloatVector) -> None:
    require_float_dtype(lambda_nm.dtype)
    if lambda_nm.ndim != 1 or not np.all(np.isfinite(lambda_nm) & (lambda_nm > 0)):
        raise ValueError("requested wavelengths must be a finite positive vector")
    if not isfinite(t_s):
        raise ValueError("elapsed scene time must be finite")


def _combined_time_breaks(terms: tuple[PointwisePupilRadiance, ...]) -> PupilTimeBreaks | None:
    epoch = None
    times: set[float] = set()
    for term in terms:
        breaks = term.time_breaks if isinstance(term, HasPupilTimeBreaks) else None
        if breaks is None:
            continue
        if epoch is not None and epoch != breaks.epoch:
            raise ValueError("radiance terms must share a UTC epoch")
        epoch = breaks.epoch
        times.update(breaks.times_s)
    return None if epoch is None else PupilTimeBreaks(epoch, tuple(sorted(times)))


def _scaled_irradiance[P: Float](
    spectrum: SolarIrradianceSpectrum[P],
    grid: SpectralGrid[P],
    reference_m: float,
    distance_m: float,
) -> FloatArray[P] | None:
    scale = solar_distance_scale(reference_distance=reference_m, sun_distance=distance_m)
    points = grid.points.astype(np.float64, copy=False)
    in_nm = grid.coordinate is SpectralCoordinate.WAVELENGTH_NM
    waves = points if in_nm else 1e7 / points
    if np.any((waves < spectrum.wavelengths_nm[0]) | (waves > spectrum.wavelengths_nm[-1])):
        return None
    irradiance = np.interp(waves, spectrum.wavelengths_nm, spectrum.irradiance_per_nm)
    with np.errstate(over="ignore", invalid="ignore"):
        irradiance *= scale
        if not in_nm:
            irradiance *= waves / points
        return irradiance.astype(grid.points.dtype)


def _sample_nm[P: Float](
    radiance: SpectralRadiance[P], query: FloatVector
) -> FloatVector | RadianceStatus:
    grid, density = radiance.grid, radiance.density
    if not isinstance(density, np.ndarray) or density.ndim != 1:
        raise ValueError("a pupil spectrum needs an ordinary one-dimensional density")
    points = grid.points.astype(np.float64, copy=False)
    densities_nm = density.astype(np.float64, copy=False)
    breaks = grid.breaks
    if grid.coordinate is SpectralCoordinate.WAVENUMBER_CM1:
        # A same-dtype reciprocal grid can collapse distinct float32 samples.
        wavenumbers = points[::-1]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            points = NM_PER_CM / wavenumbers
            densities_nm = densities_nm[::-1] * (wavenumbers / points)
        if not np.isfinite(points).all() or np.any(np.diff(points) <= 0):
            raise ValueError("reciprocal wavelengths must be finite and strictly increasing")
        breaks = tuple(points.size - start for start in reversed(breaks))
    result = np.empty(query.shape, dtype=grid.points.dtype)
    covered = np.zeros(query.shape, dtype=np.bool_)
    bounds = (0, *breaks, points.size)
    with np.errstate(over="ignore", under="ignore"):
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
            waves = points[start:stop]
            active = (waves[0] <= query) & (query <= waves[-1])
            result[active] = np.interp(query[active], waves, densities_nm[start:stop])
            covered |= active
    if not covered.all():
        return RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    if not np.isfinite(result).all():
        raise ValueError("sampled radiance exceeds finite support in its output dtype")
    return result
