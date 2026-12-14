"""Request atmospheric quantities at a point or on a native grid."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from math import isfinite
from typing import TYPE_CHECKING, Protocol

import numpy as np

from orsia_atmosphere.profile import sample_time_utc
from orsia_data.errors import MissingCapability
from orsia_foundations.precision import Float

if TYPE_CHECKING:
    from orsia_atmosphere import AltitudeReference, PressureGasProfile, PressureProfile
    from orsia_foundations import GeographicPoint
    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, MaskRC
    from orsia_foundations.species import GasSpecies

__all__ = [
    "AltitudeReferenceSource",
    "ColumnOpticsGrid",
    "ColumnOpticsSource",
    "ColumnProperty",
    "CompositionSource",
    "FixedPressureSource",
    "FixedCompositionSource",
    "FixedSurfaceSource",
    "FixedColumnOpticsSource",
    "FixedAltitudeSource",
    "ForecastGrid",
    "PressureProfileSource",
    "SurfaceFieldSource",
    "SurfaceQuantity",
    "SurfaceSample",
]


@dataclass(frozen=True, eq=False)
class ForecastGrid:
    """Regular geographic sample axes in native scan order.

    Native fields own writable axes. Column optics grids retain read-only copies.

    Attributes:
        latitude_deg: Float64 row latitudes in degrees north.
        longitude_deg: Float64 column longitudes in degrees east.
    """

    latitude_deg: Float64Vector
    longitude_deg: Float64Vector


class SurfaceQuantity(StrEnum):
    """Quantities at the model surface with explicit SI units."""

    PRESSURE = "surface_pressure_pa"
    GEOPOTENTIAL = "surface_geopotential_m2_s2"


class ColumnProperty(StrEnum):
    """Dimensionless, wavelength-specific aerosol column quantities."""

    OPTICAL_DEPTH = "aerosol_optical_depth"
    SINGLE_SCATTERING_ALBEDO = "single_scattering_albedo"
    ASYMMETRY_FACTOR = "asymmetry_factor"


@dataclass(frozen=True)
class SurfaceSample[P: Float]:
    """One scalar sampled at the model surface.

    Attributes:
        valid_time: Timezone-aware sample time, stored in UTC.
        location: Requested geographic point.
        quantity: Physical quantity, reference level and SI units.
        value: Surface pressure in Pa or geopotential in m²/s².
    """

    valid_time: datetime
    location: GeographicPoint
    quantity: SurfaceQuantity
    value: P

    def __post_init__(self) -> None:
        """Validate the supplied sample.

        Raises:
            ValueError: Naive time, missing location or invalid surface value.
        """
        instant = sample_time_utc(self.valid_time)
        object.__setattr__(self, "valid_time", instant)
        if self.location is None:
            raise ValueError("expected a known sample point")
        if not isfinite(self.value) or (
            self.quantity == SurfaceQuantity.PRESSURE and self.value <= 0
        ):
            raise ValueError("invalid surface value")


@dataclass(frozen=True, eq=False)
class ColumnOpticsGrid:
    """One dimensionless aerosol property on its native grid, with read-only snapshots.

    Attributes:
        quantity: Integrated optical property.
        wavelength_nm: Positive wavelength in nm.
        valid_time: Aware validity time, stored in UTC.
        grid: Latitude and longitude axes in native sample order.
        values: Float64 array (latitude, longitude), NaN where invalid.
        valid: Boolean mask of usable samples, same shape as values.
    """

    quantity: ColumnProperty
    wavelength_nm: float
    valid_time: datetime
    grid: ForecastGrid
    values: FloatDenseMatrix[np.float64]
    valid: MaskRC

    def __post_init__(self) -> None:
        """Validate the supplied sample.

        Raises:
            ValueError: Invalid support, shapes or unmasked values.
        """
        instant = sample_time_utc(self.valid_time)
        if not isfinite(self.wavelength_nm) or self.wavelength_nm <= 0:
            raise ValueError("invalid wavelength")
        lat = self.grid.latitude_deg.copy()
        lon = self.grid.longitude_deg.copy()
        values = self.values.copy()
        valid = self.valid.copy()
        if (
            lat.ndim != 1
            or lon.ndim != 1
            or not lat.size
            or not lon.size
            or not np.all(np.abs(lat) <= 90)
            or not np.isfinite(lon).all()
        ):
            raise ValueError("invalid column optics axes")
        if (
            values.shape != (lat.size, lon.size)
            or valid.shape != values.shape
            or valid.dtype != np.bool_
        ):
            raise ValueError("column optics grid, mask and values must align")
        lo = -1 if self.quantity == ColumnProperty.ASYMMETRY_FACTOR else 0
        hi = np.inf if self.quantity == ColumnProperty.OPTICAL_DEPTH else 1
        if np.any(valid & (~np.isfinite(values) | (values < lo) | (values > hi))):
            raise ValueError("invalid column optics sample")
        values[~valid] = np.nan
        for array in (lat, lon, values, valid):
            array.setflags(write=False)
        object.__setattr__(self, "valid_time", instant)
        object.__setattr__(self, "grid", ForecastGrid(lat, lon))
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid", valid)


@dataclass(frozen=True, slots=True, eq=False)
class FixedPressureSource[P: Float]:
    """Return the stored sample for requests within its original support.

    Attributes:
        sample: The retained sample, returned without copying.
    """

    sample: PressureProfile[P]

    def __post_init__(self) -> None:
        """Require a profile at a known point.

        Raises:
            ValueError: The profile lacks a time and location.
        """
        if self.sample.location is None:
            raise ValueError("expected a known sample point")

    def pressure_profile(
        self, *, valid_time: datetime, location: GeographicPoint
    ) -> PressureProfile[P]:
        """Match the requested point.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.

        Returns:
            The retained thermodynamic profile.

        Raises:
            ValueError: Naive sample time.
            MissingCapability: The point is outside the sample support.
        """
        _require_point(self.sample, valid_time, location)
        return self.sample


@dataclass(frozen=True, slots=True, eq=False)
class FixedCompositionSource[P: Float]:
    """Return the stored sample for requests within its original support.

    Attributes:
        sample: The retained sample, returned without copying.
    """

    sample: PressureGasProfile[P]

    def __post_init__(self) -> None:
        """Require a profile at a known point.

        Raises:
            ValueError: The profile lacks a time and location.
        """
        if self.sample.location is None:
            raise ValueError("expected a known sample point")

    def composition_profile(
        self,
        *,
        valid_time: datetime,
        location: GeographicPoint,
        species: GasSpecies,
    ) -> PressureGasProfile[P]:
        """Match the requested point and species.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.
            species: Required gas species.

        Returns:
            The retained composition sample.

        Raises:
            ValueError: Naive sample time.
            MissingCapability: The point or species is absent.
        """
        _require_point(self.sample, valid_time, location)
        if species not in self.sample.gas_fractions:
            raise MissingCapability(f"no composition profile for {species}")
        return self.sample


@dataclass(frozen=True, slots=True, eq=False)
class FixedSurfaceSource[P: Float]:
    """Return the stored sample for requests within its original support.

    Attributes:
        sample: The retained sample, returned without copying.
    """

    sample: SurfaceSample[P]

    def surface_field(
        self,
        *,
        valid_time: datetime,
        location: GeographicPoint,
        quantity: SurfaceQuantity,
    ) -> SurfaceSample[P]:
        """Match the requested point and quantity.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.
            quantity: Model surface quantity to select.

        Returns:
            The retained surface sample.

        Raises:
            ValueError: Naive sample time.
            MissingCapability: The point or quantity is absent.
        """
        _require_point(self.sample, valid_time, location)
        if self.sample.quantity != quantity:
            raise MissingCapability(f"no surface field for {quantity}")
        return self.sample


@dataclass(frozen=True, slots=True, eq=False)
class FixedColumnOpticsSource:
    """Return the stored sample for requests within its original support.

    Attributes:
        sample: The retained sample, returned without copying.
    """

    sample: ColumnOpticsGrid

    def column_optics(
        self, *, quantity: ColumnProperty, valid_time: datetime, wavelength_nm: float
    ) -> ColumnOpticsGrid:
        """Match quantity, aware valid time and wavelength in nm.

        Returns:
            The retained column optics grid.

        Raises:
            MissingCapability: The selection differs from the sample.
        """
        if (sample_time_utc(valid_time), quantity, wavelength_nm) != (
            self.sample.valid_time,
            self.sample.quantity,
            self.sample.wavelength_nm,
        ):
            raise MissingCapability("column property, time or wavelength unavailable")
        return self.sample


@dataclass(frozen=True, slots=True, eq=False)
class FixedAltitudeSource[P: Float]:
    """Return the stored sample for requests within its original support.

    Attributes:
        sample: The retained sample, returned without copying.
    """

    sample: AltitudeReference[P]

    def altitude_reference(self, *, species: tuple[GasSpecies, ...] = ()) -> AltitudeReference[P]:
        """Require all listed species.

        Returns:
            The retained reference profile.

        Raises:
            MissingCapability: A required species is absent.
        """
        require_reference_species(self.sample, species)
        return self.sample


class PressureProfileSource[P: Float = Float](Protocol):
    """Supply complete pressure-level temperature and specific humidity."""

    def pressure_profile(
        self, *, valid_time: datetime, location: GeographicPoint
    ) -> PressureProfile[P]:
        """Sample at the requested time and location without vertical interpolation."""
        ...


class CompositionSource[P: Float = Float](Protocol):
    """Supply concentration and convention on native pressure levels."""

    def composition_profile(
        self,
        *,
        valid_time: datetime,
        location: GeographicPoint,
        species: GasSpecies,
    ) -> PressureGasProfile[P]:
        """Return a profile containing the requested species at the given point."""
        ...


class SurfaceFieldSource[P: Float = Float](Protocol):
    """Supply a quantity at the model surface."""

    def surface_field(
        self,
        *,
        valid_time: datetime,
        location: GeographicPoint,
        quantity: SurfaceQuantity,
    ) -> SurfaceSample[P]:
        """Return the requested surface quantity at the given point."""
        ...


class ColumnOpticsSource(Protocol):
    """Supply a masked aerosol property at a single time and wavelength."""

    def column_optics(
        self, *, quantity: ColumnProperty, valid_time: datetime, wavelength_nm: float
    ) -> ColumnOpticsGrid:
        """Return the property on its grid at the exact UTC instant and wavelength in nm."""
        ...


class AltitudeReferenceSource[P: Float = Float](Protocol):
    """Supply a reference on an altitude axis independently of local weather."""

    def altitude_reference(self, *, species: tuple[GasSpecies, ...] = ()) -> AltitudeReference[P]:
        """Return all native levels, requiring the listed gases."""
        ...


def require_reference_species[P: Float](
    profile: AltitudeReference[P], species: tuple[GasSpecies, ...]
) -> None:
    """Check the requested gases without filtering the native reference.

    Raises:
        MissingCapability: A required species is absent.
    """
    if missing := set(species) - profile.mole_fractions.keys():
        raise MissingCapability(f"absent reference species: {sorted(missing)}")


def _require_point[P: Float](
    sample: PressureProfile[P] | PressureGasProfile[P] | SurfaceSample[P],
    valid_time: datetime,
    location: GeographicPoint,
) -> None:
    instant = sample_time_utc(valid_time)
    if (
        sample.valid_time != instant
        or sample.location is None
        or not sample.location.is_collocated_with(location)
    ):
        raise MissingCapability(f"no sample at {valid_time}, {location}")
