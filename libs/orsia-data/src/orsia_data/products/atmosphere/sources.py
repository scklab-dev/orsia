"""Configure offline atmospheric sources independently of quantity requests."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_atmosphere import AltitudeReference
from orsia_atmosphere.profile import sample_time_utc
from orsia_data.errors import AmbiguousSelection, InconsistentProduct, MissingCapability
from orsia_data.products.atmosphere.aerosol import inspect_cams_optics, read_cams_fields
from orsia_data.products.atmosphere.cams import sample_cams_egg4_gas_profile
from orsia_data.products.atmosphere.cds_ads_netcdf import (
    MASS_FRACTION_UNITS,
    SURFACE_UNITS,
    inspect_reanalysis,
)
from orsia_data.products.atmosphere.era5 import (
    sample_era5_surface_fields,
    sample_era5_thermodynamic_profile,
)
from orsia_data.products.atmosphere.forecast import (
    inspect_forecast,
    sample_forecast_thermodynamic_profile,
)
from orsia_data.products.atmosphere.rfm import read_rfm_profile
from orsia_data.sources.atmosphere import (
    ColumnOpticsGrid,
    ColumnProperty,
    SurfaceQuantity,
    SurfaceSample,
    require_reference_species,
)

if TYPE_CHECKING:
    from orsia_atmosphere import PressureGasProfile, PressureProfile
    from orsia_data.products.atmosphere.cds_ads_netcdf import (
        ReanalysisInventory,
    )
    from orsia_data.products.atmosphere.grib import ForecastField
    from orsia_foundations import GeographicPoint
    from orsia_foundations.precision import Float, FloatDType
    from orsia_foundations.species import GasSpecies


@dataclass(frozen=True)
class ForecastSource:
    """Configure a local deterministic GFS or IFS forecast.

    Attributes:
        path: Local GRIB2 file.
        product: Expected product and metadata conventions.
        cycle_time: Aware cycle origin, or require a unique cycle at the requested time.
        dtype: Precision of pressure and interpolated values.
    """

    path: str | Path
    product: Literal["noaa-gfs", "ecmwf-ifs-open-data"]
    cycle_time: datetime | None = None
    dtype: FloatDType[Float] = np.float64

    def inspect(self) -> tuple[ForecastField, ...]:
        """Inspect the local product offline.

        Returns:
            All supported messages, including cycles outside the configured selection.

        Raises:
            InconsistentProduct: Invalid product metadata.
            OSError: The file is unreadable.
        """
        return inspect_forecast(self.path, self.product)

    def pressure_profile(
        self, *, valid_time: datetime, location: GeographicPoint
    ) -> PressureProfile[Float]:
        """Sample a unique cycle at the point's exact validity, without time interpolation.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.

        Returns:
            The native pressure profile at the requested time and location.

        Raises:
            ValueError: Naive sample time.
                A configured forecast cycle must be timezone-aware with whole seconds.
            MissingCapability: No forecast at the point or selected time.
            AmbiguousSelection: More than one cycle or duplicate messages.
            InconsistentProduct: Incompatible levels, grids or invalid samples.
        """
        valid_time = sample_time_utc(valid_time)
        cycle = self.cycle_time
        if cycle is None:
            cycles = {
                field.cycle_time for field in self.inspect() if field.valid_time == valid_time
            }
            if not cycles:
                raise MissingCapability(f"no {self.product} pressure forecast at {valid_time}")
            if len(cycles) > 1:
                raise AmbiguousSelection(f"multiple cycles at {valid_time}: {sorted(cycles)}")
            cycle = cycles.pop()
        if cycle.utcoffset() is None:
            raise ValueError("cycle_time must be timezone-aware")
        cycle = cycle.astimezone(UTC)
        if cycle > valid_time or valid_time.microsecond:
            raise MissingCapability("requested validity is not a supported forecast time")
        return sample_forecast_thermodynamic_profile(
            self.path,
            product=self.product,
            cycle_time=cycle,
            lead_time=valid_time - cycle,
            location=location,
            dtype=self.dtype,
        )


@dataclass(frozen=True)
class ERA5PressureSource:
    """Configure local pressure-level thermodynamics.

    Attributes:
        path: Local ERA5 pressure-level NetCDF4 file.
        dtype: Pressure and interpolation precision.
    """

    path: str | Path
    dtype: FloatDType[Float] = np.float64

    def inspect(self) -> ReanalysisInventory:
        """Inspect the local product offline.

        Returns:
            Native axes and presence of temperature and humidity.

        Raises:
            InconsistentProduct: Invalid product metadata.
            OSError: The file is unreadable.
        """
        return inspect_reanalysis(self.path, {"t": {"k": 1}, "q": MASS_FRACTION_UNITS})

    def pressure_profile(
        self, *, valid_time: datetime, location: GeographicPoint
    ) -> PressureProfile[Float]:
        """Interpolate temperature and humidity at the point on all pressure levels.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.

        Returns:
            Thermodynamic profile.

        Raises:
            ValueError: Naive sample time.
            MissingCapability: Required field or support is absent.
            InconsistentProduct: Invalid samples or metadata.
            OSError: The file is unreadable.
        """
        return sample_era5_thermodynamic_profile(
            self.path,
            valid_time=valid_time,
            location=location,
            dtype=self.dtype,
        )


@dataclass(frozen=True)
class ERA5SurfaceSource:
    """Configure local single-level sampling.

    Attributes:
        path: Local ERA5 single-level NetCDF4 file.
        dtype: Surface interpolation precision.
    """

    path: str | Path
    dtype: FloatDType[Float] = np.float64

    def inspect(self) -> ReanalysisInventory:
        """Inspect the local product offline.

        Returns:
            Native axes and presence of surface pressure and geopotential.

        Raises:
            InconsistentProduct: Invalid product metadata.
            OSError: The file is unreadable.
        """
        return inspect_reanalysis(self.path, SURFACE_UNITS, surface=True)

    def surface_field(
        self,
        *,
        valid_time: datetime,
        location: GeographicPoint,
        quantity: SurfaceQuantity,
    ) -> SurfaceSample[Float]:
        """Interpolate the specified quantity at the model surface and requested point.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.
            quantity: Model surface quantity to select.

        Returns:
            Surface sample in SI units.

        Raises:
            ValueError: Naive sample time.
            MissingCapability: Required field or support is absent.
            InconsistentProduct: Invalid samples or metadata.
            OSError: The file is unreadable.
        """
        name: Literal["sp", "z"]
        match quantity:
            case SurfaceQuantity.PRESSURE:
                name = "sp"
            case SurfaceQuantity.GEOPOTENTIAL:
                name = "z"
            case _:
                raise MissingCapability(f"unsupported surface field: {quantity}")
        fields = sample_era5_surface_fields(
            self.path,
            valid_time=valid_time,
            location=location,
            fields=(name,),
            dtype=self.dtype,
        )
        return SurfaceSample(
            valid_time,
            location,
            quantity,
            fields[name],
        )


@dataclass(frozen=True)
class EGG4Source:
    """Configure local CAMS EGG4 pressure-level composition.

    Attributes:
        path: Local ADS NetCDF4 file.
        dtype: Pressure and interpolation precision.
    """

    path: str | Path
    dtype: FloatDType[Float] = np.float64

    def inspect(self) -> ReanalysisInventory:
        """Inspect the local product offline.

        Returns:
            Native axes and presence of CO2 and CH4.

        Raises:
            InconsistentProduct: Invalid product metadata.
            OSError: The file is unreadable.
        """
        return inspect_reanalysis(self.path, dict.fromkeys(("co2", "ch4"), MASS_FRACTION_UNITS))

    def composition_profile(
        self,
        *,
        valid_time: datetime,
        location: GeographicPoint,
        species: GasSpecies,
    ) -> PressureGasProfile[Float]:
        """Sample only the requested species as kg per kg of dry air at the point.

        Args:
            valid_time: Timezone-aware sample time.
            location: Requested geographic point.
            species: Required gas species.

        Returns:
            Native gas fractions.

        Raises:
            ValueError: Naive sample time.
            MissingCapability: Required field or support is absent.
            InconsistentProduct: Invalid samples or metadata.
            OSError: The file is unreadable.
        """
        return sample_cams_egg4_gas_profile(
            self.path,
            valid_time=valid_time,
            location=location,
            species=species,
            dtype=self.dtype,
        )


@dataclass(frozen=True)
class CAMSOpticsSource:
    """Configure local aerosol column property selection.

    Attributes:
        path: Local CAMS GRIB1 file.
        cycle_time: Aware cycle origin, or require a unique cycle.
    """

    path: str | Path
    cycle_time: datetime | None = None

    def inspect(self) -> tuple[ForecastField, ...]:
        """Inspect the local product offline.

        Returns:
            Supported messages across all cycles, including incomplete sets.

        Raises:
            InconsistentProduct: Invalid product metadata.
            OSError: The file is unreadable.
        """
        return inspect_cams_optics(self.path)

    def column_optics(
        self, *, quantity: ColumnProperty, valid_time: datetime, wavelength_nm: float
    ) -> ColumnOpticsGrid:
        """Select one property at the exact aware validity and wavelength in nm.

        Returns:
            The masked native grid at the requested time.

        Raises:
            MissingCapability: Required field or support is absent.
            AmbiguousSelection: Duplicate messages or overlapping cycles.
            InconsistentProduct: Invalid samples or metadata.
            OSError: The file is unreadable.
        """
        name = {
            ColumnProperty.OPTICAL_DEPTH: "aod550",
            ColumnProperty.SINGLE_SCATTERING_ALBEDO: "ssa550",
            ColumnProperty.ASYMMETRY_FACTOR: "asymmetry550",
        }[quantity]
        valid, grid, fields, masks = read_cams_fields(
            self.path, valid_time, wavelength_nm, self.cycle_time, (name,)
        )
        return ColumnOpticsGrid(quantity, wavelength_nm, valid, grid, fields[name], masks[name])


@dataclass(frozen=True)
class RFMSource:
    """Configure a local RFM reference with no forecast validity.

    Attributes:
        path: Native reference text file.
        dtype: Precision of SI conversions and returned samples.
    """

    path: str | Path
    dtype: FloatDType[Float] = np.float64

    def inspect(self) -> AltitudeReference[Float]:
        """Inspect the local product offline.

        Returns:
            The full reference including its native levels and species.

        Raises:
            InconsistentProduct: Invalid product metadata.
            OSError: The file is unreadable.
        """
        return self.altitude_reference()

    def altitude_reference(
        self, *, species: tuple[GasSpecies, ...] = ()
    ) -> AltitudeReference[Float]:
        """Return all tabulated quantities, requiring each listed gas without normalization.

        Returns:
            The complete native altitude reference.

        Raises:
            MissingCapability: Required field or support is absent.
            InconsistentProduct: Invalid samples or metadata.
            OSError: The file is unreadable.
        """
        try:
            profile = AltitudeReference(*read_rfm_profile(self.path, dtype=self.dtype))
        except ValueError as exc:
            raise InconsistentProduct(f"{self.path}: {exc}") from exc
        require_reference_species(profile, species)
        return profile
