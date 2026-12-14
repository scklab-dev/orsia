"""Read local atmospheric profiles, aerosol optics and surface fields offline."""

from orsia_data.products.atmosphere.aerosol import (
    AerosolOpticsField,
    read_cams_aerosol_optics,
)
from orsia_data.products.atmosphere.cams import (
    sample_cams_egg4_gas_profile,
)
from orsia_data.products.atmosphere.cds_ads_netcdf import ReanalysisInventory
from orsia_data.products.atmosphere.era5 import (
    sample_era5_surface_fields,
    sample_era5_thermodynamic_profile,
)
from orsia_data.products.atmosphere.forecast import (
    sample_forecast_thermodynamic_profile,
)
from orsia_data.products.atmosphere.grib import ForecastField
from orsia_data.products.atmosphere.rfm import read_rfm_profile
from orsia_data.products.atmosphere.sources import (
    CAMSOpticsSource,
    EGG4Source,
    ERA5PressureSource,
    ERA5SurfaceSource,
    ForecastSource,
    RFMSource,
)

__all__ = [
    "ForecastSource",
    "ERA5PressureSource",
    "ERA5SurfaceSource",
    "EGG4Source",
    "CAMSOpticsSource",
    "RFMSource",
    "ForecastField",
    "ReanalysisInventory",
    "AerosolOpticsField",
    "read_cams_aerosol_optics",
    "sample_cams_egg4_gas_profile",
    "sample_era5_thermodynamic_profile",
    "sample_era5_surface_fields",
    "sample_forecast_thermodynamic_profile",
    "read_rfm_profile",
]
