# Orsia Atmosphere

Calculate how many molecules of each gas lie above a square metre of ground. Use the amounts in individual layers to [compute optical depths](../orsia-radiative/README.md#direct-solar-reflection), or sum the layers to [estimate a column mole fraction](#use-the-layer-column).

A **level** is a point in a vertical profile. A **layer** spans two successive levels. `LayerAtmosphere` gives a representative pressure and temperature for each layer, plus dry-air and gas amounts in molecules/m². Rows start at the bottom.

![Three levels at 0, 1000 and 2000 m define two layers. Adding the two layer amounts gives the CO₂ column over the sampled height range.](column.svg)

| If you have | Start with |
| --- | --- |
| Altitude, pressure, temperature and gas abundances at the same levels | [Integrate a profile](#when-you-know-the-boundary-altitudes) |
| Pressure, temperature and specific humidity | [Estimate heights and amounts from pressure](#when-you-start-with-pressure-samples) |
| An ERA5 pressure-level file and surface measurements | [Build a column from ERA5](#build-a-column-from-era5) |

Use the same native NumPy `float32` or `float64` dtype throughout a calculation. The results retain that precision. The altitude and pressure examples use synthetic profiles and run independently. The remapping example continues the altitude calculation.

## When you know the boundary altitudes

An `AltitudeReference` stores independent gas tabulations in mol/mol total air on a common altitude axis, with temperature in K and pressure in Pa. Its read-only vectors can represent a single level and gases whose fractions do not sum to one. Select the species for the calculation and check their joint budget before building a `LevelAtmosphere`.

Use `LevelAtmosphere` and `integrate_profile` when your pressure, temperature, and composition samples already share an altitude grid. Supply the levels from bottom to top, with altitude in metres, pressure in pascals, and temperature in kelvin. Gas abundances use one common denominator: moles of dry air (`dry_air`) or moles of total moist air (`total_air`). Include H2O to represent water vapour.

**Example: integrate CO2 and water vapour over two layers.** Each row of `abundance` gives the CO2 and H2O ratios for one level, in `species` order. Here, 420 parts per million (ppm) of CO2 means `420e-6` mol of CO2 per mol of dry air. After integration, each row of `gas_molecules_m2` represents one layer, with the same species order.

```python
import numpy as np

from orsia_atmosphere import LevelAtmosphere, integrate_profile
from orsia_foundations import GasSpecies

levels = LevelAtmosphere(
    altitude_m=np.array([0.0, 1_000.0, 2_000.0], dtype=np.float64),
    pressure_pa=np.array([100_000.0, 89_000.0, 79_000.0], dtype=np.float64),
    temperature_k=np.array([288.0, 282.0, 275.0], dtype=np.float64),
    species=(GasSpecies("CO2"), GasSpecies("H2O")),
    abundance=np.array([[420e-6, 0.012], [420e-6, 0.008], [420e-6, 0.004]], dtype=np.float64),
    abundance_convention="dry_air",
)
layers = integrate_profile(levels)
print(layers.gas_molecules_m2[:, 0])  # CO2 molecules/m²: about [9.98e24, 9.11e24]
```

Pressure and temperature give the total molecular density at each level through the ideal gas law. The abundances determine the dry-air and gas densities at that level. The trapezoidal rule gives each layer amount by multiplying the mean of the two boundary densities by the layer thickness.

### Prepare a profile at surface altitude

Use `orsia_atmosphere.column.ground_level_profile` to place the bottom boundary at the surface before integrating amounts. Supply the altitude in metres in the profile's vertical reference. The function retains the original levels above the surface and reuses an existing level at the same altitude. Between two levels it interpolates temperature and abundances in altitude and pressure in log pressure. When the altitude lies below the sampled profile or the bracket includes zero pressure, supply a `SurfaceLevel` with pressure, temperature and abundances rather than extrapolating. The prepared profile retains the original location and time. Pass the same profile to `integrate_profile` and `integrate_water_density_products` to align the layer amounts and density-product integrals.

### Prepare water continuum inputs

For [water continuum absorption](../orsia-spectroscopy/README.md#evaluate-the-mt_ckd-43-water-continuum), keep the boundary densities. A layer total alone cannot determine how much water is concentrated near the ground. Call `integrate_water_density_products(levels)` on the same profile as `integrate_profile`. It integrates the square of water number density and the product of water and dry-air number densities assuming linear variation between levels. Both results have one value per layer in molecules²/m⁵. Both are zero when H₂O is absent. Use `float64` if the products exceed the `float32` range.

## Use the layer column

Call `column_amounts()` to sum dry air and each gas separately. Form a dry-air mole fraction by dividing the selected gas total by the dry-air total on the same support. Only do so if the gas is present and the dry-air total is positive. Multiply the ratio by one million to express it in ppm.

If you need different altitude boundaries, use `remap_uniform_in_altitude`. Each target layer receives a share of a source layer's amount equal to the overlap thickness divided by the source layer thickness. Keep the same bottom and top altitudes to preserve the column totals to rounding precision. A narrower range keeps only the overlapping amounts, and boundaries outside the source column are rejected.

**Example: move the interior boundary from 1,000 m to 500 m.** Continue with `layers` from the altitude example. The new lower layer gets half of the original lower layer's amount because it covers half its thickness. The new upper layer gets the other half plus the full original upper layer. Both grids cover 0 to 2,000 m, so the column totals stay the same to rounding precision.

```python
from orsia_atmosphere import remap_uniform_in_altitude

remapped = remap_uniform_in_altitude(
    layers,
    np.array([0.0, 500.0, 2_000.0], dtype=np.float64),
)
dry_air, gases = layers.column_amounts()
remapped_dry_air, remapped_gases = remapped.column_amounts()
np.testing.assert_allclose(remapped_dry_air, dry_air)
np.testing.assert_allclose(remapped_gases, gases)

co2_ppm = 1e6 * remapped_gases[remapped.species.index(GasSpecies("CO2"))] / remapped_dry_air
print(f"{co2_ppm:.0f} ppm")  # 420 ppm
```

## When you start with pressure samples

Use `hydrostatic_atmosphere` when temperature and specific humidity are sampled at known pressures. Specific humidity is the mass of water vapour per mass of moist air (kg/kg). Pass a `PressureProfile` and the desired layer boundary pressures in pascals, decreasing from bottom to top. The layer boundaries must lie within the positive sample range; a raw terminal knot at zero is not used. Supply constant gravity in m/s² and the altitude of the lowest boundary in metres.

**Example: build two layers with a boundary between pressure samples.** The interior boundary is 90,000 Pa; the middle sample is at 85,000 Pa. The calculation estimates the boundary altitudes from the base at 150 m. When only specific humidity is supplied for composition, H2O is the only species in `gas_molecules_m2`; dry-air amounts are stored separately.

```python
import numpy as np

from orsia_atmosphere import PressureProfile, hydrostatic_atmosphere

profile = PressureProfile(
    pressure_pa=np.array([100_000.0, 85_000.0, 75_000.0], dtype=np.float64),
    temperature_k=np.array([288.0, 279.0, 272.0], dtype=np.float64),
    specific_humidity_kg_kg=np.array([0.008, 0.005, 0.003], dtype=np.float64),
)
pressure_layers = hydrostatic_atmosphere(
    profile,
    target_interfaces_pa=np.array([100_000.0, 90_000.0, 75_000.0], dtype=np.float64),
    bottom_altitude_m=150.0,
    gravity_m_s2=9.81,
)
print(pressure_layers.altitude_boundaries_m.round())  # [150, 1032, 2515] m
print(pressure_layers.gas_molecules_m2[:, 0])  # H2O molecules/m²: about [2.21e26, 2.47e26]
```

In hydrostatic balance, the pressure drop across a layer is the weight of the air per unit area. Dividing by gravity gives its mass per unit area. Humidity determines how that mass is divided between water vapour and dry air. The constructor estimates the thickness of each layer from its pressure ratio, temperature, and humidity, then adds the thicknesses starting at the supplied bottom altitude.

For gases other than H2O, supply a `PressureGasProfile` that matches the positive pressure samples and precision of the `PressureProfile`. Set `GasFraction.convention` separately for each gas. Dry air excludes water vapour from the denominator. Total air includes it.

| Fraction | Per unit of dry air | Per unit of total air | `molar_mass_kg_mol` |
| --- | --- | --- | --- |
| Mole (mol/mol) | `dry_air_mole` | `total_air_mole` | Omit this argument. |
| Mass (kg/kg) | `dry_air_mass` | `total_air_mass` | Supply the gas's finite, positive molar mass in kg/mol. |

For `PressureProfile`, `PressureGasProfile` and `LevelAtmosphere`, supply `valid_time` and `location` together as keyword arguments or omit both. Use a timezone-aware time and a [GeographicPoint](../orsia-foundations/README.md#geographic-points). The profiles store the time in UTC and preserve the supplied longitude.

When both profiles specify a location, `hydrostatic_atmosphere` requires the same instant and collocated points. `collocate_gas_fractions` always requires both profiles to specify the same instant and collocated points. The comparison uses `GeographicPoint.is_collocated_with`.

Changing the layer boundaries while keeping the same outer pressures preserves the column amounts to rounding precision. The estimated altitudes at shared pressures can change because the thickness calculation uses the temperature and humidity represented in each target layer.

## Build a column from ERA5

**Example: build a `LayerAtmosphere` from the model ground to 10 hPa.** Use `orsia-data[weather]` and a local [ERA5 pressure-level NetCDF4 file](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) with temperature (`t`) and specific humidity (`q`). The sample covers 32 pressure levels from 1000 to 10 hPa at 43.25° N, 7.00° E on 1 March 2024 at 12:00 UTC. Replace `era5.nc` with the path to your local file.

The pressure-level file samples fixed pressures, so it does not locate the ground. The code uses values prepared from [ERA5 single-level data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download) at the same location and time. The surface pressure comes directly from ERA5. The geometric terrain altitude comes from surface geopotential using a spherical approximation. The 2 m temperature and the specific humidity estimated from the 2 m dew point approximate the temperature and humidity at the surface. When you change the location or time, prepare the matching surface inputs as well.

```python
from datetime import UTC, datetime

from orsia_atmosphere import ground_pressure_profile, hydrostatic_atmosphere
from orsia_data.products.atmosphere import sample_era5_thermodynamic_profile
from orsia_foundations import GeographicPoint

profile = sample_era5_thermodynamic_profile(
    "era5.nc",
    valid_time=datetime(2024, 3, 1, 12, tzinfo=UTC),
    location=GeographicPoint(latitude_deg=43.25, longitude_deg=7.0),
)
ground_profile = ground_pressure_profile(
    profile,
    surface_pressure_pa=99_965.25,
    surface_temperature_k=287.117,
    surface_specific_humidity_kg_kg=0.00786907,
)
era5_layers = hydrostatic_atmosphere(
    ground_profile,
    target_interfaces_pa=ground_profile.pressure_pa,
    bottom_altitude_m=42.11,
    gravity_m_s2=9.80665,
)
print(f"{era5_layers.pressure_pa.size} layers")  # 31 layers
print(f"Base: {era5_layers.altitude_boundaries_m[0]:.2f} m")  # Base: 42.11 m
```

`ground_pressure_profile` adds a sample at the surface and keeps only the positive original samples at lower pressure. Here, the 1000 hPa sample would be below ground, so the column starts at 999.6525 hPa instead. Using the prepared sample pressures as interfaces gives one layer between each pair of adjacent pressures. The result contains dry air and water vapour; add gas fractions separately if you need gases such as CO2. Record the ERA5 file and the source of the surface inputs in your application. See the [surface input requirements](#prepare-a-pressure-profile-at-the-ground).

## Prepare a pressure profile at the ground

Call `ground_pressure_profile(profile, *, surface_pressure_pa, surface_temperature_k=None, surface_specific_humidity_kg_kg=None)` with collocated surface data. The result has one surface knot followed by the native knots with pressure strictly less than `surface_pressure_pa`. When the surface pressure equals a native pressure, the function uses that native knot unless the caller supplies both surface thermodynamic values. At any other surface pressure, supply both values. Otherwise the function reports the gap to the first above-ground knot. Check whether the gap is small enough to resolve the variation near the ground.

Pass the resulting profile, which retains its sample point, to `hydrostatic_atmosphere` with the first interface at surface pressure and the geometric terrain altitude as `bottom_altitude_m`. Align any gas fractions to the prepared profile, including the surface knot. The ground function does not fetch or derive surface values, verify collocation, convert geopotential to geometric altitude, or check terrain at individual interpolation corners. It cannot recover missing values that already prevented the reader from returning a profile.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
