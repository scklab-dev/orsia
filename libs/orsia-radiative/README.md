# Orsia Radiative

Compute the spectrum leaving an atmospheric column towards an observer. Choose a calculation according to the sources of light you need to include.

| To predict | Use | Check |
| --- | --- | --- |
| Sunlight reflected from a surface with no scattering into the view | [Direct solar reflection](#direct-solar-reflection) | Attenuation on the way down and back up |
| Reflected sunlight plus light scattered by molecules or aerosols | [Scalar solar scattering](#scalar-solar-scattering-in-a-column) | Sensitivity to angular resolution, layer subdivisions and scattering order |
| Emission and reflected thermal radiation in an absorbing atmosphere | [Thermal transfer](#absorption-only-thermal-transfer) | Surface and layer temperatures, emissivity and layer order |

Use one plane-parallel column per surface point. Each layer is horizontally uniform. Supply **vertical optical depths**, bottom layer first. The solver accounts for the viewing and illumination angles. If you already have optical depths, try the [single-layer examples](src/orsia_radiative/README.md). To vary the column by location, use [Orsia Scene](../orsia-scene/README.md#columns).

Each example runs independently with synthetic inputs. The outputs are spectral radiances in W m⁻² sr⁻¹ nm⁻¹ at the two wavelengths of each grid.

## Direct solar reflection

![The same vertical optical depth of 0.30 gives depths of 0.60 for the sunlight and 0.375 for the reflected light.](direct-reflection-paths.svg)

Build a two-layer column from vertical molecular amounts and aligned cross sections for one gas. The rows run from the surface upward. `layer_absorption_optical_depth` sums amount times cross section over the gas axis. The column solver then divides the summed vertical depth by the respective zenith cosine for each path.

```python
import numpy as np

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative.absorption import layer_absorption_optical_depth
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.solar import SolarAngles, radiance

dtype = np.float64
grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([1600, 1650], dtype=dtype))
amounts = np.array([[8e23], [2e23]], dtype=dtype)  # (layer, gas), molecules/m²
# (layer, gas, point), m²/molecule
cross_sections = np.array([[[5e-26, 3e-25]], [[5e-26, 3e-25]]], dtype=dtype)
optics = AtmosphericOptics(
    grid, absorption_depth=layer_absorption_optical_depth(amounts, cross_sections)
)

light = radiance(
    optics,
    irradiance=np.array([0.30, 0.28], dtype=dtype),  # beam-normal, W m⁻² nm⁻¹
    surface_reflectance=np.array([0.25, 0.30], dtype=dtype),
    angles=SolarAngles(60, 36.86989764584402, 0),
)
print(light.density.round(6))  # (point,)
```

The example gives `0.010146` and `0.005043` W m⁻² sr⁻¹ nm⁻¹. At 1650 nm the total vertical depth is 0.30. The sunlight crosses a depth of `0.30 / 0.50` before reflection and the reflected light crosses `0.30 / 0.80` on its way to the observer. The direct radiance is the beam-normal irradiance times the solar zenith cosine, the Lambertian reflectance divided by π, and the exponential attenuation over both legs. Use `irradiance.solar_distance_scale` first if the irradiance is at a reference distance.

## Scalar solar scattering in a column

Pass Rayleigh scattering separately from absorption. `solar.radiance` sums all orders through `max_order`. For convergence checks, `solar.scattering_orders` returns the separate contributions. Row zero is the attenuated direct surface reflection. Later rows include light scattered into the view and the surface reflection of the corresponding diffuse downwelling flux.

```python
import numpy as np

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.solar import ScatteringDiscretization, SolarAngles, scattering_orders

dtype = np.float64
grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([500, 600], dtype=dtype))
optics = AtmosphericOptics(
    grid,
    absorption_depth=np.array([[0.02, 0.01]], dtype=dtype),
    rayleigh_depth=np.array([[0.15, 0.07]], dtype=dtype),
)
orders = scattering_orders(
    optics,
    irradiance=np.array([1.8, 1.7], dtype=dtype),
    surface_reflectance=np.array([0.15, 0.20], dtype=dtype),
    angles=SolarAngles(sun_zenith_deg=30, view_zenith_deg=20, relative_azimuth_deg=90),
    controls=ScatteringDiscretization(max_order=2, angular_order=8, layer_subdivisions=8),
)
print(orders[0].round(6))  # direct, (point,)
print(orders.sum(axis=0).round(6))  # orders 0 through 2, (point,)
```

At 500 nm, including the first two scattering orders raises the radiance from `0.051042` to `0.087921`. At 600 nm the corresponding values are `0.078482` and `0.098153`. Compare results at higher orders before deciding how many orders you need.

`SolarAngles` measures relative azimuth from the outward Sun direction to the outward view. Add 180 degrees when converting an azimuth measured from the incoming photon direction. Supply `aerosol.AerosolOptics` with extinction depth, scattering depth and Henyey-Greenstein asymmetry by layer and point. The solver obtains aerosol absorption from extinction minus scattering. Exclude it from the gas absorption field. For an Ångström aerosol, distribute the column extinction among layers and multiply it by the chosen single-scattering albedo to obtain the scattering depth.

The solver is experimental. Refine angular quadrature, layer subdivisions and maximum order separately; the last row does not bound omitted orders. With Delta-M enabled, all rows are residual orders, including row zero. Without Delta-M, `max_order=0` gives the direct physical term, 1 includes one atmospheric scattering event, and higher orders include multiple scattering. Active scattering requires explicit controls. The solver applies no intensity correction and rejects negative residual orders.

## Absorption-only thermal transfer

`thermal.radiance` includes surface emission, atmospheric emission and the surface reflection of downwelling thermal irradiance. The solver computes that irradiance from the column by angular quadrature and assumes zero incident thermal radiance at the top. Use `thermal.column_terms` to inspect each contribution at the top of the column.

```python
import numpy as np

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative import thermal

dtype = np.float64
grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([9000, 11000], dtype=dtype))
optics = AtmosphericOptics(
    grid, absorption_depth=np.array([[0.20, 0.50], [0.10, 0.20]], dtype=dtype)
)
state = dict(
    layer_temperatures_k=np.array([280, 260], dtype=dtype),  # bottom to top
    surface_temperature_k=300,
    surface_emissivity=np.array([0.95, 0.90], dtype=dtype),
    view_zenith_cosine=0.8,
)
terms = thermal.column_terms(optics, **state)
print("surface:", terms.surface.density)
print("atmosphere:", terms.atmosphere.density)
print("reflected:", terms.reflected.density)
print("total:", thermal.radiance(optics, **state).density)  # (point,)
```

The total is about `0.008319` at 9000 nm and `0.007381` at 11000 nm. At 11000 nm the atmosphere contributes about as much as the surface. The calculation assumes local thermodynamic equilibrium in isothermal layers and excludes scattering.

## Prepare optical depths and irradiance

- **Fixed cross sections.** `absorption.fixed_table_absorption` returns `AtmosphericOptics` directly. It matches whole-gas fixed tables to a `LayerAtmosphere` by species, layer interfaces, pressure, temperature and exact spectral points. Verify any broadening conditions absent from the tables. Use `layer_absorption_optical_depth` when you have already checked alignment. The array function accepts `Dual` directions in the amounts, the cross sections, or both.
- **Water continuum.** `absorption.layer_water_continuum_optical_depth` multiplies [continuum coefficients](../orsia-spectroscopy/README.md#evaluate-the-mt_ckd-43-water-continuum) in m⁵ per molecule squared by their matching [density-product integrals](../orsia-atmosphere/README.md#when-you-know-the-boundary-altitudes) in molecule squared per m⁵. Use `float64` if the factors exceed the `float32` range. Add the depths to local-line depths whose convention excludes that continuum.
- **Scattering and aerosol.** `scattering.rayleigh_optical_depth` and `scattering.angstrom_optical_depth` evaluate prescribed reference laws. `aerosol.lognormal_aerosol_optics` uses a caller-supplied spherical Mie calculation to return relative extinction, single-scattering albedo and scattering-weighted asymmetry for an external mixture. Specify the reference wavelength, aerosol amount and vertical allocation.
- **Solar input.** For a local LISIRD CSV, install `orsia-data[solar]` and import `open_lisird` or `read_lisird_solar_irradiance_spectrum` from `orsia_data.products.lisird`. Both preserve supplied uncertainty and bandwidth. For interval selection, provide the reference distance in astronomical units to `open_lisird`. Its `solar_irradiance` method returns a `SolarSelection`. The result pairs the selected `SolarIrradianceSpectrum` with `reference_distance_au`. Check `selection.spectrum.wavelengths_nm` for the actual support within the requested closed interval. `irradiance.solar_distance_scale` returns the inverse-square multiplier for the scene distance.

## Spectral units and averaging

Column calls accept wavelength in nm or wavenumber in cm⁻¹. Radiance is in W m⁻² sr⁻¹ per unit of the spectral coordinate. Use `SpectralRadiance.to_coordinate` to reverse point order and apply the spectral density Jacobian to values and directions without crossing sampling gaps. Optical depths reorder with the coordinate without density scaling. Keep all arrays aligned on the spectral grid and use a common `float32` or `float64` dtype.

For a [band mean](../orsia-foundations/README.md#band-means), use `orsia_foundations.bands.BandResponse`. For an exposure with a fixed column and several air masses, use `extinction.exposure_mean_radiance`. It attenuates at each air mass before averaging the radiances with the supplied weights.

## Prepare optics before transfer

`orsia_radiative.preparation.prepare_optics` assembles a float64 `AtmosphericOptics` column without choosing a transfer solver. It evaluates `LineAbsorption` references at the receiving column's pressure and temperature. A fixed whole-gas table must match the layer interfaces, pressure, temperature, spectral points, breaks and coverage. Check that the broadening assumptions match as well. Do not select fixed and dynamic coefficients for the same species.

If any layer contains water vapour, choose the water absorption inputs to match the model:

- **`water="lines_only"`.** Supply a fixed water table or water lines with `line_convention="truncated"`. Neither requires density-product integrals.
- **`water=MTCKDWater(...)`.** Supply water lines with [the `mt_ckd_local` convention](../orsia-spectroscopy/README.md#evaluate-hitran-line-cross-sections) in `lines`. Pass the continuum reference and [density-product integrals](../orsia-atmosphere/README.md#prepare-water-continuum-inputs) in `MTCKDWater`. Set `WaterDensityProducts.column` to the same `LayerAtmosphere` instance you pass to `prepare_optics`. If you omit the products or use a copy of the column, `prepare_optics` raises `ValueError`. Radiative adds the continuum once after summing the selected isotopologues.

For a dry column, choose a water model but omit water lines and density products. `MTCKDWater` is incompatible with a fixed water table even for a dry column.

## Differentiate the transfer

Use `orsia_foundations.forwarddiff` to seed directions or compute a Jacobian, including after band weighting. In solar columns, the active fields can be gas absorption, Rayleigh depth, aerosol extinction, aerosol scattering, aerosol asymmetry and surface reflectance. In thermal transfer, absorption, layer and surface temperatures and emissivity can be active. When the source radiance in each layer is known, `orsia_radiative.schwarzschild` takes vertical extinction depths, a viewing zenith cosine, layer source functions and lower-boundary radiance. Depths, source functions and boundary radiance can carry directions. The grid, illumination, geometry and discretization remain fixed, as do the upstream Mie calculation and cross sections in fixed-table absorption. At a physical bound, the derivative applies to admissible one-sided perturbations. A zero-valued Rayleigh or aerosol scattering field with a nonzero direction requires scattering controls.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
