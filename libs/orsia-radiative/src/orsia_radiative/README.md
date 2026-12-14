# Orsia Radiative: start with a single layer

Use these two cases to check how to supply optical depth and interpret a radiance spectrum. If you have gas amounts and cross sections instead, [build a multilayer column](../../README.md#direct-solar-reflection) first.

The solar and thermal solvers use one plane-parallel atmospheric column at the surface point. Each row gives the vertical optical depth of a layer, from the surface upward. The solver uses the zenith angle of each propagation direction to obtain the depth the light crosses in that layer.

`SpectralRadiance` keeps the spectral grid with its `.density`: W m⁻² sr⁻¹ per nm of vacuum wavelength or per cm⁻¹ of wavenumber. Optical depths are dimensionless. Keep all spectra on the same points and use the grid's `np.float32` or `np.float64` dtype for the input arrays. To change spectral coordinates, call `SpectralRadiance.to_coordinate` so the density changes units along with the grid.

Each Python block below runs independently, without data files. Save one as `example.py` in the repository root and run `devbox run -- just python example.py` in the [development environment](../../../../DEVELOPMENT.md#environment).

## How much reflected sunlight reaches the observer?

At 1650 nm the vertical depth is 0.30. The Sun-to-surface path has zenith cosine 0.50, so its depth is 0.60. The shorter surface-to-observer path has cosine 0.80 and depth 0.375. The first path attenuates the illumination reaching the surface; the second attenuates the reflection reaching the observer. The solar cosine also projects the beam-normal irradiance onto the surface.

![The column solver derives optical depths of 0.60 toward the Sun and 0.375 toward the observer from a vertical depth of 0.30.](../../direct-reflection-paths.svg)

```python
import numpy as np

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative import solar
from orsia_radiative.column import AtmosphericOptics

grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([1600, 1650], dtype=np.float64))
vertical = np.array([[0.05, 0.30]], dtype=np.float64)  # (layer, point), absorption only
sun = np.array([0.30, 0.28], dtype=np.float64)  # W m⁻² nm⁻¹ at the scene
albedo = np.array([0.25, 0.30], dtype=np.float64)
angles = solar.SolarAngles(
    sun_zenith_deg=60, view_zenith_deg=np.degrees(np.arccos(0.8)), relative_azimuth_deg=0
)
column = solar.radiance(
    AtmosphericOptics(grid, absorption_depth=vertical),
    angles=angles,
    irradiance=sun,
    surface_reflectance=albedo,
)
print(column.density.round(6))  # [0.010146 0.005043]
```

If you need light **scattered into the view** from a column, supply Rayleigh or aerosol scattering and explicit `ScatteringDiscretization` controls to `solar.radiance`. The experimental scalar solver sums through the requested order. [`solar.scattering_orders`](../../README.md#scalar-solar-scattering-in-a-column) exposes each contribution; the final retained order does not bound the omitted light.

## Which thermal sources reach the observer?

An absorbing atmosphere in local thermodynamic equilibrium emits at each layer's temperature. An opaque Lambertian surface emits at its own temperature and reflects a fraction of the downwelling thermal irradiance. `thermal.column_terms` reports these contributions **after** propagation to the observer. Here a single 265 K layer is transparent at 10 µm and absorbing at 11 µm, above a 300 K surface.

```python
import numpy as np

from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_radiative import thermal
from orsia_radiative.column import AtmosphericOptics

grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([10000, 11000], dtype=np.float64))
column = AtmosphericOptics(grid, absorption_depth=np.array([[0.0, 0.7]], dtype=np.float64))
state = dict(
    layer_temperatures_k=np.array([265.0], dtype=np.float64),
    surface_temperature_k=300.0,
    surface_emissivity=np.full(2, 0.9, dtype=np.float64),
    view_zenith_cosine=1.0,
)
terms = thermal.column_terms(column, **state)
total = thermal.radiance(column, **state).density
np.testing.assert_allclose(
    total, terms.surface.density + terms.atmosphere.density + terms.reflected.density
)
print(total.round(7))  # [0.0089316 0.0071503] W m⁻² sr⁻¹ nm⁻¹
```

At 10 µm only surface emission reaches the observer: the layer neither emits nor attenuates, and the model assumes no incoming thermal light at the top. At 11 µm all three terms contribute. The thermal solver excludes scattering.

## Use the spectrum

To compare with a band measurement, [average the density over the band response](../../../orsia-foundations/README.md#band-means). For a sensor simulation, [supply a column for each viewing direction](../../../orsia-scene/README.md#columns). Keep the same spectral coordinates, units and layer order when moving from this example to your own data.
