# Orsia Scene

## Incident radiance

Build a pupil radiance field with `solar_radiance`, `thermal_radiance` or `sum_radiance` from `orsia_scene.radiance`. Each field evaluates a `PupilRay` from Foundations at one elapsed SI time and a vector of positive vacuum wavelengths in nm. It returns densities in W m⁻² sr⁻¹ nm⁻¹, in the requested order including duplicates, or a status for the entire query. Scene does not need an instrument or exposure calendar.

## Columns

The caller supplies a provider that locates the ray in its scene and returns `SolarSceneColumn` or `ThermalSceneColumn` on the provider's calculation grid. The provider owns the local reference frame, the epoch and the identification of missing geometry and scene properties. Pass one explicit `ScatteringDiscretization` to `solar_radiance`. Scene snapshots the beam-normal irradiance table, samples it at the calculation grid, converts spectral density if needed and scales by the squared ratio of reference to local Sun distance. The solver receives the provider's relative azimuth and the original controls. Thermal columns use absorption-only optics and temperatures in kelvins.

The returned spectrum uses the column's `float32` or `float64` precision. Scene converts computed spectral densities to units per nm, then interpolates between adjacent computed wavelengths in each segment. It does not extrapolate or fill gaps. A provider can return `"zero"` when the entire contribution is known to vanish, or a `RadianceStatus` when a necessary input is missing. In particular, an established shadow eliminates direct illumination but not necessarily diffuse radiation; a ray missing the ground is not necessarily dark in the thermal channel.

## Surface reflectance

`ReflectanceMap` in `orsia_scene.surface` supplies dimensionless reflection factors for the direct solar calculation. Call `reflectance(point, t_s, geometry, lambda_nm)` with the common impact point of the `SolarPathGeometry` paths in local xyz metres, elapsed SI seconds and a vector of positive vacuum wavelengths in nm. The returned vector preserves the order, repetitions and `float32` or `float64` precision of the query.

Use `SyntheticSurface` for a known, spatially uniform spectrum. Supply increasing vacuum wavelengths in nm and aligned reflectances in `[0, 1]`. The surface retains read-only snapshots and interpolates linearly over the closed interval between the first and last samples.

For `ReconstructedSurface`, supply a tuple of `BandInput` objects, a spectral model, a directional model and the `LocalSceneFrame` of the paths. Each band snapshots the dimensionless values, the application-selected validity mask and the physical `BandResponse` from Foundations. Keep the product identifiers, dates and [reading provenance](../orsia-data/README.md#surface-reflectance) in the application. Each band retains its own `RasterGrid`. Geometry converts the impact to WGS84 coordinates and finds the containing cell on each grid using half-open pixel bounds. Reconstruction requires a valid cell in every band.

The spectral model receives the responses once and returns a function of the sampled band values and requested wavelengths. The supplied `linear_at_centroids` model computes a centroid in nm for each band as `sum(w * lambda_nm) / sum(w)`, where `w` contains the response coefficients including trapezoidal quadrature. It assigns each band mean to its centroid, sorts by centroid and interpolates linearly between consecutive centroids in `float64`. The model requires at least two bands with distinct centroids. It approximates the spectrum between bands and does not resolve structure within a band.

Both surfaces require a directional model that receives the interpolated spectrum and path geometry. `lambertian` returns the spectrum unchanged. Keep custom models stable and free of I/O. Use `validity` to restrict the surface to a closed `TimeInterval` at the scene epoch. The default `None` assumes a static surface at every finite time. The application chooses this support independently of acquisition dates.

If the time or impact lies outside support, the surface returns `OUTSIDE_SPATIOTEMPORAL_SUPPORT`. A masked sample or a final factor outside `[0, 1]` gives `MISSING_SURFACE` without clipping. A query outside the interpolation interval gives `OUTSIDE_SPECTRAL_SUPPORT`. Each status applies to the whole query. Inconsistent impact coordinates or invalid input axes raise `ValueError`.

## Native raster scenes

Use `orsia_scene.radiance.sample_table` to request point values from a `TabulatedPupilRadiance` or combine it with other fields. It interpolates within each segment in the native coordinate before converting density to W m⁻² sr⁻¹ nm⁻¹. At a shared endpoint it uses the segment with the higher native coordinates. Gaps remain unavailable. The adapter retains the original table provider for instrument integration.

Use `orsia_scene.raster.raster_radiance` when a static `RasterGrid` contains one entrance-pupil spectrum per cell. Supply a rectangular `(row, column)` sequence of native spectral tables, explicit `"zero"` entries or availability codes. For each `PupilRay`, Geometry finds the first contact on the selected ellipsoid or terrain, then locates the hit in the raster's own CRS and affine grid. The field returns the containing cell's value without spatial interpolation. A miss or out-of-map hit returns `OUTSIDE_SPATIOTEMPORAL_SUPPORT`; unresolved terrain returns `MISSING_SURFACE`.

For a map of surface properties rather than radiance, use `orsia_scene.raster.raster_cell_at` in the column provider. The returned function uses the same contact and indexing rules and gives the native indices or a status. To integrate the resulting field over an instrument's angular support and exposure, see [Instrument exposure integration](../orsia-instrument/README.md#exposure-integration).

## Composition and concurrent calls

`sum_radiance` adds one or more physically distinct fields on the same query. It does not replace a missing term with zero. It accumulates in `float64` and returns the widest dtype of the contributions. For instrument integration, the sum exposes each contribution separately through `orsia_foundations.radiometry.HasRadianceTerms`. This preserves native segments even when the terms have different grids, spectral coordinates or pointwise providers. Independent calls have their own working arrays; share a field between threads only if all injected providers can safely serve concurrent calls.

Use the optional `time_breaks` argument of `solar_radiance`, `thermal_radiance` or `solar_direct_radiance` when the providers have a declared epoch or fixed temporal breaks. Supply `PupilTimeBreaks` from `orsia_foundations.radiometry`. `sum_radiance` checks that all declared epochs match and exposes the sorted union of declared breaks. Static raster fields declare no time breaks.

## Prepared solar scenes

Use `PreparedSolarScene` from `orsia_scene.solar` for direct reflection with a fixed parallel solar beam. Supply a `LocalSceneFrame` and a closed `TimeInterval` for the whole scene. An optional `LocalTerrain` must already use the same Cartesian axes and heights. Convert orthometric heights to the required vertical reference before building this terrain. Without terrain the lowest atmospheric interface defines the reflecting plane.

Construct `LayeredExtinction` from increasing interface heights in metres and `AtmosphericOptics` from Radiative. The optics must supply vertical depths on those layers, bottom first, on a vacuum nm grid. Use the atmospheric and radiative models selected by the application to construct the depths from thermodynamic profiles and composition. A single column optical depth does not specify the layers or the spectrum.

For each layer, Scene adds absorption, Rayleigh and aerosol extinction depths where supplied and divides by the layer thickness. This background is horizontally uniform. To add a local perturbation, pass an `excess` function that evaluates additional extinction in m⁻¹ at the requested local points, elapsed time and spectral grid. It must distinguish known zero from missing support. Select `samples_per_segment` for the variation along both paths.

Supply `Illumination` with the local unit direction to the Sun, the actual distance in metres, a beam-normal spectrum and its reference distance in metres. Preparation snapshots the numerical inputs and samples the distance-scaled irradiance once. The scene evaluates its `ReflectanceMap` at the impact on the atmospheric grid. It computes the direct term on that grid, then samples the resulting radiance in the requested order. The model uses the directional reflection factor divided by π. Shadows cancel only the direct term. Use `sum_radiance` for independent contributions, and avoid counting direct reflection twice.

Use `spectrum(ray, t_s, lambda_nm)` for point queries. For integration, pass the scene itself to each instrument's `Acquisition.charge`. The instrument calls `tabulated_spectrum(ray, t_s)` and integrates the piecewise-linear radiance on the atmosphere grid, including its knots and gaps. Features absent from this grid remain unresolved.

For a joint retrieval, supply the application’s predictors and their Jacobians to [`orsia_inverse.blocks.fit_blocks`](../orsia-inverse/README.md#fit-local-and-shared-parameters). Keep injected functions stable and free of file or provider access. Record their parameters, the scene interval, spatial frame, spectral grid and integration controls with the simulation. The [integration tests](../../tests/test_prepared_solar.py) exercise two filters and a fit of local reflectances with shared atmospheric attenuation.

## Direct solar reflection on two paths

`orsia_scene.direct.solar_direct_radiance` takes three providers for geometry, the reflecting surface and atmospheric extinction. They use the same local coordinate axes and epoch. Use `orsia_geometry.geolocation.paths.flat_reflection_paths` for a horizontal surface. It transforms the ITRF pupil ray, splits the outward solar and viewing paths at the configured boundaries, and ends the viewing path at the pupil or the top of the atmosphere, whichever comes first. For local relief, use `terrain_reflection_paths` with heights in the same Cartesian frame as the extinction field. Geometry uses the first facet hit, computes the incidence cosine from that facet, and checks for terrain blockage along the solar leg. Both path constructors use the same atmospheric boundaries. In the geometry provider, translate `MISS` and `SHADOW` to `"zero"`. Translate `UNKNOWN_SURFACE` to `RadianceStatus.MISSING_SURFACE` and `UNKNOWN_ILLUMINATION` to `RadianceStatus.UNKNOWN_ILLUMINATION`. Scene bypasses the surface and extinction providers for these outcomes.

Scene evaluates the extinction in m⁻¹ at the Gauss nodes of each segment. For each path, `slant_optical_depths` sums the extinction at each node multiplied by the node's quadrature weight in metres. The extinction provider supplies the background across both paths, including outside a local excess. A constant segment needs one node; refine the number for a varying field. Radiative multiplies the direct incident irradiance by the Lambertian reflection factor and by `exp(-tau_sun - tau_view)`. Both depths already contain the path geometry. The result excludes diffuse light.
