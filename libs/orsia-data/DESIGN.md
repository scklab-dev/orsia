# Orsia Data design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Physical quantities with explicit coverage

An operational processor needs atmospheric conditions at an observation time and location. An instrument study may need to hold those conditions fixed while changing the instrument model. `orsia-data` lets both consumers request a [physical quantity](README.md#choose-a-quantity) through the same interface. A weather reader can interpolate within its coverage. A [fixed profile source](src/orsia_data/sources/atmosphere.py) reuses the result for a matching UTC instant and site, comparing longitudes modulo $360^\circ$.

[Acquisition](README.md#acquire-a-product) selects and transfers products. Offline readers interpret the product's units, grids and missing values. This separation lets a processor change a selection without repeating a transfer. The application chooses the product and calibration, records their provenance and decides whether the returned support is sufficient. A window of native samples can cover only part of the requested interval, whereas a calculation that needs interpolation also requires neighbouring samples.

## Class relationships

### Interchangeable sources

A caller that needs a pressure profile can use a fixed sample or an adapter to a product. All three expose `pressure_profile`. Their inspection and acquisition requirements differ, so the protocol only describes the quantity request. The other source families follow the same division.

Solid arrows point to objects retained through the named fields. A dashed line with a hollow triangle points to a protocol the class implements.

![Fixed and product sources implement the pressure profile protocol.](design/profiles.svg)

The same distinction applies to composition, surface fields and optical quantities. Each provider can satisfy the corresponding protocol without inheriting from its fixed counterpart.

![Adapters and fixed sources implement the composition and surface protocols.](design/fields.svg)

A column grid keeps the physical property separate from the forecast grid that locates it. This lets several properties share a coordinate convention.

![A fixed optical source keeps the property with its forecast grid.](design/columns.svg)

## Scientific algorithms

### Atmospheric fields at a site

[ERA5 and CAMS EGG4 sampling](src/orsia_data/products/atmosphere/cds_ads_netcdf.py) uses the requested UTC instant $t$, latitude $\phi$ and longitude $\lambda$ in degrees. Each profile retains its native pressure levels. The reader selects adjacent knots on each of the three interpolation axes, whether the axis increases or decreases. For a coordinate $x$ between $x_0$ and $x_1$, the weights are

$$
\alpha=\frac{x-x_0}{x_1-x_0},\qquad (w_0,w_1)=(1-\alpha,\alpha).
$$

An exact knot takes unit weight and requires only that sample. The reader tries an equivalent longitude offset by $360^\circ$ if necessary and preserves the requested longitude in the result. It rejects extrapolation and does not interpolate across the longitude seam.

Before averaging, the reader checks the selected packed values $u$ for missing codes, nonfinite values and declared range violations. With packing scale $s$, offset $b$ and unit conversion factor $f$, the physical samples are $X=f(su+b)$. The reader validates these samples before interpolation so that a plausible average cannot hide an invalid neighbour. At pressure level $k$ the result is

$$
\hat X_k=\sum_{i,j,l}w_i(t)\,w_j(\phi)\,w_l(\lambda)\,X_{ijkl},
$$

where the indices run over the selected time, latitude and longitude knots. Decoding, weights and accumulation use the requested `float32` or `float64` precision. The output vectors follow decreasing pressure in Pa, with all fields reordered together. ERA5 surface pressure (Pa) and geopotential ($\mathrm{m^2\,s^{-2}}$) use the same sum without the pressure index. Surface pressure can differ from the highest sampled pressure.

[ERA5](src/orsia_data/products/atmosphere/era5.py) supplies positive temperature in K and specific humidity $0\le q<1$ in kg of water vapour per kg of moist air. [EGG4](src/orsia_data/products/atmosphere/cams.py) supplies nonnegative carbon dioxide or methane mass per unit **dry** air mass, with the species molar mass. Preserving the denominator lets [Orsia Atmosphere](../orsia-atmosphere/README.md#build-a-column-from-era5) convert each quantity on its own basis.

### Forecast cycles and native grids

[GFS and IFS profiles](src/orsia_data/products/atmosphere/forecast.py) require a unique forecast cycle $t_c$ and lead $\Delta t$ satisfying $t_c+\Delta t=t$. When cycles overlap, the caller must select one. Temperature and specific humidity must have matching pressure levels. The reader uses only the horizontal weights in the preceding sum. On a regular global longitude grid with $n$ samples and $n|\Delta\lambda|\simeq360^\circ$, the last and first columns are neighbours. Regional grids restrict the search to their sampled extent.

[CAMS aerosol optics](src/orsia_data/products/atmosphere/aerosol.py) also requires an exact match for the requested valid time and a single cycle. At $550$ nm it returns native `float64` arrays in `(latitude, longitude)` scan order. Each property retains its own GRIB bitmap, or an all-valid mask when the bitmap is absent. Masked samples become `NaN`. Valid samples must be finite and satisfy

$$
\tau\ge0,\qquad 0\le\omega_0\le1,\qquad -1\le g\le1,
$$

where $\tau$ is optical depth, $\omega_0$ single-scattering albedo and $g$ the asymmetry factor. A valid zero optical depth therefore remains distinguishable from a missing observation.

[RFM reference profiles](src/orsia_data/products/atmosphere/rfm.py) describe an altitude grid without a weather time or site. For each level the reader converts height, pressure and each gas volume fraction as follows:

$$
z_{\mathrm m}=10^3 z_{\mathrm{km}},\qquad p_{\mathrm{Pa}}=100p_{\mathrm{hPa}},\qquad x=10^{-6}x_{\mathrm{ppmv}}.
$$

Height must increase, positive pressure must decrease, temperature in K must be positive and each fraction must lie in $[0,1]$. The reader preserves the independent gas tabulations without forcing their sum to one.

### Reflectance and terrain windows

The [Sentinel-2 L2A reader](src/orsia_data/products/sentinel2.py) selects a unique local native image by band and, when needed, tile. For processing baseline `05.11`, let $D$ be a pixel code, $o_b$ the band's `BOA_ADD_OFFSET` and $Q>0$ the product's `BOA_QUANTIFICATION_VALUE`. The validity flag $v$ and dimensionless `float32` reflectance $\rho$ are

$$
v=(D\ne0)\land(D\ne65535),\qquad
\rho=\begin{cases}(D+o_b)/Q & v,\\ \mathrm{NaN} & \text{otherwise}.\end{cases}
$$

The mask excludes missing and saturated pixels. The reader leaves cloud screening to the caller and preserves valid values outside $[0,1]$. A supplied spectral response stays associated with the band. The central wavelength alone cannot determine that response.

For a grid with upper-left corner $(x_0,y_0)$ and signed column and row increments $(\Delta x,\Delta y)$, a window starting at row $r_0$ and column $c_0$ has corner $(x_0+c_0\Delta x,y_0+r_0\Delta y)$. Sentinel-2 uses nonempty, in-bounds slices with unit step and exclusive stops. The window grid locates the returned samples; the metadata retains the full band grid.

[Copernicus terrain acquisition](src/orsia_data/acquisition/terrain.py) selects nominal one-degree tiles with positive-area intersection, including across the antimeridian. The [local reader](src/orsia_data/products/copernicus_dem.py) instead selects points on one tile. It derives the corner from the GeoTIFF tie point using a half-pixel offset, so the WGS84 sample coordinates in degrees are

$$
\lambda_c=x_0+(c+1/2)\Delta x,\qquad \phi_r=y_0+(r+1/2)\Delta y,\qquad \Delta y<0.
$$

The window contains the centres inside the closed, non-wrapping west, south, east and north bounds. An empty selection or unknown vertical reference fails. Heights are `float32` metres relative to EGM2008. Nonfinite heights and declared no-data values receive a false mask and `NaN`.

### Spectral samples, lines and interpolation knots

[LISIRD solar selection](src/orsia_data/sources/solar.py) takes a closed positive wavelength interval $[a,b]$ in nm. For native wavelengths $\lambda_i$ it retains indices $I=\{i:a\le\lambda_i\le b\}$ in order. The same selection applies to irradiance and optional uncertainty in $\mathrm{W\,m^{-2}\,nm^{-1}}$, and to optional bandwidth in nm. Selection requires at least one sample, a known reference distance in astronomical units and any requested uncertainty. It leaves irradiance at that distance and supplies no interpolated endpoints.

[HITRAN and AER line readers](src/orsia_data/products/spectroscopy.py) use the molecule, local isotopologue and a declared closed line-centre interval in $\mathrm{cm^{-1}}$. They keep matching records and sort stably by increasing centre. Strict HITRAN selection also rejects any record outside the declaration. The reader rejects selected coupled AER lines unless the caller explicitly requests the independent-line approximation. A [line catalogue](src/orsia_data/sources/spectroscopy.py) accepts a subinterval only within its declared coverage. An empty result there is valid: the first and last observed lines cannot establish completeness.

For MT_CKD water continuum coefficients, the requested interval $[a,b]$ in vacuum wavenumber must have [four-knot interpolation support](../orsia-spectroscopy/src/orsia_spectroscopy/continuum.py). For $n$ increasing knots $\nu_0,\ldots,\nu_{n-1}$ in $\mathrm{cm^{-1}}$, require $\nu_1\le a\le b\le\nu_{n-2}$. The left-node index and inclusive returned index range are

$$
j(x)=\min\!\left(n-3,\max\{i:\nu_i\le x\}\right),\qquad I=\{j(a)-1,\ldots,j(b)+2\}.
$$

The reader keeps the self and foreign coefficients and the self temperature exponent at those knots. It converts reference pressure from hPa to Pa and retains the reference temperature and supplied temperature range in K. [Orsia Spectroscopy](../orsia-spectroscopy/README.md) evaluates the continuum.

### Partition sums and fixed layer cross sections

The [spectroscopy readers](src/orsia_data/products/spectroscopy.py) preserve tabulated partition sums at their temperature knots. For TIPS sampling, the supplied knots must bracket $296$ K. The reader calls HAPI's `partitionSum` at each knot for the chosen molecule, isotopologue and version. It multiplies the molecular mass in atomic mass units by the atomic mass constant to obtain kg per molecule.

A [fixed cross-section table](README.md#fixed-layer-cross-sections) pairs $L+1$ increasing height interfaces in metres with $L$ rows in bottom-first order. Row $k$ retains the file's positive temperature $T_k$ in K, pressure $p_k$ in Pa and nonnegative cross sections $\sigma_{kj}$ in $\mathrm{m^2}$ per molecule at wavenumbers $\nu_j$ in $\mathrm{cm^{-1}}$. The interface dtype sets the output precision. The reader checks the array shapes and values; the caller must verify that the tabulated conditions apply to those layers.

### SGP4 mean elements by epoch

[GP OMM JSON and two-line element records](src/orsia_data/products/orbits.py) supply angles in degrees and mean motion in revolutions per day. The reader converts angles to radians. Let $m,m_1,m_2$ denote the stored mean motion, half its first derivative and one sixth of its second derivative in the corresponding day-based units. With $D=86400$ seconds per day, the outputs in $\mathrm{rad\,s^{-1}}$, $\mathrm{rad\,s^{-2}}$ and $\mathrm{rad\,s^{-3}}$ are

$$
n=\frac{2\pi m}{D},\qquad \dot n=\frac{2\,(2\pi)m_1}{D^2},\qquad \ddot n=\frac{6\,(2\pi)m_2}{D^3}.
$$

For two-line elements, years `57` through `99` refer to 1957 through 1999 and `00` through `56` to 2000 through 2056. The fractional day count starts at one on January 1 UTC. The [catalogue](src/orsia_data/sources/orbits.py) requires exactly one record with the requested NORAD identifier and an epoch in the closed UTC interval. Duplicate records remain separate matches. [Orsia Geometry](../orsia-geometry/README.md#local-orbital-elements) propagates the selected elements.

## Public API by module

[Quantities and selection errors](#quantities-and-selection-errors) · [Local atmospheric products](#local-atmospheric-products) · [Other local products](#other-local-products) · [Transfers and catalogues](#transfers-and-catalogues) · [Image providers](#image-providers) · [Weather and reference data providers](#weather-and-reference-data-providers)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_data`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The table lists re-exported objects and the submodules available through `acquisition`.

| Import path | Additional exports |
| --- | --- |
| [`orsia_data.acquisition`](src/orsia_data/acquisition/__init__.py) | `atmosphere`, `imagery`, `orbits`, `solar`, `spectroscopy`, `stac`, `terrain`, `transfer` |
| [`orsia_data.acquisition.atmosphere`](src/orsia_data/acquisition/atmosphere/__init__.py) | `download_cams`, `download_era5`, `download_gfs`, `download_ifs`, `download_mipas_profile`, `gfs_valid_time` |
| [`orsia_data.acquisition.imagery`](src/orsia_data/acquisition/imagery/__init__.py) | `CdseAuth`, `CdseClient`, `EarthdataAuth`, `EarthdataClient`, `download_cdse`, `download_earthdata`, `earthdata_links`, `search_earthdata`, `search_sentinel2_l2a` |
| [`orsia_data.acquisition.spectroscopy`](src/orsia_data/acquisition/spectroscopy/__init__.py) | `download_hitran_lines`, `download_mt_ckd_water_continuum` |
| [`orsia_data.acquisition.stac`](src/orsia_data/acquisition/stac/__init__.py) | `LocatedItem`, `ResolvedAsset`, `StacClient`, `asset_href`, `read_document`, `read_item`, `resolve_asset`, `select_assets` |
| [`orsia_data.products.atmosphere`](src/orsia_data/products/atmosphere/__init__.py) | `ForecastSource`, `ERA5PressureSource`, `ERA5SurfaceSource`, `EGG4Source`, `CAMSOpticsSource`, `RFMSource`, `ForecastField`, `ReanalysisInventory`, `AerosolOpticsField`, `read_cams_aerosol_optics`, `sample_cams_egg4_gas_profile`, `sample_era5_thermodynamic_profile`, `sample_era5_surface_fields`, `sample_forecast_thermodynamic_profile`, `read_rfm_profile` |

### Quantities and selection errors

[`errors`](src/orsia_data/errors.py) · [`sources.atmosphere`](src/orsia_data/sources/atmosphere.py)

![Quantities and selection errors: MissingCapability, AmbiguousSelection, InconsistentProduct, ForecastGrid, SurfaceQuantity, ColumnProperty, SurfaceSample, ColumnOpticsGrid, FixedPressureSource, FixedCompositionSource, FixedSurfaceSource.](design/api-quantities-and-selection-errors.svg)

[`sources.atmosphere`](src/orsia_data/sources/atmosphere.py) · [`sources.orbits`](src/orsia_data/sources/orbits.py) · [`sources.reflectance`](src/orsia_data/sources/reflectance.py)

![Quantities and selection errors: FixedColumnOpticsSource, FixedAltitudeSource, PressureProfileSource, CompositionSource, SurfaceFieldSource, ColumnOpticsSource, AltitudeReferenceSource, OrbitalElementSource, OrbitCatalogue, sources.reflectance.](design/api-quantities-and-selection-errors-2.svg)

[`sources.reflectance`](src/orsia_data/sources/reflectance.py) · [`sources.solar`](src/orsia_data/sources/solar.py) · [`sources.spectroscopy`](src/orsia_data/sources/spectroscopy.py)

![Quantities and selection errors: BandMetadata, SurfaceReflectanceBand, SolarSelection, SolarSource, SolarSamples, LineRequest, LineSource, LineCatalogue, WaterContinuumSource, WaterContinuum.](design/api-quantities-and-selection-errors-3.svg)

[`sources.terrain`](src/orsia_data/sources/terrain.py)

![Quantities and selection errors: ElevationWindow, ElevationSource.](design/api-quantities-and-selection-errors-4.svg)

### Local atmospheric products

[`products.atmosphere.sources`](src/orsia_data/products/atmosphere/sources.py) · [`products.atmosphere.cds_ads_netcdf`](src/orsia_data/products/atmosphere/cds_ads_netcdf.py)

![Local atmospheric products: ForecastSource, ERA5PressureSource, ERA5SurfaceSource, EGG4Source, CAMSOpticsSource, RFMSource, products.atmosphere.cds_ads_netcdf, ReanalysisInventory.](design/api-local-atmospheric-products.svg)

[`products.atmosphere.era5`](src/orsia_data/products/atmosphere/era5.py) · [`products.atmosphere.cams`](src/orsia_data/products/atmosphere/cams.py) · [`products.atmosphere.grib`](src/orsia_data/products/atmosphere/grib.py) · [`products.atmosphere.forecast`](src/orsia_data/products/atmosphere/forecast.py) · [`products.atmosphere.aerosol`](src/orsia_data/products/atmosphere/aerosol.py) · [`products.atmosphere.rfm`](src/orsia_data/products/atmosphere/rfm.py)

![Local atmospheric products: products.atmosphere.era5, products.atmosphere.cams, products.atmosphere.grib, ForecastField, products.atmosphere.forecast, products.atmosphere.aerosol, AerosolOpticsField, products.atmosphere.rfm.](design/api-local-atmospheric-products-2.svg)

### Other local products

[`products.copernicus_dem`](src/orsia_data/products/copernicus_dem.py) · [`products.sentinel2`](src/orsia_data/products/sentinel2.py) · [`products.orbits`](src/orsia_data/products/orbits.py) · [`products.lisird`](src/orsia_data/products/lisird.py) · [`products.spectroscopy`](src/orsia_data/products/spectroscopy.py)

![Other local products: products.copernicus_dem, CopernicusDEM, products.sentinel2, Sentinel2L2A, products.orbits, products.lisird, products.spectroscopy.](design/api-other-local-products.svg)

### Transfers and catalogues

[`acquisition.transfer`](src/orsia_data/acquisition/transfer.py) · [`acquisition.http`](src/orsia_data/acquisition/http.py) · [`acquisition.stac.catalog`](src/orsia_data/acquisition/stac/catalog.py) · [`acquisition.stac.assets`](src/orsia_data/acquisition/stac/assets.py) · [`acquisition.stac.client`](src/orsia_data/acquisition/stac/client.py) · [`acquisition.stac.transport`](src/orsia_data/acquisition/stac/transport.py)

![Transfers and catalogues: acquisition.transfer, JsonSession, acquisition.stac.catalog, LocatedItem, acquisition.stac.assets, ResolvedAsset, StacClient, BoundedStacIO.](design/api-transfers-and-catalogues.svg)

### Image providers

[`acquisition.imagery.catalogue`](src/orsia_data/acquisition/imagery/catalogue.py) · [`acquisition.imagery.cdse.auth`](src/orsia_data/acquisition/imagery/cdse/auth.py) · [`acquisition.imagery.cdse.client`](src/orsia_data/acquisition/imagery/cdse/client.py) · [`acquisition.imagery.cdse.odata`](src/orsia_data/acquisition/imagery/cdse/odata.py) · [`acquisition.imagery.cdse.stac`](src/orsia_data/acquisition/imagery/cdse/stac.py) · [`acquisition.imagery.earthdata.auth`](src/orsia_data/acquisition/imagery/earthdata/auth.py) · [`acquisition.imagery.earthdata.client`](src/orsia_data/acquisition/imagery/earthdata/client.py) · [`acquisition.imagery.earthdata.cmr`](src/orsia_data/acquisition/imagery/earthdata/cmr.py)

![Image providers: acquisition.imagery.catalogue, acquisition.imagery.cdse.auth, CdseAuth, CdseClient, acquisition.imagery.cdse.odata, acquisition.imagery.cdse.stac, EarthdataAuth, EarthdataClient, acquisition.imagery.earthdata.cmr.](design/api-image-providers.svg)

### Weather and reference data providers

[`acquisition.atmosphere.era5`](src/orsia_data/acquisition/atmosphere/era5.py) · [`acquisition.atmosphere.cams`](src/orsia_data/acquisition/atmosphere/cams.py) · [`acquisition.atmosphere.gfs`](src/orsia_data/acquisition/atmosphere/gfs.py) · [`acquisition.atmosphere.ifs`](src/orsia_data/acquisition/atmosphere/ifs.py) · [`acquisition.atmosphere.mipas`](src/orsia_data/acquisition/atmosphere/mipas.py) · [`acquisition.orbits`](src/orsia_data/acquisition/orbits.py) · [`acquisition.solar`](src/orsia_data/acquisition/solar.py) · [`acquisition.spectroscopy.hitran`](src/orsia_data/acquisition/spectroscopy/hitran.py) · [`acquisition.spectroscopy.mt_ckd`](src/orsia_data/acquisition/spectroscopy/mt_ckd.py) · [`acquisition.terrain`](src/orsia_data/acquisition/terrain.py)

![Weather and reference data providers: acquisition.atmosphere.era5, acquisition.atmosphere.cams, acquisition.atmosphere.gfs, acquisition.atmosphere.ifs, acquisition.atmosphere.mipas, SpaceTrackClient, acquisition.solar, acquisition.spectroscopy.hitran, acquisition.spectroscopy.mt_ckd, acquisition.terrain.](design/api-weather-and-reference-data-providers.svg)
