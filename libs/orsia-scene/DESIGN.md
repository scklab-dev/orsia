# Orsia Scene design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

[Orsia Scene](README.md) represents the light reaching an entrance pupil as a function of ray, time and wavelength. This boundary lets several instruments observe the same physical scene with different spectral responses, fields of view and exposure times. [Orsia Geometry](../orsia-geometry/README.md) locates the ray, [Orsia Radiative](../orsia-radiative/README.md) solves the transfer, and [Orsia Instrument](../orsia-instrument/README.md) integrates the field over the measurement.

Scene connects these calculations by keeping their support explicit. A confirmed shadow removes direct reflection but can leave diffuse light. Missing terrain can prevent the calculation of either visibility or surface properties. Replacing missing contributions with zeros could underestimate the combined radiance.

## Class relationships

### A scene assembled from independent fields

A prepared solar scene retains the field that describes extinction, the illumination and the surface interface. A reconstructed surface uses a spectral model to estimate reflectance at requested wavelengths. The same scene interface can instead use a synthetic surface.

Solid arrows point to objects retained through the named fields. A dashed line with a hollow triangle points to a protocol the class implements.

![A prepared scene can use a reconstructed or synthetic reflectance map.](design/surface.svg)

## Scientific algorithms

### Pupil queries and spectral support

A `PupilRay` points from the instrument into the scene in the International Terrestrial Reference Frame (ITRF). Time $t$ is elapsed SI seconds from the agreed UTC epoch. A point query supplies a vector of positive vacuum wavelengths $\lambda$ in nm. It returns spectral radiance in W m⁻² sr⁻¹ nm⁻¹ in request order, including repetitions, or one `RadianceStatus` for the whole query. A provider can return `"zero"` when the entire contribution is known to vanish.

The [sampling functions](src/orsia_scene/radiance.py) interpolate between adjacent points within a single segment. For ordered knots $(x_i,y_i)$, define

$$
\mathcal I_{y}(x)=y_i+\frac{x-x_i}{x_{i+1}-x_i}(y_{i+1}-y_i),\qquad x_i\le x\le x_{i+1}.
$$

A query at a knot uses its value. A gap or a request beyond the available segments gives `OUTSIDE_SPECTRAL_SUPPORT`. The order of interpolation and density conversion depends on which coordinate defines the piecewise linear spectrum. With wavenumber $\tilde\nu=10^7/\lambda$ in cm⁻¹, the absolute density Jacobian is $|d\tilde\nu/d\lambda|=\tilde\nu/\lambda$.

- **Computed spectra.** Convert each wavenumber sample to $(\lambda_i,L_{\tilde\nu,i}\tilde\nu_i/\lambda_i)$ and reverse the points and segment order. Interpolate the converted densities in wavelength. Reciprocal coordinates use `float64` to keep closely spaced points distinct. The result uses the calculation grid's `float32` or `float64` precision.
- **Native tables.** `sample_table` tests segment bounds in wavelength so that rounding the reciprocal cannot move a query across a discontinuity. At a shared endpoint the segment on the higher native coordinate side takes precedence. The adapter interpolates in the native coordinate before density conversion. For wavenumber tables the result is $L_\lambda(\lambda)=\mathcal I_{L_{\tilde\nu}}(10^7/\lambda)\,10^7/\lambda^2$. The adapter returns `float64` and retains the original table provider for instrument integration.

For data already per nm, both methods interpolate directly in wavelength. The [pupil tests](tests/test_pupil_radiance.py) distinguish the two rules on reciprocal grids.

### Illumination and column transfer

For each ray and time, a column provider selects a calculation grid and the physical state. The [solar adapter](src/orsia_scene/radiance.py) samples the beam-normal reference spectrum $F_{\mathrm{ref}}$ in W m⁻² nm⁻¹ at the corresponding wavelengths. With reference and local Sun distances $d_{\mathrm{ref}},d$ in metres, irradiance in the solver's coordinate is

$$
F_\lambda(\lambda_i)=\mathcal I_{F_{\mathrm{ref}}}(\lambda_i)\left(\frac{d_{\mathrm{ref}}}{d}\right)^2,\qquad
F_{\tilde\nu}(\tilde\nu_i)=F_\lambda(\lambda_i)\frac{\lambda_i}{\tilde\nu_i}.
$$

The solar adapter returns `MISSING_IRRADIANCE` if the table cannot cover the calculation grid. Otherwise it passes irradiance, layer optics, Lambertian reflectance, outward Sun and view angles and explicit scattering controls to Radiative. The thermal adapter supplies absorption-only optics, layer and surface temperatures in K, emissivity and the view zenith cosine. Both sample the computed radiance only after transfer. A ground miss alone does not establish zero atmospheric emission.

### Surface contact and native cells

A [radiance raster](src/orsia_scene/raster.py) uses the first contact with the WGS84 ellipsoid or terrain. A [reconstructed surface](src/orsia_scene/surface.py) starts from the common local impact $p$ of the solar and viewing paths. Its frame origin $o$ and rotation $R$ give $p_{\mathrm{ITRF}}=o+Rp$ in metres. Geometry converts the contact to WGS84 latitude and longitude and applies each raster's coordinate transform and inverse affine map.

For fractional row and column $(u,v)$ inside a grid of shape $(H,W)$, the [containing cell](../orsia-geometry/src/orsia_geometry/remap/grids/affine.py) is

$$
(i,j)=(\lfloor u\rfloor,\lfloor v\rfloor),\qquad 0\le u<H,\quad 0\le v<W.
$$

The static raster returns the cell's native table, known zero or status without spatial interpolation. A miss or out-of-map hit gives `OUTSIDE_SPATIOTEMPORAL_SUPPORT`; unresolved terrain gives `MISSING_SURFACE`.

For reflectance reconstruction, each band $b$ keeps its own grid. Its sampled value $y_b$ is usable only if the native validity mask and any supplied mask both accept the cell. All bands need physical responses and valid cells. A masked cell gives `MISSING_SURFACE`.

### Directional reflection factors

`linear_at_centroids` approximates each measured band mean by a point sample. With physical response coefficients $w_{bk}$ that already include trapezoidal quadrature at wavelengths $\lambda_{bk}$, the centroid in nm is

$$
c_b=\frac{\sum_k w_{bk}\lambda_{bk}}{\sum_k w_{bk}}.
$$

The model sorts $(c_b,y_b)$ by centroid, requires at least two bands and rejects coincident centroids. It interpolates in `float64` over the closed centroid range. This approximation cannot recover structure within a band. A synthetic surface instead interpolates its supplied uniform spectrum over its own wavelength range.

For either surface, the directional model maps the interpolated spectrum and path geometry to factors $\rho$ in the query precision. `lambertian` leaves the spectrum unchanged. Any factor outside $[0,1]$ gives `MISSING_SURFACE` without clipping. A declared closed validity interval restricts the time support. The [surface tests](tests/test_surface.py) cover directional dependence, support and invalid values.

### Direct reflection along two paths

A [prepared scene](src/orsia_scene/solar.py) fixes the local frame, validity interval, parallel solar beam and atmospheric grid in nm. It samples the scaled irradiance once and rejects incomplete coverage at construction. Layer interfaces $z_l$ increase in metres from the bottom. The background uses vertical absorption, Rayleigh and aerosol extinction depths supplied as arrays without `Dual` derivatives. At location $p$ in layer $l$, the extinction in m⁻¹ is

$$
k(p,t,\lambda)=\frac{\tau_{l,\mathrm{abs}}+\tau_{l,\mathrm{Rayleigh}}+\tau_{l,\mathrm{aerosol}}}{z_{l+1}-z_l}+k_{\mathrm{excess}}(p,t,\lambda).
$$

The optional excess is nonnegative and defaults to zero. A missing excess sample propagates its status. The more general [direct field](src/orsia_scene/direct.py) accepts providers for geometry, surface properties and total extinction, so the background must also be present outside a local perturbation.

Outside the closed scene interval, queries return `OUTSIDE_SPATIOTEMPORAL_SUPPORT`. Within it, Geometry finds the first surface hit on the lowest interface or local terrain. It checks visibility toward the Sun and splits both paths at layer interfaces. The viewing path ends at the pupil or the atmospheric top, whichever comes first. A confirmed miss or shadow bypasses surface and extinction sampling and gives zero direct light. Unknown surface or illumination gives `MISSING_SURFACE` or `UNKNOWN_ILLUMINATION`, respectively.

For each path $P$ starting at the impact, let $p_i$ be a segment start and $\Delta p_i=p_{i+1}-p_i$ its displacement in metres. With `samples_per_segment` Gauss-Legendre nodes $a_j$ and weights $w_j$ on $[0,1]$, the dimensionless slant depth and direct pupil radiance are

$$
\begin{aligned}
\tau_P(\lambda)&=\sum_{i\in P}\|\Delta p_i\|\sum_j w_j k(p_i+a_j\Delta p_i,t,\lambda),\\
L_{\mathrm{direct}}(\lambda)&=\frac{F_\lambda(\lambda)\,\mu_{\mathrm{inc}}\,\rho(\lambda)}{\pi}\exp[-\tau_{\mathrm{sun}}(\lambda)-\tau_{\mathrm{view}}(\lambda)].
\end{aligned}
$$

Here $\mu_{\mathrm{inc}}$ is the incidence cosine relative to the local surface normal. The two depths already account for obliquity. One node integrates a constant segment exactly; a varying excess can require more. The prepared scene exposes the native spectrum in segments split at the atmospheric grid breaks or samples it at the requested wavelengths. The [path tests](tests/test_direct_paths.py) compare uniform extinction with a column and isolate the effect of an excess on just one leg.

### Independent radiance contributions

For a nonempty ordered collection of distinct terms evaluated on the same ray $r$, time and wavelengths, `sum_radiance` computes

$$
L(r,t,\lambda)=\sum_k L_k(r,t,\lambda),\qquad
\mathcal B=\operatorname{sort}\left(\bigcup_k\mathcal B_k\right).
$$

Each $\mathcal B_k$ contains the term's declared time breaks in elapsed seconds. The combined field requires matching declared epochs and leaves breaks undeclared if no term declares an epoch. A prepared scene declares its interval endpoints. The sum retains the individual providers and returns the first unavailable term's status. Otherwise it accumulates finite nonnegative samples in `float64` and returns the widest term precision. A solar column already includes direct reflection; adding the direct field again would count it twice.

## Public API by module

[Surface fields and solar geometry](#surface-fields-and-solar-geometry) · [Radiance providers](#radiance-providers)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_scene`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

### Surface fields and solar geometry

[`surface`](src/orsia_scene/surface.py) · [`solar`](src/orsia_scene/solar.py)

![Surface fields and solar geometry: surface, ReflectanceMap, SpectralModel, ReconstructedSurface, SyntheticSurface, LayeredExtinction, Illumination.](design/api-surface-fields-and-solar-geometry.svg)

[`solar`](src/orsia_scene/solar.py) · [`direct`](src/orsia_scene/direct.py)

![Surface fields and solar geometry: PreparedSolarScene, direct, DirectSolarSurface, SlantOpticalDepths.](design/api-surface-fields-and-solar-geometry-2.svg)

### Radiance providers

[`radiance`](src/orsia_scene/radiance.py) · [`raster`](src/orsia_scene/raster.py)

![Radiance providers: radiance, SolarSceneColumn, ThermalSceneColumn, raster.](design/api-radiance-providers.svg)
