# Orsia Radiative design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

Two columns with the same extinction can transmit the same direct beam and scatter different amounts of light into the view. [Orsia Radiative](README.md) therefore keeps gas absorption, Rayleigh scattering and aerosol properties separate through optical preparation. The solar solver uses the angular redistribution of scattered light, while the thermal solver accepts only absorption. Both can use the same layer and spectral coordinates.

A plane-parallel column describes horizontally uniform layers. When the solar and viewing paths cross different material, [Orsia Scene](../orsia-scene/README.md) supplies the path samples. Radiative integrates each path separately and applies the same direct reflection law. This division keeps terrain visibility and location outside the transfer calculation.

## Class relationships

### One optical column for two transfer models

`prepare_optics` brings molecular absorption and scattering onto a common grid. The solar and thermal solvers take different boundary conditions. Both return `SpectralRadiance`, so the module name determines which `radiance` to call.

Solid arrows point to objects retained through the named fields. Dashed arrows identify inputs and results as labelled.

![Solar and thermal solvers take a common optical column and return spectral radiance.](design/transfer.svg)

## Scientific algorithms

### Vertical optical depths

Each optical depth field has axes `(layer, point)`, bottom layer first. The equations apply independently at each spectral point. The grid uses vacuum wavelength $\lambda$ in nm or wavenumber $\tilde\nu=10^7/\lambda$ in cm⁻¹. Optical depths are dimensionless. Spectral irradiance and radiance use W m⁻² and W m⁻² sr⁻¹, respectively, per unit of the grid coordinate.

For layer $l$, [absorption](src/orsia_radiative/absorption.py) sums over gas contributions $i$, combining vertical amounts $N_{li}$ in molecules m⁻² with cross sections $\sigma_{li}$ in m² per molecule. The optional water continuum uses self and foreign coefficients $C_s,C_f$ in m⁵ per molecule squared and the corresponding layer integrals of water and dry-air number densities $n_w,n_d$:

$$
A_l=\sum_i N_{li}\sigma_{li}+A_{l,\mathrm{cont}},\qquad
A_{l,\mathrm{cont}}=C_s\int_l n_w^2\,dz+C_f\int_l n_w n_d\,dz.
$$

[Optical preparation](src/orsia_radiative/preparation.py) uses `float64`. It matches fixed whole-gas tables by species, interfaces, pressure, temperature and exact spectral support, or evaluates selected isotopologues at the layer state. Each isotopologue uses its species amount with the natural weighting already in the cross section. Duplicate isotopologues and overlapping fixed and dynamic species are invalid.

A dry column needs no water inputs. In a wet column, `lines_only` requires a fixed water table or truncated lines and sets the continuum to zero. `MTCKDWater` excludes fixed water tables. For a wet column it requires local water lines and density products for the same column instance and adds the continuum once after summing isotopologues.

The [prescribed laws](src/orsia_radiative/scattering.py) give Rayleigh depth $R_l$ from dry-air amount $N_{l,d}$ and reference cross section $\sigma_0$, and Ångström column extinction $E$ from reference depth $E_0$ and exponent $\alpha$. Each law uses its own reference wavelength $\lambda_0$:

$$
R_l=N_{l,d}\sigma_0(\lambda_0/\lambda)^4,\qquad E=E_0(\lambda_0/\lambda)^\alpha.
$$

The caller allocates aerosol extinction $E_l$ to layers and supplies scattering depth $0\le S_l\le E_l$ and asymmetry $g_l\in[-0.8,0.8]$. Total extinction is $\tau_l=A_l+R_l+E_l$. Aerosol absorption $E_l-S_l$ is already included in $E_l$.

### Lognormal aerosol mixture

The [mixture calculation](src/orsia_radiative/aerosol.py) supplies relative extinction, single-scattering albedo and asymmetry independently of the aerosol amount. For population $p$ with volume fraction $v_p$, number-median radius $r_p$ in µm and geometric width $s_p>1$, use at least 32 Gauss-Legendre nodes $z_j$ with weights $w_j$ on $[-6,6]$. The number distribution and volume normalization give area weights $a_{pj}$:

$$
r_{pj}=r_p s_p^{z_j},\qquad q_j=\frac{w_j e^{-z_j^2/2}}{\sqrt{2\pi}},\qquad
a_{pj}=\frac{v_p q_j\pi r_{pj}^2}{\sum_k q_k r_{pk}^3}.
$$

The solver evaluates the mixture at the reference wavelength and on a uniform grid across the requested range. It uses the fewest equal intervals with spacing at most `calculation_step_nm`. It interpolates the complex refractive index linearly, holding endpoint values outside the knots. The supplied Mie function receives the index with nonpositive imaginary part, diameters $2r_{pj}$ and wavelength in µm. Its extinction and scattering efficiencies $Q_e,Q_s$ and asymmetry $g$ give the following moments and outputs:

$$
(X,Y,Z)=\sum_{p,j}a_{pj}(Q_e,Q_s,Q_s g)_{pj},\qquad
(E_{\mathrm{rel}},\omega,g_{\mathrm{mix}})=\left(\frac{X}{X_{\mathrm{ref}}},\frac{Y}{X},\frac{Z}{Y}\right).
$$

The mixture requires positive $X$ and $Y$ throughout. It interpolates the three ratios linearly to the target wavelengths in `float64`. The different denominators make asymmetry depend only on scattered light.

### Direct transmission and reflection

For positive outward solar and viewing zenith cosines $\mu_0,\mu_v$, the [column](src/orsia_radiative/column.py) uses vertical depth $D=\sum_l\tau_l$. With beam-normal irradiance $F$ at the scene and Lambertian reflectance $\rho\in[0,1]$, the transmission and direct top radiance are

$$
T(\mu)=e^{-D/\mu},\qquad L_0=\frac{F\mu_0\rho}{\pi}T(\mu_0)T(\mu_v).
$$

For [explicit paths](src/orsia_radiative/paths.py), replace $D/\mu$ on each leg by $\sum_j b_j k_j$, where $b_j$ is a length or quadrature weight in metres and $k_j$ is extinction in m⁻¹. An empty path has zero depth. Only the irradiance projection uses the local incidence cosine. Reference irradiance scales as $F=F_{\mathrm{ref}}(d_{\mathrm{ref}}/d)^2$ for positive Sun distances in the same units.

For a fixed source $L_*$ and depth $D$, [exposure averaging](src/orsia_radiative/extinction.py) applies each positive air mass $m_j$ before averaging because transmission is nonlinear. The weights $u_j$ are nonnegative with positive sum:

$$
\bar L=L_*\frac{\sum_j u_j e^{-m_jD}}{\sum_j u_j}.
$$

### Successive orders of solar scattering

The experimental [scalar solver](src/orsia_radiative/native/solar.h) counts atmospheric scattering events. Relative azimuth runs from the outward Sun direction to the outward view; the incident photon travels opposite the Sun direction. For cosine $x$ between propagation directions, the Rayleigh and Henyey-Greenstein phase functions have unit spherical mean:

$$
P_R(x)=\frac{3}{4}(1+x^2),\qquad P_A(x)=\frac{1-g^2}{(1+g^2-2gx)^{3/2}}.
$$

For angular order $n\ge2$, [quadrature](src/orsia_radiative/solar.py) pairs $n$ Gauss-Legendre cosines per hemisphere with $2n$ equally spaced azimuth midpoints. The solid-angle weights $w_j$ sum to one. The observer is an extra output direction. Optional Delta-M with $2\le M\le2n$ removes a forward fraction $f=g^M$ for positive aerosol asymmetry. In each affected layer it replaces extinction, aerosol scattering and phase using Legendre polynomials $P_k$:

$$
\tau'=\tau-fS,\qquad S'=(1-f)S,\qquad
P'_A(x)=\sum_{k=0}^{M-1}(2k+1)\frac{g^k-f}{1-f}P_k(x).
$$

All subsequent depths and phases include these replacements, even for order zero. The solver splits each layer into `layer_subdivisions` equal optical cells. Let $d,r,s$ denote cell extinction, Rayleigh and aerosol scattering depths. Order zero starts with upward surface radiance $F\mu_0\rho T(\mu_0)/\pi$ and zero downward diffuse radiance. Attenuation to each cell midpoint initializes the angular field $I_0$.

At order $m\ge1$, the previous midpoint field gives the cell source $J_m$ in direction $\Omega$. The direct beam in direction $\Omega_b$ contributes a separate source $B_m$ only at the first event:

$$
\begin{aligned}
K(x)&=rP_R(x)+sP_A(x),\\
J_m(\Omega)&=\sum_j w_j K(\Omega_j\cdot\Omega) I_{m-1}(\Omega_j),\\
B_m(\Omega)&=\mathbf{1}_{m=1}\frac{F}{4\pi}K(\Omega_b\cdot\Omega).
\end{aligned}
$$

Sweep from zero incoming radiance at the top for downward directions and at the surface for upward directions. For signed vertical cosine $\mu$, fraction $a=1/2$ or $1$ of a cell, and $h=a/|\mu|$, let $b_a$ be minus the vertical depth above that position divided by $\mu_0$, with $b_0$ at entry. The solver holds $J_m$ constant and integrates the varying beam attenuation:

$$
\begin{aligned}
H(x,y)&=\frac{e^x-e^y}{x-y},\qquad H(x,x)=e^x,\\
I(a)&=I_{\mathrm{in}}e^{-hd}+hJ_m H(-hd,0)+hB_m H(b_0-hd,b_a).
\end{aligned}
$$

The full step feeds the next cell. The half step supplies the next order's midpoint field. From the downward exits $I_j^\downarrow$ at the surface, the solver computes a Lambertian boundary radiance $U_m$. It adds the attenuated boundary contribution to upward midpoints and to the observer's upward exit $I_v^\uparrow$:

$$
U_m=4\rho\sum_{\mu_j<0}w_j|\mu_j|I_j^\downarrow,\qquad
L_m=I_v^\uparrow+U_m T(\mu_v),\qquad L_{\mathrm{solar}}=\sum_{m=0}^{m_{\max}}L_m.
$$

Active scattering requires explicit controls. The solver stops at `max_order` and rejects negative or nonfinite orders. With Delta-M the rows represent residual orders without intensity correction. The [order tests](tests/test_scattering_orders.py) check both conventions. The last row gives no bound on omitted orders; assess angular order, subdivisions and maximum order separately.

### Layer sources and thermal emission

[Schwarzschild propagation](src/orsia_radiative/native/propagation.h) starts at the lower boundary and applies a constant source $B_l$ in each layer. For positive view cosine $\mu$, the update uses `expm1` for the absorbed fraction at small optical depth:

$$
t_l=e^{-\tau_l/\mu},\qquad I_{\mathrm{out}}=t_l I_{\mathrm{in}}+(1-t_l)B_l.
$$

[Thermal transfer](src/orsia_radiative/thermal.py) assumes isothermal layers in local thermodynamic equilibrium and rejects scattering, including nonzero scattering derivatives. Purely absorbing aerosol contributes to $\tau_l$. For temperature $\Theta>0$ in K and wavelength $\ell$ in metres, the Planck source per nm uses the SI Planck constant $h$, speed of light $c$ and Boltzmann constant $k_B$:

$$
B_\lambda(\Theta)=\frac{2hc^2\,10^{-9}}{\ell^5[\exp(hc/(\ell k_B\Theta))-1]},\qquad
B_{\tilde\nu}=B_\lambda\frac{\lambda}{\tilde\nu}.
$$

The kernel evaluates the native density in `float64` using logarithms and rounds before transport. An upward sweep from zero gives atmospheric emission $L_{\mathrm{atm}}$. A reverse sweep from zero incident thermal light gives surface downwelling radiance $I_j^\downarrow$ at Gauss-Legendre cosines $\mu_j$ with weights $q_j$ on $[0,1]$ (at least two nodes). For emissivity $\epsilon\in[0,1]$ and surface temperature $\Theta_s$, the [three contributions](tests/test_radiative_column.py) are combined at the top:

$$
\begin{aligned}
L_{\mathrm{surface}}&=T(\mu_v)\epsilon B(\Theta_s),\\
L_{\mathrm{reflected}}&=T(\mu_v)(1-\epsilon)\,2\sum_j q_j\mu_j I_j^\downarrow,\\
L_{\mathrm{thermal}}&=L_{\mathrm{surface}}+L_{\mathrm{atm}}+L_{\mathrm{reflected}}.
\end{aligned}
$$

### Spectral densities and derivatives

Transfer uses a common `float32` or `float64` precision. [Coordinate conversion](src/orsia_radiative/radiance.py) reverses the point order and preserves gaps. Densities and their derivatives acquire the absolute Jacobian $L_{\tilde\nu}=L_\lambda\lambda/\tilde\nu$; optical depths only change order.

`Dual` inputs append a common direction axis. For each seed $\dot x$, the solver propagates $\dot L=J_L(x)\dot x$ through the same calculation with grid, illumination, geometry and discretization fixed. In particular $\dot T=-T\dot D/\mu$. A zero scattering depth with a nonzero direction still activates scattering. At physical bounds only admissible one-sided perturbations have a physical interpretation. The [direction tests](tests/test_transfer_directions.py) compare derivatives with analytic expressions and finite differences.

## Public API by module

[Optical properties](#optical-properties) · [Illumination and radiance](#illumination-and-radiance) · [Path and layer operators](#path-and-layer-operators)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_radiative`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_radiative`](src/orsia_radiative/__init__.py) | `schwarzschild` |

### Optical properties

[`absorption`](src/orsia_radiative/absorption.py) · [`aerosol`](src/orsia_radiative/aerosol.py) · [`scattering`](src/orsia_radiative/scattering.py) · [`preparation`](src/orsia_radiative/preparation.py) · [`column`](src/orsia_radiative/column.py)

![Optical properties: absorption, aerosol, AerosolOptics, LognormalAerosolPopulation, scattering, preparation, LineAbsorption, WaterDensityProducts, MTCKDWater, column.](design/api-optical-properties.svg)

[`column`](src/orsia_radiative/column.py)

![Optical properties: AtmosphericOptics.](design/api-optical-properties-2.svg)

### Illumination and radiance

[`irradiance`](src/orsia_radiative/irradiance.py) · [`radiance`](src/orsia_radiative/radiance.py) · [`solar`](src/orsia_radiative/solar.py) · [`thermal`](src/orsia_radiative/thermal.py)

![Illumination and radiance: irradiance, SolarIrradianceSpectrum, SpectralRadiance, solar, SolarAngles, ScatteringDiscretization, thermal, ThermalEmissionTerms.](design/api-illumination-and-radiance.svg)

### Path and layer operators

[`paths`](src/orsia_radiative/paths.py) · [`propagation`](src/orsia_radiative/propagation.py) · [`extinction`](src/orsia_radiative/extinction.py) · [`transfer_inputs`](src/orsia_radiative/transfer_inputs.py)

![Path and layer operators: paths, propagation, extinction, transfer_inputs.](design/api-path-and-layer-operators.svg)
