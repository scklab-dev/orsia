# Orsia Atmosphere design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

[Orsia Atmosphere](README.md) builds a common layer representation from two kinds of observations. Known altitudes give the distances over which to integrate number density. Weather samples on pressure levels instead give the weight of the air between levels under hydrostatic balance. Keeping these calculations separate lets a processor use measured heights when available and estimate heights when only pressure coordinates are available.

[Orsia Radiative](../orsia-radiative/README.md) needs both the amount of each absorber and the pressure and temperature at which to evaluate its cross section. A layer therefore carries integrated amounts and a representative thermodynamic state. Water continuum absorption also depends on how the water is distributed within the layer. The library computes the required density products separately while the boundary values are still available.

## Class relationships

### Two routes to a layer column

The two constructors return the same layer type. The altitude route uses densities at known heights. The pressure route needs gravity and a base altitude to reconstruct the missing heights.

Solid arrows point to objects retained through the named fields. Dashed arrows identify inputs and results as labelled.

![The altitude and pressure routes both return LayerAtmosphere.](design/layer-construction.svg)

## Scientific algorithms

### Vertical support and surface state

Levels run from bottom to top, with increasing altitude $z$ in m, decreasing pressure $p$ in Pa and positive temperature $T$ in K. Each adjacent pair defines one layer. Arrays use one common `float32` or `float64` dtype. Each gas amount array has axes `(layer, species)` in molecules per m² of horizontal area. Dry air has a separate amount vector because the non-water gases already form part of it.

Ground preparation places one sample at the surface and keeps the original samples strictly above it. At least one sample must remain above ground. An explicit surface state takes precedence over an exact match in the profile dtype. Otherwise a matching level supplies the state. The rules between samples depend on the coordinate:

- On an [altitude grid](src/orsia_atmosphere/column.py), let $u=(z_s-z_0)/(z_1-z_0)$ for surface altitude $z_s$ between levels 0 and 1. For temperature and each molar ratio, $X_s=(1-u)X_0+uX_1$. Pressure is $p_s=p_0^{1-u}p_1^u$. A surface below the grid or a bracket containing zero pressure requires an explicit state.
- On a [pressure grid](src/orsia_atmosphere/profile.py), a surface that does not coincide with a positive pressure knot requires both surface temperature and specific humidity. Ground preparation and hydrostatic integration discard any terminal zero pressure.

### Integration on altitude levels

At each level, let $r_i$ be the molar ratio of species $i$ and $r_w$ the water ratio, zero if absent. With Boltzmann constant $k_B$, the total number density $n$, dry-air density $n_d$, denominator density $b$ and gas densities $n_i$ in molecules per m³ are

$$
n=\frac{p}{k_B T},\qquad
(n_d,b)=\begin{cases}
(n/(1+r_w),n/(1+r_w)) & \text{dry-air basis},\\
(n(1-r_w),n) & \text{total-air basis},
\end{cases}
\qquad n_i=b r_i.
$$

Independent `AltitudeReference` tabulations need no joint budget. In a `LevelAtmosphere`, non-water ratios can sum to at most 1 on a dry-air basis or $1-r_w$ on a total-air basis. Budget checks allow a relative excess of $8\epsilon$ for machine precision $\epsilon$ of the common dtype.

For layer thickness $h=z_1-z_0$, the [column integrator](src/orsia_atmosphere/column.py) assigns each density $a$ the amount $N_a=h(a_0+a_1)/2$. Representative pressure and temperature are arithmetic means of their endpoints. Linear variation of each density makes the product of two densities quadratic. Its exact integral under that assumption is

$$
J(a,b)=\frac{h}{6}\left[a_0(2b_0+b_1)+a_1(b_0+2b_1)\right].
$$

The self and foreign integrals are $J(n_w,n_w)$ and $J(n_w,n_d)$ in molecules² per m⁵. Both vanish without water. The calculation uses `float64` for densities and products, casts the results to the profile dtype and rejects nonfinite results.

### Composition on pressure knots

[Gas collocation](src/orsia_atmosphere/composition.py) requires a known common instant and location. Within the gas pressure range, it interpolates each fraction $f$ to the weather pressures while retaining its original basis. For a bracket ordered here by increasing pressure $0<p_0<p_1$,

$$
u=\frac{\ln(p/p_0)}{\ln(p_1/p_0)},\qquad f(p)=(1-u)f_0+uf_1.
$$

A single knot supports only an exact match. For $a\ge b>0$ with $a-b<b$, the log ratio uses `log1p` of $(a-b)/b$ to preserve close pressure differences. The interpolator computes both log distances to the target. It divides the shorter distance by their sum to get the smaller weight and subtracts that weight from one to get the larger weight. This preserves a small contribution even when the larger weight rounds to one. The [hydrostatic constructor](src/orsia_atmosphere/hydrostatic.py) requires exact alignment with the positive weather knots and checks collocation when both profiles specify a point and time.

At each knot, specific humidity $0\le q<1$ in kg/kg supplies all water. Each non-water gas has a fraction $0\le f_i\le1$ on its own declared basis. Let $M_d,M_w,M_i$ be the [dry-air and water molar masses](../orsia-foundations/src/orsia_foundations/constants.py) and the supplied gas molar mass for a mass fraction, in kg/mol. The amounts per kg of moist air in mol/kg are

$$
c_d=\frac{1-q}{M_d},\qquad c_w=\frac{q}{M_w},\qquad
c_i=f_i\begin{cases}
c_d & \text{dry-air mole fraction},\\
c_d+c_w & \text{total-air mole fraction},\\
(1-q)/M_i & \text{dry-air mass fraction},\\
1/M_i & \text{total-air mass fraction}.
\end{cases}
$$

The sum of non-water $c_i$ must fit within $c_d$. The mass fractions alone must also fit within $1-q$ after conversion to a total-air mass basis. The output lists water first, followed by the other gases in input mapping order.

### Hydrostatic amounts and estimated heights

Choose strictly decreasing positive target pressures within the positive weather range, bottom altitude $z_0$ and constant gravity $g>0$ in m/s². For each source interval $j$, let $\bar c_j$ denote the arithmetic mean of the two converted endpoint vectors. Hydrostatic balance assigns mass per area $D/g$ to a pressure drop $D$. With Avogadro constant $N_A$, each target layer $k$ receives the following molecular amounts from pressure overlaps $D_{kj}$ in Pa:

$$
D_{kj}=\max(0,\min(P_k,p_j)-\max(P_{k+1},p_{j+1})),\qquad
N_k=\frac{N_A}{g}\sum_j D_{kj}\bar c_j.
$$

Here $P_k$ and $p_j$ are the lower boundary pressures of target and source intervals. Holding $\bar c_j$ fixed across each source interval preserves column totals when only the interior target pressures change.

For each positive overlap, interpolate $T_{kj}$ linearly in pressure at its midpoint. Set $w_{kj}=D_{kj}/(P_k-P_{k+1})$ and $R_j=R(\bar c_{d,j}+\bar c_{w,j})$ with molar gas constant $R$. The representative state and successive interface altitudes are

$$
\bar P_k=\frac{P_k+P_{k+1}}{2},\qquad \bar T_k=\sum_j w_{kj}T_{kj},\qquad
z_{k+1}=z_k+\frac{\ln(P_k/P_{k+1})}{g}\sum_j w_{kj}R_jT_{kj}.
$$

The hypsometric step applies one mean of $R_jT_{kj}$ per target layer. Changing the partition can therefore change the height at a shared pressure even when [amounts are conserved](tests/test_hydrostatic.py).

### Remapping an existing layer column

[Altitude remapping](src/orsia_atmosphere/column.py) assumes uniform amount density and constant state inside each source layer. For overlap length $L_{kj}$ between target layer $k$ of thickness $H_k$ and source layer $j$ of thickness $h_j$, the redistributed amount and representative state $X$ (pressure or temperature) are

$$
N'_k=\sum_j\frac{L_{kj}}{h_j}N_j,\qquad X'_k=\sum_j\frac{L_{kj}}{H_k}X_j.
$$

Summing $N'_k$ over the target layers gives each column total. Equal outer boundaries [preserve the totals](tests/test_column.py) to rounding precision. A narrower grid keeps only overlapping amounts. Boundaries outside the source range are invalid.

## Public API by module

[Altitude profiles and layer amounts](#altitude-profiles-and-layer-amounts) · [Pressure profiles and composition](#pressure-profiles-and-composition)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_atmosphere`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_atmosphere`](src/orsia_atmosphere/__init__.py) | `AltitudeReference`, `GasFraction`, `LayerAtmosphere`, `LevelAtmosphere`, `PressureGasProfile`, `PressureProfile`, `collocate_gas_fractions`, `ground_pressure_profile`, `hydrostatic_atmosphere`, `integrate_profile`, `integrate_water_density_products`, `remap_uniform_in_altitude` |

### Altitude profiles and layer amounts

[`column`](src/orsia_atmosphere/column.py)

![Altitude profiles and layer amounts: column, LevelAtmosphere, SurfaceLevel, LayerAtmosphere.](design/api-altitude-profiles-and-layer-amounts.svg)

### Pressure profiles and composition

[`profile`](src/orsia_atmosphere/profile.py) · [`composition`](src/orsia_atmosphere/composition.py) · [`hydrostatic`](src/orsia_atmosphere/hydrostatic.py)

![Pressure profiles and composition: profile, AltitudeReference, PressureProfile, composition, GasFraction, PressureGasProfile, hydrostatic.](design/api-pressure-profiles-and-composition.svg)
