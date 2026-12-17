# Orsia Spectroscopy design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

Layer pressure can affect both the position and width of an absorption line. A change in temperature also alters its strength. [Orsia Spectroscopy](README.md) keeps molecular references separate from the layer state so that a processor can evaluate the same transitions for different atmospheres. An instrument study can also change the spectral sampling while retaining the same atmosphere. A fixed `LayerCrossSections` table instead retains the grid, layer boundaries and states for which its values apply.

Line absorption scales with the amount of the gas. Water continuum absorption depends on pairs of molecules, so the library returns separate coefficients for water with water and water with dry air. [Orsia Radiative](../orsia-radiative/README.md) combines the coefficients with the corresponding atmospheric integrals. This separation lets several water isotopologues contribute lines while the continuum enters only once.

## Class relationships

### Separate references for lines and continuum

A line calculation binds one isotopologue to its transition tables, partition sums and molecular mass. The water continuum uses a separate reference. Keeping it outside the isotopologue calculation lets the caller add it once per species.

Solid arrows point to objects retained through the named fields. Dashed arrows identify inputs and results as labelled.

![Line tables and partition sums form one reference. Continuum evaluation uses a separate reference.](design/molecular-data.svg)

## Scientific algorithms

### Line coverage

The [line evaluator](src/orsia_spectroscopy/cross_sections.py) samples isolated transitions at positive vacuum wavenumbers $\nu$ in cm⁻¹. The line and continuum evaluators use `float64` grids and layer vectors and return `float64` arrays in `(layer, spectral_point)` order. Each [line reference](src/orsia_spectroscopy/references.py) combines ordered, disjoint intervals of complete line-centre coverage, partition sums and a molecular mass for one isotopologue.

A transition outside a sampled segment $[a,b]$ can contribute through a pressure shift or a line wing. For layer pressures $p\ge0$ in Pa, reference pressure $p_0=101325$ Pa, wing cutoff $W>0$ and bound $B\ge0$ on absolute shifts at $p_0$ (both in cm⁻¹), the required interval of unshifted centres is

$$
d=W+B\max_{\mathrm{layers}}(p/p_0),\qquad I=[\max(0,a-d),b+d].
$$

Each segment in `grid.intervals` must have its entire $I$ inside one declared interval. The caller supplies a bound valid for the source, including unloaded lines. The evaluator checks all loaded shifts against it. [Incomplete coverage raises an error](tests/test_line_cross_sections.py). Complete coverage with no contributing lines gives zero.

### Temperature scaling and line profiles

For each transition, let $\nu_0$ and $E$ be the unshifted centre and lower-state energy in cm⁻¹. The HITRAN reference strength $S_0$ in cm per molecule includes natural isotopic abundance. The evaluator interpolates the partition sum $Q$ linearly in temperature and rejects extrapolation at either $T_0=296$ K or any layer temperature $T>0$ in K. With Planck constant $h$, speed of light $c$ in m/s, Boltzmann constant $k_B$ and $c_2=100hc/k_B$ in cm K, the scaled strength is

$$
S(T)=S_0\frac{Q(T_0)}{Q(T)}
\exp\!\left[c_2E\left(\frac{1}{T_0}-\frac{1}{T}\right)\right]
\frac{1-\exp(-c_2\nu_0/T)}{1-\exp(-c_2\nu_0/T_0)}.
$$

The exponential corrects the lower-state population. The stimulated emission ratio uses `expm1` for both differences. Let $r=p/p_0$, $m$ be the isotopologue mass in kg per molecule and $f\in[0,1]$ the self pressure fraction, zero by default. From the signed reference shift $\delta$, air and self half-widths $\gamma_a,\gamma_s$ and air temperature exponent $n$, the offset, Doppler standard deviation and Lorentz half-width in cm⁻¹ are

$$
x=\nu-(\nu_0+r\delta),\qquad s=\frac{\nu_0}{c}\sqrt{\frac{k_BT}{m}},\qquad
\gamma=r\left[(1-f)\gamma_a+f\gamma_s\right]\,(T_0/T)^n.
$$

The selected profile $F$ is the Doppler Gaussian $G_s$, the Lorentzian $L_\gamma$ or their Voigt convolution $V$, evaluated with `scipy.special.voigt_profile`:

$$
G_s(x)=\frac{e^{-x^2/(2s^2)}}{s\sqrt{2\pi}},\qquad
L_\gamma(x)=\frac{\gamma}{\pi(x^2+\gamma^2)},\qquad
V(x)=\int_{-\infty}^{\infty}G_s(y)L_\gamma(x-y)\,dy.
$$

At zero pressure the Voigt profile reduces to the Gaussian. A Lorentz-only calculation requires positive pressure. Each profile uses the same shifted centre. For transition index $j$, the sampled cross section in m² per whole-species molecule is

$$
\sigma(\nu)=10^{-4}\sum_{j:\,|x_j|\le W}S_j(T)\left[F_j(x_j)-P_j\right].
$$

The factor $10^{-4}$ converts cm² to m². The evaluator neither averages over spectral bins nor renormalizes truncated wings. It rejects nonfinite results. Selected isotopologue cross sections add directly because each $S_0$ already includes its abundance weighting.

For `truncated`, the pedestal $P_j$ is zero. For `mt_ckd_local`, the evaluator accepts only water, $W=25$ cm⁻¹ and Voigt or Lorentz profiles. Both subtract $P_j=L_{\gamma_j}(W)$ throughout the window to exclude the part assigned to the continuum. For Lorentz lines the implementation factors the difference as $L_\gamma(x)(W-|x|)(W+|x|)/(W^2+\gamma^2)$ and sets the margin to zero at either endpoint to avoid cancellation.

### MT_CKD 4.3 water continuum

The [continuum evaluator](src/orsia_spectroscopy/continuum.py) applies temperature and radiation corrections at each uniform native knot $v_j$ in cm⁻¹ before interpolation. Temperatures must fall within the declared inclusive range. With the fixed MT_CKD constant $1.4387752$ cm K, the radiation factor in cm⁻¹ is

$$
x_j=1.4387752\,v_j/T,\qquad
R_j=v_j\begin{cases}
x_j/2 & x_j\le0.01,\\
\tanh(x_j/2) & 0.01<x_j\le10,\\
1 & x_j>10.
\end{cases}
$$

Let $A_{s,j},A_{f,j}$ be the native self and standard foreign absorption coefficients in cm² per molecule per cm⁻¹, $n_j$ the self exponent and $T_r,p_r$ the table reference temperature in K and pressure in Pa. Dividing out the reference partner number density $p_r/(k_BT_r)$ gives knot coefficients in m⁵ per molecule squared:

$$
D_j=10^{-4}\frac{k_BT_r}{p_r}R_j,\qquad
C_{s,j}=D_j A_{s,j}(T_r/T)^{n_j},\qquad C_{f,j}=D_j A_{f,j}.
$$

For $N$ knots indexed from zero, queries require $\nu>0$ and $v_1\le\nu\le v_{N-2}$. Choose the largest $j\le N-3$ with $v_j\le\nu$. The four-knot XINT interpolation uses $u=(\nu-v_j)/(v_{j+1}-v_j)$, $b=u^2(3-2u)$, $l=u(1-u)^2/2$ and $r=u^2(1-u)/2$. For either coefficient,

$$
C(\nu)=-lC_{j-1}+(1-b+r)C_j+(b+l)C_{j+1}-rC_{j+2}.
$$

For a closed interval with endpoint indices $j_a,j_b$ chosen by this rule, `continuum_window` selects native knots $j_a-1$ through $j_b+2$ inclusive. Padding can include negative wavenumbers. The [interpolation](tests/test_continuum.py) uses signed weights and rejects negative or nonfinite outputs. Local pressure, humidity and path length enter only when the caller forms optical depths.

## Public API by module

[Reference tables](#reference-tables) · [Evaluation on the spectral grid](#evaluation-on-the-spectral-grid)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_spectroscopy`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_spectroscopy`](src/orsia_spectroscopy/__init__.py) | `LineSpectroscopy`, `WaterContinuumReference`, `evaluate_line_cross_sections`, `evaluate_mt_ckd_water_continuum` |

### Reference tables

[`references`](src/orsia_spectroscopy/references.py)

![Reference tables: references, SpectralLineTable, PartitionFunctionTable, LineSpectroscopy, WaterContinuumReference.](design/api-reference-tables.svg)

### Evaluation on the spectral grid

[`cross_sections`](src/orsia_spectroscopy/cross_sections.py) · [`continuum`](src/orsia_spectroscopy/continuum.py)

![Evaluation on the spectral grid: cross_sections, LayerCrossSections, continuum.](design/api-evaluation-on-the-spectral-grid.svg)
