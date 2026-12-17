# Orsia Dispersion design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

An image cell can intercept a narrow release even when its centre lies outside the release core. [Orsia Dispersion](README.md) represents the mass distribution independently of the image grid and integrates it over cell and layer boundaries. An instrument study can therefore compare several sampling grids at the same release time. The mass and its first vertical moment distinguish changes in the captured amount from changes in its mean altitude.

For a finite release, the time since emission determines how long wind and diffusion have acted on each puff. A steady source in a uniform wind instead supplies mass per unit downwind length. Both models use the same cell integration interface. The output remains in mass units so that conversion to [atmospheric molecular amounts](../orsia-atmosphere/README.md) can use the species selected by the caller.

## Class relationships

### Transport and spatial integration

`simulate_puffs` yields a population and diagnostics at each output time. A caller can also specify a population directly. The same integration interface accepts a population or a steady plume and returns two arrays on the requested cells and layers.

Dashed arrows identify inputs and results as labelled.

![Transport yields snapshots and diagnostics. Both puffs and plumes support cell integration.](design/transport.svg)

## Scientific algorithms

### Gaussian puff fields

All coordinates use one local Cartesian frame $(x,y,z)$ in m. Arrays use `float64`. At time $t$ in seconds, each [puff](src/orsia_dispersion/puffs/population.py) has positive mass $m_i$ in kg, centre $c_i$ in m and symmetric positive definite covariance $S_i$ in m². With $G(r;c,S)$ the normalized three-dimensional Gaussian density, the free-space mass density in kg/m³ is

$$
\rho(r)=\sum_i m_i G(r;c_i,S_i).
$$

Reflection at $z=0$ requires $c_{i,z}\ge0$ and exactly zero $xz$ and $yz$ covariances. For each puff the evaluator adds an image with centre $(c_{i,x},c_{i,y},-c_{i,z})$, the same mass and the same covariance, then restricts the integral to $z\ge0$. This preserves the released mass on the full half-space. A finite grid can still omit Gaussian tails.

### Release events and spatial subdivision

The [simulation](src/orsia_dispersion/puffs/simulation.py) starts empty at the earlier of the first release and first output. It advances to each distinct release, forcing discontinuity or output time in order, through the last requested output. At each event it inserts simultaneous releases in input order, resolves the forcing with its right-hand value and then emits any requested snapshot. Empty histories give empty fields. An empty output schedule yields nothing.

At each forcing evaluation, the caller supplies wind $u$ in m/s, gradient $A_{ij}=\partial u_i/\partial r_j$ in s⁻¹ and symmetric positive semidefinite diffusivity $K$ in m²/s. Diffusivity receives the age since the original release. The sampled wind must satisfy $|\operatorname{tr} A|\le10^{-12}$ s⁻¹. Reflection requires horizontal wind, height-independent horizontal forcing and spatially uniform vertical diffusivity decoupled from horizontal diffusion.

The simulation checks the affine wind and constant diffusivity approximations at six probes. For each covariance eigenpair $(\lambda,e)$ and probe radius $b$ in standard deviations, it samples $r=c\pm b\sqrt{\lambda}\,e$. Reflection uses two horizontal principal axes and the vertical axis and replaces probe heights by their absolute values. With absolute tolerances $a_u,a_K$, each probe gives the ratio

$$
R(r)=\max\left(\frac{\|u(r)-u(c)-A(c)(r-c)\|_2}{a_u},
\frac{\|K(r)-K(c)\|_F}{a_K}\right).
$$

For each puff whose maximum ratio exceeds 1, the simulation selects the axis with the largest ratio over both signs. If a probe fails during a trial, the simulation returns to the last accepted state before splitting. It chooses the principal axis with the largest absolute dot product with the selected direction. Ties use the first axis in eigenvalue order, with the vertical axis last for reflection. A vertical split under reflection is invalid. For split fraction $0<f<1$ and the matched eigenpair, the children retain the release time and have

$$
d=\sqrt{f\lambda}\,e,\qquad m_\pm=m/2,\qquad c_\pm=c\pm d,\qquad S_\pm=S-dd^\mathsf{T}.
$$

The separation restores the variance removed from each child. Subdivision preserves mass and the first two unreflected spatial moments but changes the mixture shape. The simulation repeats the probe checks. [Variation between probes](tests/test_puff_simulation.py) can escape detection.

### Midpoint transport and error control

Over a step $h$, the simulation predicts $c_*=c+hu(c,t)/2$ and samples forcing at $(c_*,t+h/2)$ using the starting covariance for the probes. The centre advances to $c'=c+hu_*$. Freezing $A_*,K_*$ at the midpoint gives the covariance equation $\dot S=A_* S+S A_*^\mathsf{T}+2K_*$. The block exponential supplies its finite-step solution:

$$
\begin{pmatrix}F&B\\0&D\end{pmatrix}
=\exp\!\left(h\begin{pmatrix}A_*&2K_*\\0&-A_*^\mathsf{T}\end{pmatrix}\right),\qquad
Y=(FS+B)F^\mathsf{T},\qquad S'=\frac{Y+Y^\mathsf{T}}{2}.
$$

Each trial compares one full step (subscript 1) with two half steps (subscript 2). With absolute position and covariance tolerances $a_c,a_S$ and relative tolerance $r$, the error ratio is

$$
E=\frac13\max_{\mathrm{puffs}}\max\left(
\frac{\|c_2-c_1\|_2}{a_c+r\|c_2-c\|_2},
\frac{\|S_2-S_1\|_F}{a_S+r\|S_2\|_F}\right).
$$

Each new step starts at the smaller of `max_step_s` and the time to the next event. The floor is the smaller of that initial step and `min_step_s`. For $E\le1$ the simulation accepts the two-half-step state. Excess error, floating-point failure or loss of positive definiteness triggers halving. If halving would cross the floor, integration fails. A spatial split instead retries at half the step or the floor, whichever is larger. Exhausted time resolution, trial count, puff count or consecutive split budget raises `RuntimeError`. Adding outputs can change the step sequence.

At each output the mass residual is the sum of active masses minus the sum of releases to date. In free space, below-plane mass is $\sum_i m_i\Phi(-c_{i,z}/\sqrt{S_{i,zz}})$ with $\Phi$ the standard normal cumulative distribution. With reflection it is zero. Diagnostics count all trials and split parents and retain the largest accepted $E$ and largest sampled $R$, including probes that triggered subdivision. These cumulative measures do not bound the global error.

### Stationary class-D plume

The [steady model](src/orsia_dispersion/stationary.py) places the stack at horizontal position $(x_s,y_s)$ and aligns $+x$ with a wind of speed $U>0$ in m/s. Let $s=x-x_s$ be distance from the source, $d=\max(s,d_0)$ the distance regularized at $d_0>0$ and $Q\ge0$ the emission rate in kg/s. Upwind mass is zero. For $s\ge0$ the mass per downwind metre is $q=Q/U$. With removal time $\tau>0$ in seconds, multiply $q$ by $\exp[-\max(s-d_0,0)/(U\tau)]$.

For stack diameter $D$ in m, exit speed $v$ in m/s and exit and ambient temperatures $T_e,T_a$ in K, the Briggs rise uses buoyancy flux $B$ in m⁴/s³. The empirical coefficients below use SI inputs. With reflection altitude $z_g$ and stack height $H$ above that plane, the centre altitude and standard deviations in m are

$$
B=\frac{9.80665\,v D^2\max(T_e-T_a,0)}{4T_e},\qquad
F=\begin{cases}21.425 B^{0.75} & B<55,\\38.71 B^{0.6} & B\ge55,\end{cases}
$$

$$
z_c=z_g+H+\frac{\min(1.6 B^{1/3}d^{2/3},F)}{U},\qquad
\sigma_y=\frac{0.08d}{\sqrt{1+0.0001d}},\qquad
\sigma_z=\max\left(\frac{0.06d}{\sqrt{1+0.0015d}},\frac D2\right).
$$

At each downwind location, multiply $q$ by a normalized crosswind Gaussian centred at $y_s$ and by the sum of vertical Gaussians centred at $z_c$ and $2z_g-z_c$. The resulting density applies above $z_g$.

### Cell and layer moments

The [integrator](src/orsia_dispersion/evaluation.py) uses strictly increasing edges. Intersect each layer with the region above both the reflection plane, if present, and any supplied cell relief. For the remaining volume $V$ and full horizontal area $A$, the two outputs in `(y, x, layer)` order are

$$
M=\frac1A\int_V\rho\,dV,\qquad J=\frac1A\int_V z\rho\,dV.
$$

$M$ is in kg/m² and $J$ in kg/m. For $M>0$, $J/M$ is the mean altitude in the supplied datum. Unknown relief gives `NaN` for both outputs except where zero is established: an empty puff field, zero emission, a wholly upwind cell or a layer wholly below the reflection plane. Relief leaves the reflection plane and area unchanged.

For a normal variable with mean $\mu$, standard deviation $\sigma$ and interval $[l,h]$, let $a=(l-\mu)/\sigma$, $b=(h-\mu)/\sigma$ and $\phi$ be the standard normal density. The interval probability and unnormalized first moment are

$$
P=\Phi(b)-\Phi(a),\qquad I=\mu P+\sigma[\phi(a)-\phi(b)].
$$

To retain precision in the tails, the integrator computes the probability difference in log space. It clips the conditional centroid to the interval. For $0<(b-a)(1+|(a+b)/2|)<0.1$, eight-point Gauss-Legendre quadrature estimates the probability and centroid to avoid cancellation.

- A diagonal puff contributes $(m/A)P_xP_y(P_z,I_z)$. For correlated puffs the Cholesky factor $L$ of $S$ gives coordinates $c+Lw$ for independent standard normals $w$. The integrator conditions first on $w_x$, then on $w_y$, applying the vertical formula with mean $c_z+L_{zx}w_x+L_{zy}w_y$ and width $L_{zz}$. It integrates over the horizontal limits by adaptive quadrature, using the interval probability directly for $w_y$ when $L_{zy}=0$.
- The stationary plume contributes the downwind integral of $(q/A)P_y(P_z,I_z)$ summed over both vertical centres. The integrator splits the downwind interval at $d_0$. With removal, it maps distance $l$ from the start of the decaying segment to $l/(U\tau+l)$ to resolve [rapid decay in wide cells](tests/test_moments.py).

In a wide cell, all initial quadrature nodes can miss a rising plume's passage through a thin layer. For $B>0$, the integrator locates each reachable layer face of height $h$ above the stack outlet after terrain clipping. It inverts the rise law at $0<h\le F/U$ to obtain $d(h)=[Uh/(1.6B^{1/3})]^{3/2}$. It also evaluates this inverse at $h\pm8\sigma_z(d(h))$, clipping the heights to $[0,F/U]$. The distinct distances inside each downwind segment become quadrature breaks in the same coordinate as the integral.

Adaptive integration uses `quad_vec` with a maximum norm and a subdivision limit of 512 plus the number of supplied breaks. During quadrature the integrator divides the first moment by the larger of 1 m and the largest absolute interface altitude. For each plume segment the relative and absolute tolerances are $10^{-7}$ and $5\times10^{-13}$. For each correlated puff integral they are $10^{-7}/4$ and $10^{-12}/(4n\max(m/A,\eta))$, where $n$ counts kernels including images and $\eta$ is the smallest positive normal `float64` value.

Failed quadrature or nonfinite moments on known support raise `RuntimeError`. If $M<\eta$, both outputs become zero.

## Public API by module

[Releases and transport](#releases-and-transport) · [Steady plume and cell integrals](#steady-plume-and-cell-integrals)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_dispersion`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

### Releases and transport

[`puffs.population`](src/orsia_dispersion/puffs/population.py) · [`puffs.simulation`](src/orsia_dispersion/puffs/simulation.py)

![Releases and transport: puffs.population, GaussianPuffs, PuffReleases, puffs.simulation, PuffTransportSettings, PuffDiagnostics.](design/api-releases-and-transport.svg)

### Steady plume and cell integrals

[`stationary`](src/orsia_dispersion/stationary.py) · [`evaluation`](src/orsia_dispersion/evaluation.py)

![Steady plume and cell integrals: stationary, StationaryGaussianPlume, evaluation.](design/api-steady-plume-and-cell-integrals.svg)
