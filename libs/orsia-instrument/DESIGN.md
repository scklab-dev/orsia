# Orsia Instrument design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## A common measurement model for operations and performance studies

A detector read samples accumulated charge. A radiance can depend on several reads, and successive reads can share charge. A scan can also observe the same ground cell through different filters at different times. `orsia-instrument` keeps the read schedule, optical response and processing weights separate so that each delivered radiance retains its actual contributors.

The [processing chain](README.md#process-an-acquisition) accepts recorded or simulated Level 0 (L0) telemetry. Level 1A (L1A) retains corrected samples, timing and instrument-relative views. A processor can therefore revise navigation and form Level 1B (L1B) radiances again without decoding telemetry. A change to detector calibration or channel geometry requires a new L1A.

For performance studies, the [mounted instrument](src/orsia_instrument/instruments/base.py) plans with nominal motion, simulates the same command with realized motion and processes it with estimated navigation. A study can vary the realized pose or detector gain while keeping the processor's estimates fixed to isolate the effect of each error. Before acquisition, the same formation and selection rules identify which measurements a command can support.

## Class relationships

### From configuration to usable measurements

`MountedInstrument` binds the instrument to a platform for planning and prediction. A prediction keeps the mode and the resulting plan together. This lets a caller assess the same commanded reads under different observation requirements.

Solid arrows point to objects retained through the named fields. A solid line with a hollow triangle points to the base class.

![A prediction retains the mounted configuration, acquisition mode and complete plan.](design/plan.svg)

Selection preserves the measurement attached to each retained row. The additional response and errors in `MeasurementSelection` let an inverse model use the selected radiances in that same order.

![Selection rows refer to planned or delivered measurements. Delivered selections also include errors and response.](design/selection.svg)

The camera retains the optics and the detector layout separately. The optical model can therefore change without changing how the focal plane identifies detectors. `Instrument` adds the calibration and processing configuration needed to turn camera reads into products.

![A camera keeps its optical model distinct from the detector layout and readout.](design/camera.svg)

The raw, corrected and calibrated products preserve different information. At L1A, an individual sample still has a channel. At L1B, radiance components belong to a measurement. L1A and L1B each carry a joint error description.

![Read timing links L0 to L1A. L1A and L1B each carry their own errors.](design/products.svg)

## Scientific algorithms

### Acquisition timing and charge increments

The [scan planner](src/orsia_instrument/acquisition/planning.py) converts ground spacing into exposure times. Let $T(d)$ be the time when the reference sight has travelled a cumulative distance $d$ in metres on WGS84, including travel after a reversal. Times are elapsed seconds from the command's UTC epoch. From the initial conditions $t_0=T(0)$ and $d_0=0$, the planner uses a prescribed step $s_k$ or the transverse pitch projected at $t_k$. For a gap $0\le g<s_k$, the next start and current exposure end are

$$
d_{k+1}=d_k+s_k,\qquad t_{k+1}=T(d_{k+1}),\qquad e_k=T(d_{k+1}-g).
$$

A fixed exposure $\tau$ instead gives $e_k=t_k+\tau$ and requires zero gap and no overlap with the next start. The planner retains only complete exposures. [Prediction](src/orsia_instrument/acquisition/forecast.py) builds the full sequence first, then retains cycles from reset end through collection stop inside the requested interval. This preserves the distance origin, frame indices and any delayed reads.

For read $i$ at time $t_i^{\mathrm{read}}$, the [schedule](src/orsia_instrument/acquisition/scheduling.py) identifies the previous read $p(i)$ of the same pixel since reset. The increment starts at $a_i=t_{p(i)}^{\mathrm{read}}$, or at reset end for the first read. Dark current accumulates for $\Delta t_i=t_i^{\mathrm{read}}-a_i$. Scene light contributes only through shutter windows $[l_{iw},r_{iw}]$ clipped to the increment and collection interval. With window transmittance $\alpha_{iw}$, the effective open time is $u_i=\sum_w\alpha_{iw}(r_{iw}-l_{iw})$.

### Optical response and photoelectrons

For ray slopes $(x,y)$ in the optical frame, let $z=(1+x^2+y^2)^{-1/2}$ so the unit direction is $z(x,y,1)$. The [camera](src/orsia_instrument/camera/model.py) combines pupil area $A$, the fraction $F_i$ of incident photons transmitted to the active pixel and detector quantum efficiency $\eta_i$. For vacuum wavelength $\lambda$ in nm, write $\ell=10^{-9}\lambda$ in metres. Given pupil radiance $L_\lambda$ in $\mathrm{W\,m^{-2}\,sr^{-1}\,nm^{-1}}$ along the ray at time $t$, the effective area and mean scene electrons are

$$
\begin{aligned}
A_i^{\mathrm{eff}}&=A z F_i(x,y,t,\lambda)\eta_i(\lambda),\\
q_i&=\sum_w\alpha_{iw}\int_{l_{iw}}^{r_{iw}}\iint_{\mathrm{field}}\int_{\mathrm{bands}}
L_\lambda A_i^{\mathrm{eff}}\frac{\ell}{hc}\,d\lambda\;z^3\,dx\,dy\,dt.
\end{aligned}
$$

The factor $z$ projects the pupil, $z^3$ converts slope area to solid angle and $hc/\ell$ is photon energy for Planck constant $h$ and speed of light $c$. The [integrator](src/orsia_instrument/simulation/optical_charge.py) uses `float64`, splits windows at optical state changes and applies Gauss-Legendre time quadrature. It integrates over the angular rectangles by adaptive cubature or a midpoint grid with a prescribed maximum slope step. The [spectral integral](src/orsia_instrument/simulation/pupil_spectrum.py) uses 16 Gauss-Legendre nodes per interval between optical knots for pointwise spectra. For tabulated spectra it integrates the linear basis on each segment in the supplied coordinate, nm or $\mathrm{cm^{-1}}$. Missing required spectral coverage makes the prediction unavailable. The optional [midpoint approximation](tests/test_midpoint_charge.py) reuses one central scene spectrum for eligible single-window filter increments while retaining the optical integral.

### Optical models

Each [optical model](src/orsia_instrument/optics/) supplies a nonnegative $F_i$ on its field and spectral support. It combines the applicable transmission curves with pixel acceptance and any modulation. An ideal image contributes inside the active pixel. The [Gaussian point spread function](src/orsia_instrument/camera/psf.py) uses the product of the two normal probability masses over the active rectangle clipped to the specified truncation limits.

For axis $a\in\{x,y\}$, let $l_a,h_a$ be the active pixel edges, $c_a$ the image centre and $s_a$ the Gaussian standard deviation, all in metres. With truncation at $b$ standard deviations and standard normal cumulative distribution $\Phi$, the fraction reaching the pixel is

$$
u_a=\max\left(-b,\frac{l_a-c_a}{s_a}\right),\quad
v_a=\min\left(b,\frac{h_a-c_a}{s_a}\right),\quad
P_{\mathrm{pixel}}=\prod_{a\in\{x,y\}}\max\{0,\Phi(v_a)-\Phi(u_a)\}.
$$

Truncation discards the omitted tails. The [analytic filter laws](src/orsia_instrument/filters/optical_filter.py) specify peak transmission $T_p$, centre wavelength $\lambda_c$ and full width at half maximum $w$ in nm. For $r=(\lambda-\lambda_c)/w$ the two profiles are

$$
T_{\mathrm{Gaussian}}(\lambda)=T_p e^{-4\ln(2)r^2},\qquad
T_{\mathrm{Lorentzian}}(\lambda)=\frac{T_p}{1+4r^2}.
$$

- **Fixed and variable filters.** A uniform filter or mosaic selects the transmission curve by pixel. A [linear variable filter](src/orsia_instrument/filters/linear_variable.py) shifts the reference profile to $T(\lambda,s)=T_0(\lambda-G(s-s_0))$ at position $s$ in metres along its gradient $G$ in nm per metre. For a Gaussian image the model integrates this local transmission against the image density.
- **Slit dispersion.** For focal length $f$ and admitted slit coordinates $(X,Y)=f(x,y)$, the [slit model](src/orsia_instrument/optics/slit.py) places the image at $(m_x X+D(\lambda-\lambda_0),m_y Y)$. Magnifications $m_x,m_y$ and dispersion $D$ in metres per nm determine which wavelengths reach each column.
- **Fabry-Perot.** The [etalon](src/orsia_instrument/filters/fabry_perot.py) multiplies the order-sorting transmission by the Airy fraction below. Here $R$ is reflectivity, $b$ is spacing in metres, $n$ is refractive index and $\theta$ is the internal angle with $\sin\theta=\sqrt{1-z^2}/n$.

$$
F_{\mathrm{Airy}}=\left[1+\frac{4R}{(1-R)^2}\sin^2\!\left(\frac{2\pi n b\cos\theta}{\ell}\right)\right]^{-1}.
$$

The [two-beam model](src/orsia_instrument/optics/two_beam.py) splits light between physical ports with visibility $V$ and signed optical path difference (OPD) $\delta$ in metres. The OPD can be fixed, stepped in time, constant per strip or linear in focal-plane position. With wavenumber $\sigma=1/\ell$ in $\mathrm{m^{-1}}$, the port fractions are

$$
F_\pm=\tfrac12(1\pm V M),\qquad M=\cos(2\pi\sigma\delta).
$$

The [spatial heterodyne model](src/orsia_instrument/optics/spatial_heterodyne.py) instead averages spatial fringes over width $w$ at centre $X_f$ in the fringe plane, both in metres. For Littrow angle $\theta_L$ and wavenumber $\sigma_L$, it uses the modulation below and multiplies the port fraction by the pixel fill factor divided by the number of columns in the port region.

$$
\nu=4\tan(\theta_L)(\sigma-\sigma_L),\qquad
M=\cos(2\pi\nu X_f)\operatorname{sinc}(\nu w),\qquad
\operatorname{sinc}(v)=\frac{\sin(\pi v)}{\pi v},\quad \operatorname{sinc}(0)=1.
$$

### Optical background and L0 readout

For a binary shutter, the [thermal model](src/orsia_instrument/simulation/thermal.py) multiplies the open and closed rates by their respective durations during collection and adds the results. Rates can come from a temperature table or a physical imager model. For emitter $j$ at temperature $T_j$ in kelvin, the latter integrates over the detector band with pixel étendue $E$, emissivity $\epsilon_j$ and downstream transmission $P_j$:

$$
R_j=E\int \eta_i(\ell)\epsilon_j(\ell)P_j(\ell)
\frac{2c}{\ell^4[\exp(hc/(\ell k_B T_j))-1]}\,d\ell.
$$

Here $k_B$ is Boltzmann's constant. The open rate includes objective emission through the internal optics and filter. The closed rate includes shutter emission through the filter. Both include the filter's own emission.

The simulator adds thermal and stray light increments to $q_i$ before optical coupling. Let $P_i$ denote the resulting photoelectrons and $D_i$ the dark rate times $\Delta t_i$. `simulate_l0` uses the means by default. When enabled, shot noise replaces the corresponding mean by a Poisson draw from the supplied generator. The [readout](src/orsia_instrument/simulation/readout.py) accumulates charge $Q_i$ with zero initial charge, limits it to full well $H_i$, adds selected independent Gaussian and correlated read noise $n_i$, then applies electronic coupling $C$ to the read vector. With gain $g_i$ in electrons per digital number (DN), offset $o_i$ in DN and converter maximum $M_i$, it records

$$
Q_i=Q_{p(i)}+P_i+D_i,\qquad v_i=\frac{[C(\min(Q,H)+n)]_i}{g_i}+o_i,\qquad
N_i=\operatorname{rint}(\operatorname{clip}(v_i,0,M_i)).
$$

Absent coupling acts as the identity. Well saturation starts at $Q_i\ge H_i$; converter clipping requires $v_i<0$ or $v_i>M_i$. Rounding uses nearest integer with ties to even. A separate receipt mask distinguishes lost reads from zero DN.

### L1A detector correction

[Correction](src/orsia_instrument/level1/correction.py) aligns L0 by commanded read ID and rejects incompatible timing, addresses or configuration. Using calibration estimates, it converts DN to cumulative electrons $c_i$, differences successive reads and subtracts dark charge and background $B_i$. With relative sensitivity $\rho_i$, the corrected sample is

$$
c_i=\hat g_i(N_i-\hat o_i),\qquad
s_i=\frac{c_i-c_{p(i)}-\hat D_i-B_i}{d_i},\qquad
d_i=\begin{cases}1 & \text{direct charge},\\ \rho_i u_i & \text{modulated photocurrent}.\end{cases}
$$

The first read uses $c_{p(i)}=0$. A matched independent dark read of equal duration replaces $\hat D_i$ by its calibrated charge. An onboard group $G$ requires independent resets, the same pixel, channel and gain, and no reference corrections. Only the first ID carries $N_G=\operatorname{rint}(\sum_{i\in G}N_i/k)$ for scale $k$ in DN per count. Correction uses $\hat g(kN_G-\sum_{i\in G}\hat o_i)$ and sums the dark and background corrections and, for photocurrent, the weighted open times.

Missing or clipped inputs, invalid optical states and unavailable calibration leave a status and `NaN`. Scene formation excludes dark and reference samples. A missing predecessor invalidates the difference that needs it, even when the current read arrived.

### L1B registration and radiance formation

[Formation](src/orsia_instrument/level1/formation.py) groups scene samples by instrument element and cycle. Native groups retain detector views. A swath requires navigation to project footprints onto ground cells. For cell $U$ and projected read footprints $P_j$, the overlap weight of a sample with read set $G_i$ and the coverage common to required groups $\mathcal G$ are

$$
a_{iU}=\min_{j\in G_i}\frac{|U\cap P_j|}{|U|},\qquad
f_U(\mathcal G)=\frac{\left|U\cap\bigcap_{G\in\mathcal G}\bigcup_{j\in G}P_j\right|}{|U|}.
$$

Here bars denote area. Ordinary components use the union of their contributing footprints. Reconstruction requires a separate group for each contributing read. Unknown contributing geometry invalidates the component. Each component and the common area must meet the inclusive swath threshold for a complete measurement. Completeness requires a nonempty set of entirely valid components; cycle closure separately tests whether `through_s` has reached the last scheduled contribution.

For direct measurements the sensitivity $K_i$ is the predicted increment for unit flat spectral radiance, or the supplied sensitivity summed over the sample's reads. Modulated integrated radiances use an absolute band scale $K_i$ in photocurrent per unit radiance. A missing or nonpositive scale invalidates the sample for formation. The single-sample value and the combined value for admitted samples $I$ are

$$
y_i=\frac{s_i}{K_i},\qquad y_U=\frac{\sum_{i\in I}a_{iU}s_i}{\sum_{i\in I}a_{iU}K_i}.
$$

A mosaic scan combines by band; the [partially sampled interferometer](src/orsia_instrument/instruments/psi.py) combines by band and exact signed OPD. Empty groups retain a flagged component. Fixed-filter pixels, snapshot motif positions, slit columns, variable-filter positions and Fabry-Perot incidences retain separate values. Direct values are spectral radiances per nm. Fabry-Perot and OPD measurements give integrated radiances in $\mathrm{W\,m^{-2}\,sr^{-1}}$.

The [interferometric imager](src/orsia_instrument/instruments/opd_imaging.py) retains a single port or requires one simultaneous pair with matching fields, OPD, accumulation bounds and shutter windows. It returns $y_{\mathrm{sum}}=y_{+}+y_{-}$ and $y_{\mathrm{difference}}=y_{+}-y_{-}$. An increment spanning distinct stepped OPDs has no unique path and is flagged as ambiguous.

### Spectral reconstruction and prediction

For a Fourier transform sweep or a spatial heterodyne exposure, the processor assumes a common spectrum across the grouped samples. Each column of the design matrix $A$ is the predicted photocurrent vector for one piecewise linear unit basis function on the configured wavenumber grid. This includes the continuous and modulated terms of the port response. The implementation uses grid points $\sigma/100$ in $\mathrm{cm^{-1}}$ and multiplies the resulting coefficients by 100 to recover density per $\mathrm{m^{-1}}$.

For diagonal sample window $D$ (identity by default), let $\gamma_{\max}$ and $\gamma_{\min}$ be the extreme singular values of $DA$. The processor accepts the inversion only when $\gamma_{\min}>\texttt{rcond}\,\gamma_{\max}$. The reconstructed spectral radiances are

$$
y=(DA)^+ D s.
$$

The implementation requires at least as many valid samples as grid points. Any invalid group member, nonfinite design, incompatible window or rank failure prevents reconstruction. A spatial heterodyne grid with $\min\sigma<\sigma_L<\max\sigma$ is ambiguous. The [product tests](tests/test_products.py) check line recovery and rank failure; spectral resolution and alias rejection still require independent characterization.

Each admitted L1B component defines one row of a signed matrix $W$ acting on L1A samples. To predict the same components for a new scene $L$, let $q^{\mathrm{cum}}(L)$ be the cumulative optical charge vector and $J$ the matrix that differences predecessor reads and sums grouped increments. For direct samples let $b_i=[Jq^{\mathrm{cum}}(1)]_i$ be the positive flat-spectrum response. The [effective response](src/orsia_instrument/products.py) retains the acquisition and the matrix multiplying charge:

$$
y=Ws,\qquad \hat y(L)=W\operatorname{diag}(r)Jq^{\mathrm{cum}}(L),\qquad
r_i=\begin{cases}K_i/b_i & \text{direct},\\ 1/d_i & \text{modulated, including reconstruction}.\end{cases}
$$

This applies the same registration and signed combinations to a prediction without digitization. Empty rows yield `NaN` outside the response domain. The separate [frame interface](README.md#produce-level-1b-frames) calibrates cumulative reads directly and places each scheduled fixed-filter pixel in its band's frame stack. It distinguishes missing reads from unscheduled cells and preserves each exposure separately.

### Joint errors and component selection

The optional detector noise estimator infers nonnegative photocharge only from received counts. A missing read retains its calibrated dark charge and timing. Its fill value cannot affect later estimates. The estimator makes the selected cumulative shot variance nondecreasing within a reset cycle. Two reads in that cycle share the earlier shot variance; independent read variance contributes only on the diagonal before correction. Differencing and reuse of a dark reference therefore affect covariance as well as signal.

For fixed processing weights $W$, [joint errors](src/orsia_instrument/errors.py) propagate signed bias $b$, residual covariance $R$ and signal effects $v_j$ of standardized sources. Effects with the same source name add before forming the outer product. For known residuals the transformed bias and covariance are

$$
b'=Wb,\qquad \Sigma'=WRW^{\mathsf T}+\sum_j(Wv_j)(Wv_j)^{\mathsf T}.
$$

Integrated radiances propagate supplied scale errors with derivative $-y/K$ for the contributing band. Unknown residual covariance stays unknown. Fixed weights alone do not quantify changes to registration or admission.

[Selection](src/orsia_instrument/selection.py) flattens planned or delivered measurements in measurement order, then component order. It visits all positions by default or distinct in-range zero-based positions in request order. Each exclusion records the first failed condition: valid status, requested element, cycle, label, closure, completeness, common coverage, then component coverage. Active coverage limits accept known fractions from the minimum through one, inclusive. For each measurement separately, the second pass rejects all remaining rows if their labels omit any required label.

For retained positions $p_k$, let $S_{ki}=1$ if $i=p_k$ and zero otherwise. The selected values, prediction, Jacobian $H$ and covariance follow the [same ordering](tests/test_selection.py):

$$
y_S=Sy,\qquad \hat y_S(L)=S\hat y(L),\qquad H_S=SH,\qquad \Sigma_S=S\Sigma S^{\mathsf T}.
$$

A planned selection needs no observed values. If no rows survive, the result distinguishes an empty request, no valid component and exclusion by the analysis rules. The [selection guide](selection.md) describes the returned positions and rejection reasons.

### Observation assessment and orbit planning

[Assessment](src/orsia_instrument/acquisition/assessment.py) applies formation and selection to predicted support through an inclusive read cutoff. Point visibility requires a hit in an angular rectangle at a sampled open time. Native coverage uses the union of available footprints in each requested cell. A measurement objective checks the required labels in the selection, or a complete measurement if no labels are mandatory. Forecasts assume nominal telemetry and cannot establish later losses or saturation.

[Observation search](src/orsia_instrument/acquisition/search.py) tests distinct permitted starts in ascending order and pointing laws in supplied order. It skips sequences outside platform validity. It separates feasible observations, established violations and unverified cases, including unresolved visibility between samples. A solution requires both the [objective](src/orsia_instrument/acquisition/objectives.py) and the platform check to pass.

The [orbit planner](src/orsia_instrument/acquisition/orbit.py) records candidates in nominal start order. It explores them by first integration, then nominal start, then generation order. It tries omission before inclusion. Each branch tracks the platform state at collection stop and any later read time for each pixel. A cycle can start only if its reset ends at or after the last read on that pixel. This allows platform motion and collection on other pixels during delayed readout. The planner checks feasibility through orbit end, including the idle sequence.

For a continuous site scene, the [cost](../orsia-geometry/src/orsia_geometry/scenes.py) is the absolute along-track offset divided by scene length plus the absolute cross-track offset divided by local width. Other objectives cost zero. Each request counts once, using its lowest-cost observation and the earlier command on ties. The planner minimizes $(-N,\sum_{j=1}^N c_j)$ lexicographically for $N$ satisfied requests with costs $c_j$, retaining the first tied sequence. If no sequence passes, the planner returns an empty plan with `failed` or `unverified` status. The search covers only the supplied commands.

## Public API by module

[Instrument configurations](#instrument-configurations) · [Camera and focal plane](#camera-and-focal-plane) · [Filter laws and layouts](#filter-laws-and-layouts) · [Optical model interfaces](#optical-model-interfaces) · [Acquisition timing and reads](#acquisition-timing-and-reads) · [Prediction and observation planning](#prediction-and-observation-planning) · [Simulation and readout](#simulation-and-readout) · [Calibration and formation](#calibration-and-formation) · [Products and selection](#products-and-selection) · [Frame imaging](#frame-imaging)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_instrument`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_instrument`](src/orsia_instrument/__init__.py) | `AcquisitionPlan`, `CollectionCycle`, `Detector`, `DetectorPlacement`, `CentralDetectorProjection`, `ScheduledRead`, `DetectorSchedule`, `EntranceOptics`, `FabryPerotFilter`, `FabryPerotOptics`, `FieldWindow`, `FilterBasedImager`, `FilterMosaic`, `FixedFilterOptics`, `FocalPlaneArray`, `GaussianPSF`, `GenericCamera`, `IdealPointImage`, `InterferometerChannel`, `InterferometerOutputPort`, `LinearVariableFilter`, `LinearVariableFilterOptics`, `LinearOPD`, `OPDStrip`, `OpticalInstrument`, `OpticalFilter`, `OpticalPSF`, `MultiChannelOptics`, `PixelAddress`, `PixelOpticalSupport`, `ShutterSchedule`, `SlitOptics`, `SpectralCalibration`, `SteppedOPD`, `StripOPD`, `TransmissionLaw`, `TwoBeamOptics`, `detector_projection`, `gaussian_transmission`, `lorentzian_transmission`, `optical_response`, `regular_frames` |
| [`orsia_instrument.filters`](src/orsia_instrument/filters/__init__.py) | `FabryPerotFilter`, `FilterMosaic`, `LinearVariableFilter`, `OpticalFilter`, `TransmissionLaw`, `gaussian_transmission`, `lorentzian_transmission` |
| [`orsia_instrument.instruments`](src/orsia_instrument/instruments/__init__.py) | `Instrument`, `SpectralResponses`, `Swath`, `Reconstruction`, `DetectorCalibration`, `DetectorNoise`, `SHSPortRegion`, `FabryPerotImager`, `FixedFilterImager`, `MosaicImager`, `FourierTransformSpectrometer`, `InterferometricImager`, `LinearVariableFilterImager`, `PartiallySampledInterferometer`, `PSIBand`, `SlitSpectrometer`, `SpatialHeterodyneSpectrometer` |

### Instrument configurations

[`instruments.base`](src/orsia_instrument/instruments/base.py) · [`instruments.fixed_filter`](src/orsia_instrument/instruments/fixed_filter.py)

![Instrument configurations: Swath, Reconstruction, SpectralResponses, Instrument, MountedInstrument, FixedFilterImager.](design/api-instrument-configurations.svg)

[`instruments.fixed_filter`](src/orsia_instrument/instruments/fixed_filter.py) · [`instruments.linear_variable_filter`](src/orsia_instrument/instruments/linear_variable_filter.py) · [`instruments.fabry_perot`](src/orsia_instrument/instruments/fabry_perot.py) · [`instruments.slit`](src/orsia_instrument/instruments/slit.py) · [`instruments.opd_imaging`](src/orsia_instrument/instruments/opd_imaging.py) · [`instruments.opd_sampling`](src/orsia_instrument/instruments/opd_sampling.py)

![Instrument configurations: MosaicImager, LinearVariableFilterImager, FabryPerotImager, SlitSpectrometer, InterferometricImager, instruments.opd_sampling.](design/api-instrument-configurations-2.svg)

[`instruments.fourier_transform`](src/orsia_instrument/instruments/fourier_transform.py) · [`instruments.psi`](src/orsia_instrument/instruments/psi.py) · [`instruments.spatial_heterodyne`](src/orsia_instrument/instruments/spatial_heterodyne.py)

![Instrument configurations: FourierTransformSpectrometer, PSIBand, PartiallySampledInterferometer, SpatialHeterodyneSpectrometer.](design/api-instrument-configurations-3.svg)

### Camera and focal plane

[`camera.components`](src/orsia_instrument/camera/components.py) · [`camera.model`](src/orsia_instrument/camera/model.py)

![Camera and focal plane: camera.components, EntranceOptics, Detector, PixelAddress, DetectorPlacement, FocalPlaneArray, camera.model, GenericCamera.](design/api-camera-and-focal-plane.svg)

[`camera.mounted`](src/orsia_instrument/camera/mounted.py) · [`camera.projection`](src/orsia_instrument/camera/projection.py) · [`camera.psf`](src/orsia_instrument/camera/psf.py)

![Camera and focal plane: MountedCamera, camera.projection, CentralDetectorProjection, camera.psf, IdealPointImage, GaussianPSF, OpticalPSF.](design/api-camera-and-focal-plane-2.svg)

### Filter laws and layouts

[`filters.optical_filter`](src/orsia_instrument/filters/optical_filter.py) · [`filters.mosaic`](src/orsia_instrument/filters/mosaic.py) · [`filters.linear_variable`](src/orsia_instrument/filters/linear_variable.py) · [`filters.fabry_perot`](src/orsia_instrument/filters/fabry_perot.py)

![Filter laws and layouts: filters.optical_filter, TransmissionLaw, OpticalFilter, FilterMosaic, LinearVariableFilter, FabryPerotFilter.](design/api-filter-laws-and-layouts.svg)

### Optical model interfaces

[`optics.model`](src/orsia_instrument/optics/model.py) · [`optics.filter_based`](src/orsia_instrument/optics/filter_based.py)

![Optical model interfaces: optics.model, FieldWindow, PixelOpticalSupport, OpticalCoverageError, OpticalInstrument, OpticalOutputPorts, SpectralCalibration, optics.filter_based.](design/api-optical-model-interfaces.svg)

[`optics.filter_based`](src/orsia_instrument/optics/filter_based.py) · [`optics.fixed_filter`](src/orsia_instrument/optics/fixed_filter.py) · [`optics.linear_variable_filter`](src/orsia_instrument/optics/linear_variable_filter.py) · [`optics.fabry_perot`](src/orsia_instrument/optics/fabry_perot.py) · [`optics.slit`](src/orsia_instrument/optics/slit.py) · [`optics.two_beam`](src/orsia_instrument/optics/two_beam.py)

![Optical model interfaces: FilterBasedImager, RegisteredFootprint, FixedFilterOptics, LinearVariableFilterOptics, FabryPerotOptics, SlitOptics, optics.two_beam, InterferometerOutputPort, OPDStrip.](design/api-optical-model-interfaces-2.svg)

[`optics.two_beam`](src/orsia_instrument/optics/two_beam.py) · [`optics.multi_channel`](src/orsia_instrument/optics/multi_channel.py) · [`optics.spatial_heterodyne`](src/orsia_instrument/optics/spatial_heterodyne.py)

![Optical model interfaces: StripOPD, SteppedOPD, LinearOPD, TwoBeamOptics, InterferometerChannel, MultiChannelOptics, SHSPortRegion.](design/api-optical-model-interfaces-3.svg)

[`optics.spatial_heterodyne`](src/orsia_instrument/optics/spatial_heterodyne.py)

![Optical model interfaces: SpatialHeterodyneOptics.](design/api-optical-model-interfaces-4.svg)

### Acquisition timing and reads

[`acquisition.scheduling`](src/orsia_instrument/acquisition/scheduling.py) · [`acquisition.planning`](src/orsia_instrument/acquisition/planning.py)

![Acquisition timing and reads: acquisition.scheduling, ShutterSchedule, ScheduledRead, CollectionCycle, DetectorSchedule, AcquisitionPlan, ReadSchedule, acquisition.planning.](design/api-acquisition-timing-and-reads.svg)

[`acquisition.reads`](src/orsia_instrument/acquisition/reads.py)

![Acquisition timing and reads: ReadFlag, MeasurementStatus, DetectorReads, ReadSensitivity, ReadResponse.](design/api-acquisition-timing-and-reads-2.svg)

[`acquisition.reads`](src/orsia_instrument/acquisition/reads.py) · [`acquisition.spectra`](src/orsia_instrument/acquisition/spectra.py)

![Acquisition timing and reads: CalibratedReads, acquisition.spectra, ReadSpectralCharacterization, PhaseConventions, ReadSpectralMetadata.](design/api-acquisition-timing-and-reads-3.svg)

### Prediction and observation planning

[`acquisition.forecast`](src/orsia_instrument/acquisition/forecast.py) · [`acquisition.assessment`](src/orsia_instrument/acquisition/assessment.py) · [`acquisition.objectives`](src/orsia_instrument/acquisition/objectives.py)

![Prediction and observation planning: acquisition.forecast, AcquisitionMode, PredictedAcquisition, acquisition.assessment, Contribution, Assessment, ReadGeometry, acquisition.objectives.](design/api-prediction-and-observation-planning.svg)

[`acquisition.objectives`](src/orsia_instrument/acquisition/objectives.py) · [`acquisition.search`](src/orsia_instrument/acquisition/search.py)

![Prediction and observation planning: VisibilityRequest, CoverageRequest, MeasurementRequest, SiteRequest, SpeedProfile, Decision, acquisition.search, Adjustments, Observation.](design/api-prediction-and-observation-planning-2.svg)

[`acquisition.search`](src/orsia_instrument/acquisition/search.py) · [`acquisition.orbit`](src/orsia_instrument/acquisition/orbit.py)

![Prediction and observation planning: ObservationSearch, ScanCommand, SiteReport, OrbitPlan, OrbitPlanner.](design/api-prediction-and-observation-planning-3.svg)

### Simulation and readout

[`simulation.prediction`](src/orsia_instrument/simulation/prediction.py) · [`simulation.thermal`](src/orsia_instrument/simulation/thermal.py)

![Simulation and readout: ExpectedCharge, SpectralTimeline, Acquisition, SpectralReadResponse, TimeResolvedSpectralReadResponse, simulation.thermal, ShutterState, ThermalModel.](design/api-simulation-and-readout.svg)

[`simulation.thermal`](src/orsia_instrument/simulation/thermal.py) · [`simulation.readout`](src/orsia_instrument/simulation/readout.py)

![Simulation and readout: OpticalBackground, TableTemperatures, ThermalRateSample, ThermalRateTable, ImagerTemperatures, ComponentRates, ImagerThermalModel, simulation.readout, AcquisitionNoise.](design/api-simulation-and-readout-2.svg)

[`simulation.readout`](src/orsia_instrument/simulation/readout.py)

![Simulation and readout: ReadoutParameters.](design/api-simulation-and-readout-3.svg)

### Calibration and formation

[`level1.calibration`](src/orsia_instrument/level1/calibration.py) · [`level1.channels`](src/orsia_instrument/level1/channels.py) · [`level1.correction`](src/orsia_instrument/level1/correction.py)

![Calibration and formation: level1.calibration, RadiometricCalibration, level1.channels, Viewing, level1.correction, DetectorCalibration, NoiseModel, DetectorNoise.](design/api-calibration-and-formation.svg)

[`level1.formation`](src/orsia_instrument/level1/formation.py)

![Calibration and formation: level1.formation, SampleSupport, FormationInputs, Row.](design/api-calibration-and-formation-2.svg)

### Products and selection

[`products`](src/orsia_instrument/products.py)

![Products and selection: Channel, L0, Sample, L1A, RadianceComponent, Measurement.](design/api-products-and-selection.svg)

[`products`](src/orsia_instrument/products.py) · [`errors`](src/orsia_instrument/errors.py) · [`measure`](src/orsia_instrument/measure.py)

![Products and selection: EffectiveResponse, L1B, ErrorSource, JointErrors, measure, ReadProjection, ErrorAssumption, MeasurementErrors.](design/api-products-and-selection-2.svg)

[`selection`](src/orsia_instrument/selection.py)

![Products and selection: selection, SelectionRules, PlannedComponent, PlannedMeasurement, ComponentRef, SelectionRejection, ComponentSelection.](design/api-products-and-selection-3.svg)

[`selection`](src/orsia_instrument/selection.py)

![Products and selection: SelectedResponse, MeasurementSelection.](design/api-products-and-selection-4.svg)

### Frame imaging

[`imaging.placement`](src/orsia_instrument/imaging/placement.py) · [`imaging.bands`](src/orsia_instrument/imaging/bands.py) · [`imaging.frames`](src/orsia_instrument/imaging/frames.py)

![Frame imaging: ReadPlacement, ImagePlacement, imaging.bands, BandImage, FrameAcquisition, FilterLayout, FrameTelemetry, FrameL1B.](design/api-frame-imaging.svg)

[`imaging.frames`](src/orsia_instrument/imaging/frames.py)

![Frame imaging: FrameImager.](design/api-frame-imaging-2.svg)
