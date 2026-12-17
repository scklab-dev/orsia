# Orsia Foundations design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

Instrument simulation and retrieval must agree on what each array entry represents. Two spectra can share sample points but cover different physical intervals. Two bands can share noisy input samples even when their reported values occupy separate rows. Orsia Foundations keeps the coordinate, support, quadrature and error model explicit so each library can use the same numerical conventions without depending on a particular instrument or solver.

The [README](README.md) follows a spectrum through band averaging and covariance propagation. The distinction between a physical response and a linear map matters throughout: a band response is nonnegative, whereas a processing map can include signed coefficients. The caller establishes the correspondence between physical coordinates and array positions.

## Class relationships

### Spectral support and response

`SpectralGrid` separates the points used for numerical evaluation from the physical intervals in `SpectralCoverage`. A `BandResponse` retains the grid so that its coefficients have an unambiguous spectral axis.

Solid arrows point to objects retained through the named fields.

![A band response retains a grid with physical coverage and a spectral coordinate.](design/spectral-support.svg)

## Scientific algorithms

### Spectral support and quadrature

A [spectral grid](src/orsia_foundations/grid.py) has $n$ strictly increasing positive points $x_i$ in vacuum wavelength (nm) or wavenumber ($\mathrm{cm}^{-1}$). The zero-based indices in $B$ start new segments, each with at least two points. For a finite vector $f$ in grid order, the trapezoidal rule assigns each interval equally to its endpoints. Set $h_{-1}=h_{n-1}=0$. The half-widths for $0\le i<n-1$, point weights and integral are

$$
h_i=\begin{cases}0 & i+1\in B,\\(x_{i+1}-x_i)/2 & i+1\notin B,\end{cases}
\qquad q_i=h_{i-1}+h_i,\qquad I(f)=\sum_{i=0}^{n-1} q_i f_i.
$$

The weights $q_i$ have the coordinate unit. The points, weights, values and integral share one `float32` or `float64` precision. Physical coverage is a separate set of closed intervals and does not change $q$. In the same coordinate, coverage is sufficient only if both domains are known and every requested interval fits inside one declared interval.

A [spectral curve](src/orsia_foundations/curves.py) defines continuous support from its first to last wavelength knot in nm. For a query $\lambda$ between adjacent knots $\lambda_i,\lambda_{i+1}$ with values $v_i,v_{i+1}$, the interpolated value is

$$
t=\frac{\lambda-\lambda_i}{\lambda_{i+1}-\lambda_i},\qquad v(\lambda)=(1-t)v_i+t v_{i+1}.
$$

Interpolation uses the wider sample or query precision and returns values in query order and precision. Queries outside the closed interval raise `ValueError`.

### Reciprocal coordinates and band means

To change between nm and $\mathrm{cm}^{-1}$, the grid reverses the sample order. For matched indices $j=n-1-i$, the new point $y_j$, dimensionless transmission $T'_j$ and density $f'_j$ per target unit are

$$
y_j=10^7/x_i,\qquad T'_j=T_i,\qquad f'_j=f_i\left|\frac{dx}{dy}\right|_j=f_i\frac{x_i}{y_j}.
$$

Each break $b$ becomes $n-b$ in reverse break order. Each known coverage interval $[l,u]$ becomes $[10^7/u,10^7/l]$ in reverse interval order. Unknown coverage stays unknown. The grid recomputes trapezoidal weights in the target coordinate. The Jacobian preserves the continuous integral. [Discrete integrals](tests/test_grid.py) can differ because each grid has its own quadrature error.

For a dimensionless response $s_i\ge0$, [band averaging](src/orsia_foundations/bands.py) first removes the peak scale to limit overflow. It then constructs a normalized shape $a_i$, dimensionless coefficients $w_i$ and a mean in the units of $f$:

$$
p_i=\frac{s_i}{\max_j s_j},\qquad a_i=\frac{p_i}{I(p)},\qquad w_i=q_i a_i,\qquad \bar f=\sum_i w_i f_i.
$$

A zero peak or integral, loss of a positive sample during peak scaling or a nonfinite normalization raises `ValueError`. The coefficients already include quadrature and sum to one up to rounding. The mean therefore preserves a constant density and discards absolute sensitivity.

### Centered covariance and signed bias

For an ordered error vector $e$, let $b=\mathbb E[e]$ and $C=\mathbb E[(e-b)(e-b)^\top]$. A fixed map $W$ has one row per output and one column per input. The [covariance operations](src/orsia_foundations/covariance.py) transport bias and random error separately:

$$
b'=Wb,\qquad C'=WCW^\top.
$$

To preserve shared error sources without allocating an output square matrix, the implementation retains a diagonal or dense source covariance $Q$ and a projection $M$ with $C=MQM^\top$. Direct covariance uses $M=I$; a loading factor $L$ uses $M=L$ and $Q=I$. Propagation replaces $M$ by $WM$. Products use $Cv=M(Q(M^\top v))$, and each variance is $M_{i,:}Q M_{i,:}^\top$. Accumulation uses `float64`; matching operand precisions determine the result precision, and mixed inputs give `float64`.

For Gaussian sampling, the caller's generator supplies independent standard normal entries in $z$. A centered draw is $e_0=MFz$. For diagonal $Q$, $F=Q^{1/2}$. For dense $Q=U\operatorname{diag}(\lambda_i)U^\top$, $F=U\operatorname{diag}(\sqrt{\max(0,\lambda_i)})$. Sampling accepts singular covariance. The dense constructor rejects negative variances and checks symmetry and positive semidefiniteness with a tolerance of 32 input machine epsilons relative to the largest absolute entry. For $k\ge2$ sample rows $e_i^\top$, the empirical covariance is

$$
\bar e=\frac1k\sum_i e_i,\qquad \widehat C=\frac1{k-1}\sum_i(e_i-\bar e)(e_i-\bar e)^\top.
$$

The implementation scales columns by powers of two and subtracts the first row before centering in `float64`. It restores the original units on both covariance axes.

### Whitening in correlation coordinates

Whitening converts errors to unit covariance. For a nonempty axis with positive standard deviations $D_{ii}=\sqrt{C_{ii}}$, let $D$ be diagonal. Testing the correlation matrix $R$ makes the conditioning criterion independent of positive unit conversions. With a lower triangular factor $H$,

$$
R=D^{-1}CD^{-1}=HH^\top,\qquad B=H^{-1}D^{-1},\qquad BCB^\top=I.
$$

An unprojected diagonal covariance uses $H=I$. The dense path uses Cholesky factorization and requires $\lambda_{\min}(R)/\lambda_{\max}(R)>\tau$, where $0\le\tau<1$ is the caller's threshold. The operator divides by the standard deviations and solves a triangular system for each vector or matrix column.

For a projection of diagonal $Q$, whitening avoids rounding the covariance before [assessing rank](tests/test_covariance.py). A QR factorization of $(D^{-1}M Q^{1/2})^\top$ gives an upper triangular factor $U$ and $H=U^\top$. With $n$ output rows and $k$ source columns (only occupied columns for sparse maps), fewer than $n$ modes or $\sigma_{\min}(U)/\sigma_{\max}(U)\le\epsilon_{64}\max(n,k)$ indicates numerical singularity. Otherwise the singular value ratio must exceed $\sqrt\tau$. Here $\epsilon_{64}$ is `float64` machine epsilon.

Zero variance or detected rank loss gives `singular_covariance`. A failed conditioning threshold gives `ill_conditioned_covariance`. Projected outputs above 512 coordinates or a failed factorization give `whitening_unavailable`. The implementation leaves the supplied covariance unchanged.

### Forward differentiation

[ForwardDiff](src/orsia_foundations/forwarddiff.py) pairs a state $x$ with a seed matrix $V$ whose columns define perturbations. For a model $f$ with Jacobian $J_f$, each operation propagates its value and one tangent per direction. A dot denotes the tangent along one seed. The model output, product rule for $c=ab$ and chain rule for a scalar $y=g(x)$ are

$$
(x,V)\mapsto(f(x),J_f(x)V),\qquad \dot c=\dot a b+a\dot b,\qquad \dot y=g'(x)\dot x.
$$

The direction axis stays last through broadcasting and reductions. Values and tangents share a native `float32` or `float64` dtype. `jacobian` seeds consecutive columns of the identity, all at once or in blocks. It assembles tangents in parameter order and rejects changes in the model value or its dtype between blocks. An empty parameter vector requires one evaluation with zero directions.

For dimensionless exponents $x_i$ and nonnegative weights $w_i$ with $S=\sum_i w_i>0$, `weighted_exp_mean` differentiates the normalization as well as the numerator:

$$
\mu=\frac{\sum_i w_i e^{x_i}}{S},\qquad \dot\mu=\frac{\sum_i\left[w_i e^{x_i}\dot x_i+(e^{x_i}-\mu)\dot w_i\right]}{S}.
$$

The [native kernels](src/orsia_foundations/native/include/orsia_foundations/forwarddiff.h) use signed logarithms for this mean and for products $e^x\prod_j a_j$ with signed factors. For products with an affine exponent $x=c+\sum_j s_j u_j$ or a gain times a fixed-weight mean with $x_i=s_i u$, binary scaling delays rounding until the factors and tangents contribute. Cancellation can still limit accuracy. A nonfinite final value or tangent raises `FloatingPointError`.

For $\operatorname{exprel}(x)=(e^x-1)/x$ and $\operatorname{sinc}(x)=\sin(\pi x)/(\pi x)$, both values at zero are one. Their slopes at zero are $1/2$ and zero, respectively. For $|x|\le1/8$, the kernels use Taylor polynomials for the slopes to limit cancellation.

### Pupil rays and time support

[Pupil ray construction](src/orsia_foundations/radiometry.py) requires a time $t$ in elapsed SI seconds from the pose's UTC epoch, within its closed validity interval. The pose supplies an origin $o(t)$ in metres and a rotation $R(t)$ from optical axes to the International Terrestrial Reference Frame (ITRF). For an optical unit direction $d$ towards the scene, the returned ray is

$$
(o_{\mathrm{ITRF}},d_{\mathrm{ITRF}})=(o(t),R(t)d).
$$

Both vectors have three `float64` components. The ray rejects a direction whose norm differs from one by more than $10^{-10}$. Closed validity intervals can overlap at a single instant. [Optical windows](src/orsia_foundations/timebase.py) are half-open, so equal endpoints describe an empty slot.

## Public API by module

[Spectral coordinates and species](#spectral-coordinates-and-species) · [Numerical representations and indexing](#numerical-representations-and-indexing) · [Spatial and temporal support](#spatial-and-temporal-support) · [Radiance and measurement interfaces](#radiance-and-measurement-interfaces) · [Errors and execution](#errors-and-execution) · [Python differentiation interface](#python-differentiation-interface) · [Native differentiation interface](#native-differentiation-interface)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_foundations`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_foundations`](src/orsia_foundations/__init__.py) | `BandResponse`, `GasSpecies`, `GeographicPoint`, `SpectralCoordinate`, `SpectralCoverage`, `SpectralCurve`, `SpectralGrid`, `constants`, `convert_density`, `convert_spectral_coverage`, `convert_spectral_grid`, `convert_transmission` |

### Spectral coordinates and species

[`grid`](src/orsia_foundations/grid.py) · [`bands`](src/orsia_foundations/bands.py) · [`curves`](src/orsia_foundations/curves.py) · [`species`](src/orsia_foundations/species.py)

![Spectral coordinates and species: grid, SpectralCoordinate, SpectralCoverage, SpectralGrid, BandResponse, SpectralCurve, GasSpecies.](design/api-spectral-coordinates-and-species.svg)

[`constants`](src/orsia_foundations/constants.py)

![Spectral coordinates and species: constants.](design/api-spectral-coordinates-and-species-2.svg)

### Numerical representations and indexing

[`precision`](src/orsia_foundations/precision.py) · [`arrays`](src/orsia_foundations/arrays.py) · [`indexing`](src/orsia_foundations/indexing.py)

![Numerical representations and indexing: precision, arrays, indexing.](design/api-numerical-representations-and-indexing.svg)

### Spatial and temporal support

[`geography`](src/orsia_foundations/geography.py) · [`pose`](src/orsia_foundations/pose.py) · [`detector_mapping`](src/orsia_foundations/detector_mapping.py) · [`image`](src/orsia_foundations/image.py) · [`time`](src/orsia_foundations/time.py)

![Spatial and temporal support: GeographicPoint, pose, PoseTrack, OpticalDirections, DetectorCoordinates, image, PixelAddress, PixelAddresses, time.](design/api-spatial-and-temporal-support.svg)

[`time`](src/orsia_foundations/time.py) · [`timebase`](src/orsia_foundations/timebase.py)

![Spatial and temporal support: TimeInterval, OpticalWindows, TemporalSupports.](design/api-spatial-and-temporal-support-2.svg)

### Radiance and measurement interfaces

[`radiometry`](src/orsia_foundations/radiometry.py)

![Radiance and measurement interfaces: radiometry, RadianceStatus, PredictionStatus, PupilRay, PointwisePupilRadiance, RadianceSegment, TabulatedRadianceSpectrum, TabulatedPupilRadiance, HasRadianceTerms, PupilTimeBreaks, HasPupilTimeBreaks.](design/api-radiance-and-measurement-interfaces.svg)

[`measurement`](src/orsia_foundations/measurement.py)

![Radiance and measurement interfaces: MeasurementSpace, MeasurementResponse.](design/api-radiance-and-measurement-interfaces-2.svg)

### Errors and execution

[`covariance`](src/orsia_foundations/covariance.py) · [`execution`](src/orsia_foundations/execution.py)

![Errors and execution: covariance, Whitening, Covariance, CpuThreadPoolExecutor.](design/api-errors-and-execution.svg)

### Python differentiation interface

`Dual` supports indexing, unary signs, arithmetic, matrix multiplication and powers. Supported NumPy calls dispatch through `__array_ufunc__`. Comparisons, truth testing and implicit conversion to plain arrays would lose derivative information or change control flow. The corresponding operations reject these uses. The [C++ header](src/orsia_foundations/native/include/orsia_foundations/forwarddiff.h) implements scalar rules for native consumers. The Python buffer bindings in `native.forwarddiff_native` are internal.

The arithmetic operators return dual values. The conversion and dispatch methods include operations that explicitly reject a conversion.

[`forwarddiff`](src/orsia_foundations/forwarddiff.py)

![Python differentiation interface: forwarddiff, Dual, Dual · arithmetic.](design/api-python-differentiation-interface.svg)

[`forwarddiff`](src/orsia_foundations/forwarddiff.py) · [`orsia_foundations`](src/orsia_foundations/__init__.py)

![Python differentiation interface: Dual · conversions and dispatch, orsia_foundations.](design/api-python-differentiation-interface-2.svg)

### Native differentiation interface

`get_include()` locates the installed [C++ header](src/orsia_foundations/native/include/orsia_foundations/forwarddiff.h). In `orsia_foundations::forwarddiff`, `Dual<T>` carries one direction per scalar. `SignedLog<T>` stores the log of the absolute value and its sign. `Scaled<T>` separates a binary exponent from a fraction. The arithmetic helpers can therefore defer rounding until a product or sum is complete. `BinaryScaled` names `Scaled<double>`.

The header supplies unary negation, addition, subtraction, multiplication, division and the corresponding compound assignments for dual numbers. Signed logarithms support addition and multiplication. Scaled numbers support multiplication and division, with equality, addition and subtraction for `BinaryScaled`. The namespace functions group overloads under one name.

![Native differentiation interface: Dual, SignedLog, Scaled, Unary, Binary, Differentiation rules.](design/api-native-differentiation-interface.svg)

![Native differentiation interface: Elementary functions, Stable products.](design/api-native-differentiation-interface-2.svg)
