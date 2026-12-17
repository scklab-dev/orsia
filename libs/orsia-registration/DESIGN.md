# Orsia Registration design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## A sampling map shared by image processing and instrument studies

A processor that aligns two images needs the position to read in the moving image for each pixel of the reference grid. An instrument study can compare those same positions with known control points before interpolation changes the image values. `orsia-registration` therefore returns a **reference-to-moving map** with its reference support. [Orsia Geometry](../orsia-geometry/README.md#sample-using-a-reference-to-source-pixel-map) can use the map to resample the original data.

A coarse translation can locate the search region for a more detailed fit. Each [stage](src/orsia_registration/estimation.py) works on the original views and replaces the previous estimate with a complete map and its own uncertainty information. The sequence stops at the first `FitRejection`. The application decides whether a coarse alignment alone is usable. The [method selection guide](README.md#method-selection) relates the choice of estimator to mask coverage, image texture and photometry.

## Class relationships

### Composing a correspondence estimator

`CorrespondenceCoregistration` separates point selection, matching and transform estimation. The retained interfaces let a caller change one stage while keeping the other two fixed. The dashed arrow shows the successful result of `TransformEstimator.fit`. The resulting transform estimate associates a sampling map with the support on which the fit applies.

Solid arrows point to objects retained through the named fields. A dashed line with a hollow triangle points to a protocol the class implements.

![Separate interfaces select, match and fit points. The resulting estimate retains support and a linearization.](design/correspondences.svg)

The point estimator determines the family of maps that can explain the same paired coordinates. A fit can fail before a map is available. The caller must handle the rejection before using the transform.

![Three transform families implement the same estimation interface.](design/estimators.svg)

## Scientific algorithms

### Coordinates and support

The reference and moving views contain read-only `float32` or `float64` images $R,M$ and Boolean masks of the same shape as their respective images. Admitted values must be finite. In each view, $p=(r,c)^T$ denotes row and column in pixels from the centre of pixel $(0,0)$. A translation $T(p)=p+d$ assumes equal scales and axis orientations. Its sign follows from matching $R(p)$ with $M(p+d)$.

For correlation estimates, the inclusive reference rectangle is the intersection of the reference grid and the moving grid shifted by $-d$. Photometric fits bound the retained reference centres, and point fits bound the inlier reference points. These rectangles can contain mask holes. Sampling still requires a valid interpolation stencil.

### Global translation from phase

[Phase correlation](src/orsia_registration/direct.py) starts without a seed and requires equal image shapes. Along each axis, each view needs at least one pair of adjacent valid pixels with different intensities. Among $N$ pixels, at most $\max(1,\lfloor N/100\rfloor)$ may be invalid per view. At least one must be valid, and defects cannot touch, even diagonally. Unsupported masks raise `ValueError`.

For this estimate alone, each defect takes the mean of its in-bounds axial neighbours. If either view needed filling, the algorithm discards the zero frequency and keeps only modes whose amplitude in **each** spectrum exceeds $10\%$ of that spectrum's largest nonzero-frequency amplitude. The estimate fails if either axis lacks measured variation or, after filtering, has no retained mode with a nonzero frequency component along that axis.

Let $F_R,F_M$ be the resulting discrete Fourier transforms, with discarded modes set to zero. For machine precision $\epsilon$ of the real component, the phase correlation surface is

$$
P=F_R\overline{F_M},\qquad C=\mathcal F^{-1}\!\left(\frac{P}{\max(|P|,100\epsilon)}\right).
$$

The scikit-image routine `phase_cross_correlation` selects the first maximum of $|C|$ in row-major order. Along each axis of length $n$, it subtracts $n$ from indices above $\lfloor n/2\rfloor$. For `upsample_factor` $u>1$, the routine searches a square of $\lceil1.5u\rceil$ samples per side around that peak by local Fourier evaluation at spacing $1/u$ pixel. The resulting lag $s$ shifts the moving image into alignment, so the sampling displacement is $d=-s$. Periodic texture can give several plausible alignments.

### Translation from masked overlap

[Normalized cross-correlation](src/orsia_registration/correlation.py) rounds the seed translation to the nearest integer on each axis (ties to even), or starts at zero without a seed. It searches integer shifts within `search_radius` pixels on each axis of that starting point. For each shift $d$, let $S_d$ contain the positions $p$ where both $R(p)$ and $M(p+d)$ are valid. Subtract the respective means over these pairs to obtain vectors $x_d,y_d$ in matching order. The score is

$$
\rho(d)=\operatorname{clip}_{[-1,1]}\frac{x_d^T y_d}{\|x_d\|_2\,\|y_d\|_2}.
$$

The implementation scales each view by its peak absolute valid value when nonzero, centres its valid samples and uses FFT correlations to accumulate the pair statistics in `float64`. It rounds the mask correlation to get $|S_d|$. A shift needs at least `min_overlap` pairs and each centred pair vector's squared norm must exceed machine epsilon times the corresponding full view's centred energy.

The first maximum in row-major order must reach `min_score` and exceed every score outside its $3\times3$ neighbourhood by **more than** `peak_margin`. Insufficient overlap, lack of texture and an ambiguous peak give distinct rejections. The global estimate uses the integer maximum. Neither correlation method infers covariance from its peak.

### Subpixel translation on fixed support

[Photometric refinement](src/orsia_registration/photometric.py) compares the same pixels at every trial displacement. For seed $d_0$ (zero by default) and search radius $a$, keep a valid reference centre $p$ only when every moving pixel from $\lfloor p+d_0-a\rfloor$ through $\lceil p+d_0+a\rceil$ is in bounds and valid. An integral count of invalid pixels tests each rectangle. The retained set $S$ must reach `min_overlap`.

Let $B_M$ be bilinear interpolation of $M$. The fit starts at correction $h=0$, gain $g=1$ and offset $b=0$. Gain and offset stay fixed unless requested, in which case $g\ge0$ and $b$ is free. Let $\theta$ contain $h$ and any fitted photometric parameters. With $\|h\|_\infty\le a$, the objective and resulting translation are

$$
\min_{\theta}\ \sum_{p\in S}\left[\frac{gB_M(p+d_0+h)+b-R(p)}{\sigma}\right]^2,
\qquad d=d_0+\hat h.
$$

With `residual_sigma`, $\sigma$ is the supplied standard deviation of intensity differences. Otherwise both images use a common divisor: the largest absolute value among the retained targets and their enclosing moving search patch, or one if all are zero. The fit then uses $\sigma=1$ in scaled units.

SciPy's bounded `least_squares` uses three-point numerical derivatives for its trust-region steps. Its default stopping tests use tolerances of $10^{-8}$ on the cost change, step size and scaled gradient. The method rejects solver failure or an active bound.

For rank and covariance, a numerical step across a cell boundary can introduce a slope from a different cell. The fit instead differentiates the bilinear interpolant in the fitted cell. At a knot it takes the increasing side except at the upper image edge. For $x=p+d$ the residual Jacobian row is $J_p=(g\partial_r B_M(x),g\partial_c B_M(x),B_M(x),1)/\sigma$, omitting the last two entries for fixed gain and offset. Deficient column rank gives `unidentifiable`.

For independent, identically distributed residuals of known standard deviation, the translation covariance in $\mathrm{pixel}^2$ is the leading $2\times2$ block of $(J^TJ)^{-1}$. It remains unknown without `residual_sigma` or when either displacement component lies within $10^{-6}$ pixel of an integer, where the interpolation slope can change. This local estimate excludes uncertainty about competing alignments.

### Reference corners and local matches

[Shi–Tomasi selection and matching](src/orsia_registration/correspondences.py) produce absolute coordinate pairs $(p_i,q_i)$ in the reference and moving views. A corner needs intensity variation in two directions. For a square window $W_p$ of radius `radius`, the score is

$$
G(p)=\frac{1}{|W_p|}\sum_{x\in W_p}\nabla R(x)\nabla R(x)^T,\qquad s(p)=\lambda_{\min}(G(p)).
$$

The window and a one-pixel gradient margin must be valid. The score must reach `min_eigenvalue`. With a seed, the prediction must also fall inside the moving array. Each `tile_size` square retains the highest score, with the first row-major candidate winning ties. Both matchers restrict points to the seed's support and start from $q=T_0(p)$, or $q=p$ without a seed.

**Window correlation** takes a full square around each integer reference centre and searches around the rounded moving prediction using the masked score above. An optional quadratic refinement adds $-H^{-1}\nabla\rho$ to the peak, using centred differences on its $3\times3$ neighbourhood. The peak stays integral unless the neighbourhood is complete and finite, the Hessian $H$ is negative definite and both corrections are at most one pixel in magnitude. Successful matches use the original view origins.

**Pyramidal Lucas–Kanade** averages complete $2\times2$ blocks, admitting a block only if all four pixels are valid. It traverses the available common levels from coarse to fine. At level $\ell$ with scale $k=2^\ell$, each centre $x$ has coordinate $(x+0.5)/k-0.5$. The tracker samples a square template of $m$ offsets by bilinear interpolation. It fits the fixed-support correction above with unchanged photometry, unit residual scale and at least $\max(5,\lfloor m/2\rfloor)$ usable offsets. Success updates $q$ to $q+k\hat h$; a failed level leaves $q$ unchanged except at the finest level, where failure discards the match. Reverse tracking from $q$, seeded at $p$, must return within `cycle_tolerance` of $p$ in input pixels. Both matchers omit failed pairs and leave localization covariance unknown.

### Translation consensus and uncertainty

[Robust translation](src/orsia_registration/correspondences.py) tests every displacement $d_i=q_i-p_i$ as a centre. With `inlier_radius` $a$ in pixels, it maximizes $|I_i|$ and then minimizes $E_i$:

$$
I_i=\{j:\|d_j-d_i\|_2\le a\},\qquad E_i=\sum_{j\in I_i}\|d_j-d_i\|_2^2.
$$

Different masks tied for best count and error (relative tolerance $10^{-12}$, zero absolute tolerance) cause rejection. The winning set $I$ must reach `min_inliers` and stays fixed during fitting. Without point covariance, the estimate is $d=\sum_{i\in I}d_i/n$, where $n=|I|$. If requested under an independent, identically distributed displacement model and $n>1$, its conditional covariance is

$$
C_d=\frac{1}{n(n-1)}\sum_{i\in I}(d_i-d)(d_i-d)^T.
$$

With localization covariance $C$ in retained pair order $(p_i,q_i)$, let $D$ have diagonal blocks $[-I_2\;I_2]$, $A$ stack $n$ identity matrices $I_2$, and $z$ stack the $d_i$. Independent blocks or a dense $C$ give the generalized least-squares fit

$$
V=DCD^T,\qquad C_d=(A^TV^{-1}A)^{-1},\qquad d=C_d A^TV^{-1}z.
$$

The solver symmetrizes $V$, whitens with its Cholesky factor and solves by least squares. The fit fails if the factorization fails, the design loses rank or required covariance is unavailable. The reported covariance is conditional on the selected pairs.

### Affine and projective consensus

[Geometric fitting](src/orsia_registration/geometric.py) uses a nonsingular affine linear part $L$ and offset $b$, or a nonsingular homography $H$ acting on $\tilde p=(r,c,1)^T$. For $H\tilde p=(u,v,w)^T$ the maps are

$$
T_A(p)=Lp+b,\qquad T_H(p)=(u/w,v/w)^T.
$$

Random sample consensus (RANSAC) draws three pairs for an affine map or four for a homography using the supplied random generator. It skips samples with a collinear triple in either view. Each trial counts forward residuals $\|T(p_i)-q_i\|_2$ **strictly below** `inlier_radius` in moving pixels. Within `max_trials`, scikit-image favours the largest consensus, breaking ties by the smaller sum of squared residuals over all pairs. It refits the winning consensus without weights. The final mask keeps only members of that consensus still below the radius after refitting, in input order.

The input and retained points must span both planes. The consensus and final mask must each reach `min_inliers`. A missing or singular fit fails. The [homography checks](src/orsia_registration/transforms.py) also reject a denominator numerically indistinguishable from zero at a support corner or a change of sign across corners, since a pole would invalidate the map there. These fits ignore point covariance and report no parameter covariance.

### Native pixel coordinates

[View preparation](src/orsia_registration/views.py) crops and decimates values and masks together. Let $o_R,o_M$ be native crop origins and $S_R,S_M$ diagonal matrices of positive pixel strides. For a native reference position $x$, the fitted view map $T$ gives

$$
p=S_R^{-1}(x-o_R),\qquad T_{\mathrm{native}}(x)=o_M+S_M T(p).
$$

Support membership is tested at $p$. The coordinate Jacobian with respect to the fitted parameters becomes $S_M J_T(p)$, where $J_T$ is the view map's parameter Jacobian. The parameter units and covariance stay in the fitted basis.

## Public API by module

[Sampling maps and views](#sampling-maps-and-views) · [Direct estimation](#direct-estimation) · [Point matching and geometric fits](#point-matching-and-geometric-fits)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_registration`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_registration`](src/orsia_registration/__init__.py) | `Affine`, `CoregistrationMethod`, `CorrespondenceCoregistration`, `FitRejection`, `HasReferencePoints`, `ImageView`, `PixelBounds`, `Homography`, `ImageTransform`, `PointCorrespondences`, `PointMatcher`, `PointSelector`, `ReferencePoints`, `ReferenceSupport`, `RegistrationSequence`, `RobustAffine`, `RobustHomography`, `RobustTranslation`, `TransformEstimate`, `TransformEstimator`, `TransformFit`, `TransformLinearization`, `NormalizedCrossCorrelation`, `PhaseCorrelation`, `PhotometricTranslation`, `PyramidalLucasKanade`, `ShiTomasi`, `WindowCorrelation` |

### Sampling maps and views

[`transforms`](src/orsia_registration/transforms.py) · [`estimation`](src/orsia_registration/estimation.py)

![Sampling maps and views: transforms, ReferenceSupport, PixelBounds, ImageTransform, Affine, Homography, TransformLinearization, TransformEstimate, FitRejection, ImageView, CoregistrationMethod.](design/api-sampling-maps-and-views.svg)

[`estimation`](src/orsia_registration/estimation.py) · [`views`](src/orsia_registration/views.py)

![Sampling maps and views: RegistrationSequence, views.](design/api-sampling-maps-and-views-2.svg)

### Direct estimation

[`direct`](src/orsia_registration/direct.py) · [`correlation`](src/orsia_registration/correlation.py) · [`photometric`](src/orsia_registration/photometric.py)

![Direct estimation: NormalizedCrossCorrelation, PhaseCorrelation, PhotometricTranslation, correlation, photometric, InterpolationView, LocalTranslationFit.](design/api-direct-estimation.svg)

### Point matching and geometric fits

[`correspondences`](src/orsia_registration/correspondences.py)

![Point matching and geometric fits: HasReferencePoints, ReferencePoints, PointCorrespondences, TransformFit, PointSelector, PointMatcher, TransformEstimator, CorrespondenceCoregistration, RobustTranslation, ShiTomasi.](design/api-point-matching-and-geometric-fits.svg)

[`correspondences`](src/orsia_registration/correspondences.py) · [`geometric`](src/orsia_registration/geometric.py)

![Point matching and geometric fits: WindowCorrelation, PyramidalLucasKanade, RobustAffine, RobustHomography.](design/api-point-matching-and-geometric-fits-2.svg)
