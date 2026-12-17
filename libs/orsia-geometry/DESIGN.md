# Orsia Geometry design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## A common ground reference for processing and observation planning

At each exposure time, the instrument's detector projection maps a continuous `(row, column)` coordinate to an optical direction. The ground contact also depends on the pupil position, the optical axes and the surface along the ray. `orsia-geometry` keeps these inputs separate so that a processor can revise the navigation or terrain model while retaining the original detector coordinates and times.

For instrument studies, the same [optical pose](README.md#choose-platform-pointing) supplies the rays used to predict ground motion and the rays used to locate an exposure. A planner can check a nominal command before a simulation applies a shared realization of platform jitter to all mounts. Geometry provides travel times, motion checks and regions of common coverage. [Orsia Instrument](../orsia-instrument/README.md#plan-a-scan) sets the read schedule and selects observations.

A centre locates one direction at one time. A footprint describes the area reached by a pixel during exposure. Keeping both representations also lets a processor [remap supplied observations](README.md#transfer-measurements-to-a-grid) without reconstructing the orbit or camera. The distinction determines whether the result estimates a point value, an area mean or the fraction of a cell observed in every band.

## Class relationships

### Orbit, pointing and motion constraints

A platform combines a trajectory with a pointing law or a supplied attitude. The optional jitter history describes realized motion. The agility model supplies constraints for assessing a command sequence. The two classes named `GroundLocations` below belong to `geolocation.rays` and `sights` respectively. The former describes ray intersections and the latter groups locations for instrument sights.

Solid arrows point to objects retained through the named fields. Dashed arrows identify inputs and results as labelled. A dashed line with a hollow triangle points to a protocol the class implements. A solid line with a hollow triangle points to the base class.

![Pointing, optional jitter and agility define the platform motion model.](design/pointing.svg)

A sampling method prepares an interpolator for the selected support. The linear interface exposes coefficients for propagating errors, while the coverage interface reports the sampled area. A caller that only needs the values can use the common evaluator.

![Sampling method implementations and the capabilities of their prepared interpolators.](design/interpolation.svg)

## Scientific algorithms

### Dated positions and velocities

A trajectory returns position $p$ in metres and coordinate velocity $v$ in metres per second at each requested time $t$. Times are elapsed SI seconds from a UTC epoch, including leap seconds. The trajectory accepts both ends of its validity interval and preserves query order and repeated dates. Cartesian batches use `float64` arrays of shape `(N, 3)` in $(x,y,z)$ order.

The [propagation backend](src/orsia_geometry/orbit/propagation/satkit_backend.py) uses SatKit with two distinct initial conditions. SGP4 propagates model-specific mean elements with WGS72 and AFSPC conventions in the True Equator, Mean Equinox frame (TEME). Numerical propagation starts from a Cartesian state in the Geocentric Celestial Reference System (GCRS), optionally obtained from elliptic osculating elements. It integrates one arc with `rkv98` and interpolates that arc for subsequent queries. With $S$ the enabled subset of the Sun and Moon, the force model is

$$
\dot p=v,\qquad \dot v=g_{\mathrm{EGM96}}(p,t)+\sum_{j\in S} g_j(p,t),
$$

where $g_j$ is third-body acceleration relative to Earth. Gravity order and degree satisfy $0\le m\le n\le70$. Drag, radiation pressure, tides and relativity are excluded. Frame precomputation requires [Earth orientation data](reference.md#earth-orientation-data) from $240$ s before the arc to $7560$ s after it.

For a sampled GCRS [ephemeris](src/orsia_geometry/orbit/ephemeris.py), cubic Hermite interpolation preserves position and velocity at each node. Between adjacent nodes $t_0<t_1$, set $h=t_1-t_0$, $u=(t-t_0)/h$, $D=(p_1-p_0)/h$, $A=3D-2v_0-v_1$ and $B=v_0+v_1-2D$. Differentiating the same polynomial gives the velocity:

$$
p(t)=p_0+hu(v_0+uA+u^2B),\qquad v(t)=v_0+2uA+3u^2B.
$$

[Frame transformations](src/orsia_geometry/frames.py) apply the dated rotation to positions and directions. For a state entering the International Terrestrial Reference Frame (ITRF), the velocity also includes the Earth-spin correction $v_E=Rv-\omega_E\times(Rp)$, where $R$ maps the source frame to ITRF and $\omega_E$ is Earth's spin in ITRF. The inverse adds the spin term before rotating back. This convention omits other time derivatives of the frame rotation.

### WGS84 coordinates and nadir motion

[Geodetic conversion](src/orsia_geometry/earth/geodetic.py) uses latitude $\phi$ and longitude $\lambda$ in radians and height $h$ in metres along the ellipsoid normal. With semimajor axis $a=6378137$ m, flattening $f=1/298.257223563$, $e^2=f(2-f)$ and $w=1-e^2\sin^2\phi$, the prime vertical and meridian radii are $N=a/\sqrt w$ and $M=N(1-e^2)/w$. The ITRF position is

$$
P(\phi,\lambda,h)=\begin{pmatrix}
(N+h)\cos\phi\cos\lambda\\
(N+h)\cos\phi\sin\lambda\\
(N(1-e^2)+h)\sin\phi
\end{pmatrix}.
$$

For the inverse, set $\rho=\sqrt{x^2+y^2}$, $\lambda=\operatorname{atan2}(y,x)$ and $\phi_0=\operatorname{atan2}(z,\rho(1-e^2))$. Iterate $\phi_{k+1}=\operatorname{atan2}(z+e^2N(\phi_k)\sin\phi_k,\rho)$ until all changes are at most $2\times10^{-16}$ rad or ten updates are complete. The last latitude gives $h=\rho\cos\phi+z\sin\phi-a\sqrt w$.

The platform and its nadir point $q=P(\phi,\lambda,0)$ share angular rates. With local east and north unit vectors $e_E$ and $e_N$, the [pointing laws](src/orsia_geometry/geolocation/pointing.py) scale the two horizontal components of ITRF velocity separately:

$$
\dot q=\frac{N}{N+h}(v\cdot e_E)e_E+\frac{M}{M+h}(v\cdot e_N)e_N.
$$

### Pointing and mounted optical pose

A platform uses a supplied attitude or a pointing law. The law chooses a target $Q$: the current nadir $q(t)$, a fixed ITRF site, or $q(r+\alpha(t-r))$ for a scan with reference time $r$ and speed ratio $0\le\alpha\le1$. Only the target time changes. The platform remains at $p(t)$, and the current nadir velocity determines roll.

Write $\widehat u=u/\|u\|$. Define the frame $F(z,b)=[y\times z,\ y,\ z]$ for unit $z$ and $y=\widehat{z\times b}$. With $z=\widehat{Q-p}$, the nominal platform-to-ITRF rotation is $R_0=F(z,\dot q)$. Undefined directions or projections raise `ValueError`.

For `StareAt` with a mounted ray, let $o$ and $k$ be the pupil offset and unit ray in platform axes. The site distance $D=\|Q-p\|$ must exceed $\|o\|$. Set $l=o-(o\cdot k)k$. The forward intersection with the sphere of radius $D$ gives a platform-frame target direction $z_p$. Aligning the two target frames aims the mounted ray at the site and aligns projected platform $+X$ with the projected track:

$$
z_p=\frac{l+\sqrt{D^2-\|l\|^2}\,k}{D},\qquad R_0=F(z,\dot q)F(z_p,e_X)^\top.
$$

The [jitter history](src/orsia_geometry/geolocation/jitter.py) linearly interpolates rotation vectors in radians componentwise before converting them to rotations $J(t)$, with $J=I$ in the absence of jitter. For maximum spacing $\Delta t_{\max}$ over duration $T$, the Gaussian model draws independent zero-mean components with the supplied standard deviations at $1+\lceil T/\Delta t_{\max}\rceil$ uniformly spaced knots. Reusing the history makes the motion independent of the exposure sampling times. For mount offset $o$, optical-to-platform rotation $C$ and optical unit direction $d_i$, the [pose](src/orsia_geometry/geolocation/pose.py) gives pupil $O$, optical rotation $R_i$ and straight ray $X(s)$ in ITRF:

$$
R=R_0J,\qquad O=p+Ro,\qquad R_i=RC,\qquad d=R_i d_i,\qquad X(s)=O+sd,\quad s\ge0.
$$

### First surface contact and visibility

`detector_to_ground` traces only directions supported by the detector projection. For these directions and for directly supplied rays, the first contact determines the ground coordinates. A ray can meet the surface before reaching the intended site.

For [ellipsoid contact](src/orsia_geometry/earth/ellipsoid.py), let $L=\operatorname{diag}(a,a,a(1-f))$, $u=L^{-1}O$ and $b=L^{-1}d$. The first hit is $X(s)$ at the smallest nonnegative root of

$$
As^2+2Bs+C=0,\qquad A=b\cdot b,\quad B=u\cdot b,\quad C=u\cdot u-1.
$$

For $\Delta=B^2-AC\ge0$, the solver forms $q_*=-B-\operatorname{copysign}(\sqrt\Delta,B)$ to avoid cancellation and tests $q_*/A$ and $C/q_*$ (zero when $q_*=0$). A negative discriminant or two negative roots give `MISS`. A surface origin can hit at zero.

For [terrain contact](src/orsia_geometry/earth/terrain.py), the clearance is $c(s)=h(X(s))-H(\phi(X(s)),\lambda(X(s)))$. The surface $H$ uses ellipsoidal heights on increasing latitude and longitude axes. Bilinear geolocation requires all four cell corners, even at a node. Direct `ElevationGrid.heights_at` queries can return the stored node value alone. Internal grid lines select the higher-index cell. Quadratic or cubic tensor splines require a complete grid. Their largest coefficient raises the caller's terrain ceiling if necessary to account for overshoot. The caller must bound terrain even in gaps and beyond the grid.

The search requires a pupil at geocentric radius $6\times10^6$ to $10^9$ m and height above the effective ceiling $H_{\max}$ by more than $10^{-6}$ m. It examines the forward interval inside a sphere of radius $a+H_{\max}+10^{-6}$ m, stopping at the target range if supplied. For each interval, the midpoint tangent plane bounds ray height from below. Where the global ceiling cannot exclude contact, the search bounds terrain over the angular extent of the interval using clipped bilinear patch corners or spline values and derivative bounds. A strictly positive lower bound on clearance discards the interval. Otherwise the search bisects it, near half first, down to a width of $0.01/128$ m.

The bracket begins at the first possible contact and ends at the first interval endpoint confirmed below terrain or at the known target. A bracket at most $\delta=0.01$ m wide gives a hit at its midpoint. Exhausting a clear ray gives `MISS`. Missing support that prevents a decision, a wider unresolved bracket or exhaustion of the 16384 search iterations gives `INDETERMINATE`.

For the [inverse projection](src/orsia_geometry/geolocation/detector.py), a surface target $G$ at range $D=\|G-O\|>0$ gives $d=(G-O)/D$ and $d_i=R_i^\top d$. The detector maps $d_i$ to continuous `(row, column)` coordinates. Angular field tests instead require positive optical $z$ and $(x/z,y/z)$ inside at least one lower-inclusive, upper-exclusive rectangle. Unsupported directions give `OUT_OF_FIELD`.

[Visibility](src/orsia_geometry/geolocation/rays.py) on the ellipsoid requires an exterior pupil. For $I=a\,d\cdot L^{-2}G$, $I<-10^{-12}$ means visible and $I>10^{-12}$ means occluded. With terrain bracket $[s_0,s_1]$, $D-s_1>\delta$ means occluded and $D-s_0\le\delta$ means visible. Unresolved cases remain indeterminate. Only `OK` returns usable detector coordinates.

### Pushbroom crossing time

For a fixed physical row or column with optical unit plane normal $n_i$, the [crossing solver](src/orsia_geometry/geolocation/pushbroom.py) requires a continuous, strictly monotone residual on one sweep:

$$
F(t)=n_i\cdot R_i(t)^\top\widehat{G-O(t)}.
$$

A single endpoint with $|F|\le32\epsilon$ qualifies, where $\epsilon$ is `float64` machine epsilon. Two qualifying endpoints or an undefined residual leave the crossing indeterminate. Otherwise equal endpoint signs give `OUT_OF_FIELD`. For opposite signs, bisection keeps the half containing the sign change. It accepts a midpoint with $F=0$, or with both bracket width at most $10^{-10}$ s and $|F|\le10^{-10}$. Failure to advance or converge within 128 iterations leaves the result indeterminate. The solver projects the target at the candidate time and returns the time and both coordinates only for a visible, supported projection within $10^{-7}$ pixel of the fixed coordinate.

### Ground speed and scan timing

[Ground motion](src/orsia_geometry/geolocation/travel.py) uses the WGS84 ellipsoid without relief. At contact $G$, let $n=\widehat{L^{-2}G}$ and let $\omega$ be the platform angular velocity relative to ITRF, rotated from body axes into ITRF. The rigid velocity $v_r$ holds range fixed. Adjusting the range rate to enforce $n\cdot\dot G=0$ gives

$$
v_r=v+\omega\times(G-p),\qquad \dot G=v_r-d\frac{n\cdot v_r}{n\cdot d}.
$$

`ground_speeds` returns $\|\dot G\|$ and $\|\dot q\|$ in m/s, or `None` for a miss or $|n\cdot d|\le\sqrt\epsilon$. With only pupil poses, `nadir_motion` estimates the pupil's nadir speed from a chord divided by elapsed time, using up to $0.05$ s on either side of the interval midpoint. It also returns the midpoint pupil height.

The separation of two simultaneous contacts is their ITRF chord length. For one direction over time, the [travel clock](README.md#measure-ground-travel) accumulates length so that both legs of a reversal contribute. On an interval of duration $T$, start with $S_0=0$. For a segment with endpoint contacts $G_0,G_1$ and midpoint contact $G_m$, define

$$
c=\|G_1-G_0\|,\qquad e=\|G_m-G_0\|+\|G_1-G_m\|-c.
$$

Bisect in time order while a distinct midpoint exists and either duration exceeds $\min(0.05\,\mathrm{s},T/16)$ or $e>\max(\eta,10^{-10}c)$, with $\eta=10^{-8}$ m. Without a distinct midpoint use $e=0$. Each accepted segment adds $c+4e/3$ to $S$. The clock rejects any sampled miss, a pupil on or below the ellipsoid or total travel at most $\eta$.

For finite requested distance $D\ge0$, take the first index $j$ with $S_j\ge D-\eta$. If no such index exists, the clock returns $+\infty$. If $S_j\le D+\eta$, it returns $t_j$. Otherwise Brent's method solves the following equation on the preceding segment with absolute time tolerance $10^{-13}$ s, using partial chord $b(t)=\|G(t)-G(t_{j-1})\|$:

$$
S_{j-1}+b(t)+(S_j-S_{j-1}-c)\left(\frac{b(t)}{c}\right)^3=D.
$$

The trace must resolve changes of direction. The tolerances control numerical refinement, not physical pointing accuracy.

### Platform motion checks for planning

The [command checker](src/orsia_geometry/geolocation/agility.py) removes jitter and checks the supplied slew and tracking law from availability $t_a$ through the last integration end. The tracking join $t_j$ is the slew end, or $t_a$ without a slew. For first integration time $t_f$, require $t_a\le t_j\le t_f$ and $t_f-t_j\ge t_{\mathrm{settle}}$. The settling test is waived for an initially settled state without a slew. At each join the GCRS attitude matrix and body rates must agree within $10^{-12}$ per entry in their respective units.

At both endpoints of each phase and at each supplied profile time, the checker decomposes $R_{\mathrm{nadir}}^\top R_0$ into intrinsic ZYX angles. It orders the result as a vector $\theta$ of roll, pitch and yaw relative to simultaneous nadir. The profile supplies angular rates and accelerations relative to GCRS in body XYZ. The componentwise limits in rad, rad/s and rad/s² are inclusive:

$$
\theta_{\min}\le\theta\le\theta_{\max},\qquad |\omega|\le\omega_{\max},\qquad |\dot\omega|\le a_{\max}.
$$

A demonstrated violation, including a mismatched supplied slew, gives `failed`. A mismatch without a supplied transition leaves the command `unverified`. A positive-duration phase needs exhaustive extrema and continuity guarantees or guaranteed bounds inside all limits. Conforming samples alone cannot prove feasibility. Missing evidence or an empty command leaves the result `unverified` unless a violation is established. Only `passed` supplies a settled state at the last integration end for the next command.

### Pixel footprints and common ground coverage

[Footprint tracing](src/orsia_geometry/sights.py) samples each nonempty shutter window $[a,b)$ at the distinct points of a uniform grid from $a$ to the representable predecessor of $b$ toward $a$, with $\max(1,\lceil(b-a)/\Delta t\rceil)$ subdivisions for time step $\Delta t$. At each time it bisects each angular edge between unit rays $u,v$ at $\widehat{u+v}$ until both the angular step and the ground tolerance are met. The ground error is the distance from the projected midpoint to the endpoint segment in geocentric metres, using zero height for the three horizontal positions. An edge that still fails at depth 20 leaves the patch unresolved.

The sign of $\sum_j(u_j\times u_{j+1})\cdot\bar u$ around each closed ring, with $\bar u$ the first ring's mean direction, distinguishes exteriors (positive) from holes (negative). Each patch subtracts holes while retaining nested exterior islands. The footprint $P_i$ of read $i$ is the union of resolved patches in a continuous terrain chart. Disjoint parts stay separate. Missing samples yield `INCOMPLETE` with any recovered patches. A known empty union gives `EMPTY`; an invalid union or a remaining hole gives `INVALID` without contours.

[Coverage comparison](src/orsia_geometry/footprints.py) projects the selected contours into a common metric coordinate reference system (CRS). For two groups of reads $A,B$, form $U_A=\bigcup_{i\in A}P_i$ and $U_B$ analogously. With $|\cdot|$ denoting planar area, the shared area and fractions are

$$
K=|U_A\cap U_B|,\qquad f_A=K/|U_A|,\qquad f_B=K/|U_B|.
$$

An unknown area gives `None`. A fraction also gives `None` if its numerator is unknown or its denominator is unknown or zero. A known empty union establishes $K=0$ even if the other union is unknown. For cell $C$ and admitted groups $\mathcal G_C$, `common_region` instead constructs $B_C=C\cap\bigcap_{A\in\mathcal G_C}U_A$ from complete sources only. No groups or an empty group give an empty region. Unknown sources make the resulting fraction $\min(1,|B_C|/|C|)$ a lower bound.

### Continuous scene selection

The [scene search](src/orsia_geometry/scenes.py) expresses $\bigcup_C B_C$ and the site $(s,x)$ in metres from the first corner of a straight orthogonal grid. Rows advance along track and columns to the right. For grid length $H$, requested length $L$ and along-track margin $m_s$ expressed as a fraction of length, the permitted starts are

$$
I=[0,H-L]\cap[s-L,s]\cap[s-L/2-Lm_s,s-L/2+Lm_s].
$$

For nonempty $I$, test its endpoints, the centred start clipped to $I$, and every start in $I$ that places either cut at a contour vertex. Add midpoints between consecutive distinct events. For a square in samples, instead test whole-row starts with as many consecutive rows as columns. In either mode, clip the union to each trial interval. Retain a polygon component only if its closure covers the site and both cuts intersect it over positive widths. A point contact cannot connect two interiors.

For start $t$ and maximal unbroken segment $[l,r]$ containing the site across track at $s$, set $W=r-l>0$. With $m_x$ the across-track margin, divide both input percentages by 100 and apply

$$
e_s=s-t-L/2,\qquad e_x=x-(l+r)/2,\qquad |e_s|\le Lm_s,\quad |e_x|\le Wm_x.
$$

The search yields qualifying scenes in ascending start order. Each scene lists the distinct source positions contributing positive area in source order and exposes the cost $|e_s|/L+|e_x|/W$ for downstream selection. If no component qualifies, the result is empty.

### Centre interpolation and area averaging

An [affine raster](src/orsia_geometry/remap/grids/affine.py) maps column $c$ and row $r$ to the centre $A(c+1/2,r+1/2)^\top+b$, where $A$ contains the column and row steps and $b$ is the first corner. A supplied reference-to-source map gives fractional native centre indices directly. For a geolocated image, the [mesh inverse](src/orsia_geometry/remap/image/coordinates.py) finds these indices from valid horizontal positions. It indexes complete four-centre cells, remaining valid edges and isolated centres. Geographic cells use a common longitude branch spanning less than half a turn and test targets shifted by $0,\pm2\pi$.

For row and column fractions $u,v$ within a cell, let $a=P_{10}-P_{00}$, $b=P_{01}-P_{00}$ and $k=P_{11}-P_{10}-P_{01}+P_{00}$ be differences of centre positions. For target offset $y$ from $P_{00}$, eliminating $v$ with the planar cross product gives a quadratic in $u$:

$$
y=ua+v(b+uk),\qquad (y-ua)\times(b+uk)=0.
$$

Solve for $v$ using the largest absolute component of $b+uk$. A collapsed span matching the target admits both endpoints. Check both coordinates and the unit square, testing cell edges when the polynomial vanishes identically. Shared matches within $10^{-8}$ native pixels count once. Distinct inverse positions give `AMBIGUOUS`; no match yields no value. Gaps in geometry remain separate from the measurement mask.

[Nearest sampling](src/orsia_geometry/remap/image/resampling.py) rounds each index to the nearest centre, breaking ties toward the larger index. Bilinear sampling uses $w_{ij}=b_i(u)b_j(v)$ with $b_0(z)=1-z$ and $b_1(z)=z$. The value $\sum_{i,j=0}^1 w_{ij}V_{ij}$ requires every source with nonzero weight to be admitted. Neither method extrapolates or replaces a rejected contributor.

Local polygons can use [orthographic projection](src/orsia_geometry/earth/projection.py). Subtract the origin's zero-height WGS84 position from each zero-height ground position and project the difference onto the origin's east and north axes. The two geodetic normals must have a positive dot product. Areas in this chart are planar approximations.

For [area sampling](src/orsia_geometry/sampling.py), let $D_i=C\cap P_i$ be the positive-area intersections of admitted sources with the target cell. The default raw weights are $a_i=|D_i|$. [Local footprint gridding](src/orsia_geometry/remap/footprints/gridding.py) also accepts finite nonnegative custom weights. Retain only positive weights, giving index set $J$. For nonempty $J$ the mean and covered area are

$$
\bar V_C=\sum_{i\in J}\frac{a_i}{\sum_{j\in J}a_j}V_i,\qquad A_C=\left|\bigcup_{i\in J}D_i\right|.
$$

Repeated coverage contributes to the mean once per read and to covered area once per ground location. Without a contributor the value is NaN. An incomplete admitted footprint can leave a calculable mean with unknown total coverage. Built-in weights use `float64`; final values retain source precision. The [status codes](reference.md#interpret-resampling-status-codes) distinguish failures by method.

### Solar reflection paths in local coordinates

[Local reflection](src/orsia_geometry/geolocation/paths.py) transforms the pupil and direction into a Cartesian scene frame. A descending ray meets either the plane of the lowest atmospheric interface or a triangulated height grid. Each rectangle splits along the diagonal from $(x_{\min},y_{\min})$ to $(x_{\max},y_{\max})$. Within each triangle the clearance is affine. For endpoint clearances $c_0>0$ and $c_1\le0$ on a range interval $[s_0,s_1]$, the first crossing in traversal order is

$$
s=s_0+(s_1-s_0)\frac{c_0}{c_0-c_1}.
$$

A missing facet before contact or a hit on an edge gives `UNKNOWN_SURFACE`. For facet slopes $(g_x,g_y)$, the incidence cosine is $\mu=\widehat{(-g_x,-g_y,1)}\cdot d_\odot$ with unit direction $d_\odot$ toward the Sun. Nonpositive incidence or a verified blocker up to the terrain ceiling gives `SHADOW`. Missing support or a locally incident but nonascending solar ray leaves illumination unknown. The flat model uses zero slopes and returns `None` for a miss or darkness.

For an illuminated point $G$, both paths start at $G$ and end at the atmospheric top, with the view path truncated at the pupil if closer. In each outgoing direction $d$, insert the distinct interior distances $(b-G_j)/d_j$ for each crossed boundary $b$ on axis $j$ with $d_j\ne0$. Sorting these distances together with the endpoints gives the vertices $G+sd$ for integration by the scene model.

## Public API by module

[Reference surfaces](#reference-surfaces) · [States and propagation](#states-and-propagation) · [Platform motion and targets](#platform-motion-and-targets) · [Ray and detector locations](#ray-and-detector-locations) · [Coverage and sampling](#coverage-and-sampling) · [Raster and footprint remapping](#raster-and-footprint-remapping) · [Image remapping](#image-remapping)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_geometry`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

The following import paths expose the same objects as their defining modules.

| Import path | Additional exports |
| --- | --- |
| [`orsia_geometry.grids`](src/orsia_geometry/grids.py) | `RasterGrid` |

### Reference surfaces

[`earth.ellipsoid`](src/orsia_geometry/earth/ellipsoid.py) · [`earth.geodetic`](src/orsia_geometry/earth/geodetic.py) · [`earth.projection`](src/orsia_geometry/earth/projection.py) · [`earth.terrain`](src/orsia_geometry/earth/terrain.py) · [`terrain`](src/orsia_geometry/terrain.py)

![Reference surfaces: earth.ellipsoid, earth.geodetic, earth.projection, ElevationGrid, TerrainSurface, TerrainTile, GroundHitStatus, Terrain.](design/api-reference-surfaces.svg)

[`terrain`](src/orsia_geometry/terrain.py) · [`earth.footprints`](src/orsia_geometry/earth/footprints.py)

![Reference surfaces: Wgs84Terrain, earth.footprints, FootprintSupport, ProjectedFootprints.](design/api-reference-surfaces-2.svg)

### States and propagation

[`frames`](src/orsia_geometry/frames.py) · [`orbital_data`](src/orsia_geometry/orbital_data.py) · [`orbit.elements`](src/orsia_geometry/orbit/elements.py) · [`orbit.ephemeris`](src/orsia_geometry/orbit/ephemeris.py)

![States and propagation: frames, CartesianStates, orbital_data, OsculatingElements, SGP4MeanElements, Ephemeris.](design/api-states-and-propagation.svg)

[`orbit.propagation.numerical`](src/orsia_geometry/orbit/propagation/numerical.py) · [`orbit.propagation.sgp4`](src/orsia_geometry/orbit/propagation/sgp4.py) · [`orbit.propagation.satkit_backend`](src/orsia_geometry/orbit/propagation/satkit_backend.py)

![States and propagation: NumericalPropagator, SGP4Propagator, orbit.propagation.satkit_backend.](design/api-states-and-propagation-2.svg)

### Platform motion and targets

[`geolocation.target`](src/orsia_geometry/geolocation/target.py) · [`geolocation.pointing`](src/orsia_geometry/geolocation/pointing.py) · [`geolocation.jitter`](src/orsia_geometry/geolocation/jitter.py) · [`geolocation.pose`](src/orsia_geometry/geolocation/pose.py)

![Platform motion and targets: GroundPoint, geolocation.pointing, Nadir, StareAt, AlongTrackScan, JitterHistory, GaussianJitter, geolocation.pose, OpticalMount.](design/api-platform-motion-and-targets.svg)

[`geolocation.pose`](src/orsia_geometry/geolocation/pose.py) · [`geolocation.agility`](src/orsia_geometry/geolocation/agility.py)

![Platform motion and targets: OpticalPoseModel, Platform, geolocation.agility, PlatformState, Slew, MotionBounds, MotionProfile, PlatformAgility, PlatformCheck.](design/api-platform-motion-and-targets-2.svg)

[`geolocation.travel`](src/orsia_geometry/geolocation/travel.py) · [`scenes`](src/orsia_geometry/scenes.py)

![Platform motion and targets: geolocation.travel, scenes, Scene.](design/api-platform-motion-and-targets-3.svg)

### Ray and detector locations

[`geolocation.status`](src/orsia_geometry/geolocation/status.py) · [`geolocation.rays`](src/orsia_geometry/geolocation/rays.py) · [`geolocation.detector`](src/orsia_geometry/geolocation/detector.py) · [`geolocation.pushbroom`](src/orsia_geometry/geolocation/pushbroom.py) · [`geolocation.paths`](src/orsia_geometry/geolocation/paths.py)

![Ray and detector locations: GeolocationStatus, geolocation.rays, GroundLocations, geolocation.detector, DetectorProjection, DetectorLocations, geolocation.pushbroom, ScanPlaneCrossings, geolocation.paths, LocalSceneFrame, SolarPathGeometry.](design/api-ray-and-detector-locations.svg)

[`geolocation.paths`](src/orsia_geometry/geolocation/paths.py) · [`sights`](src/orsia_geometry/sights.py)

![Ray and detector locations: LocalTerrain, TerrainPathStatus, sights, LineOfSight, LinesOfSight, MissingBoundary, InstrumentViewingGeometry, GroundLocations, FootprintDiscretization.](design/api-ray-and-detector-locations-2.svg)

### Coverage and sampling

[`footprints`](src/orsia_geometry/footprints.py) · [`grids`](src/orsia_geometry/grids.py)

![Coverage and sampling: footprints, PixelFootprintStatus, PixelFootprints, CoverageStatus, AreaCoverage, FootprintOverlap, CellIntersections, CenterGrid.](design/api-coverage-and-sampling.svg)

[`sampling`](src/orsia_geometry/sampling.py)

![Coverage and sampling: sampling, SamplingStatus, TargetToSourceMap, InterpolationMethod, Interpolator, LinearInterpolator, CoverageInterpolator, Bilinear, Nearest, AreaOverlap.](design/api-coverage-and-sampling-2.svg)

### Raster and footprint remapping

[`remap.status`](src/orsia_geometry/remap/status.py) · [`remap.raster`](src/orsia_geometry/remap/raster.py) · [`remap.grids.affine`](src/orsia_geometry/remap/grids/affine.py) · [`remap.grids.rectilinear`](src/orsia_geometry/remap/grids/rectilinear.py) · [`remap.contributions`](src/orsia_geometry/remap/contributions.py) · [`remap.footprints.overlap`](src/orsia_geometry/remap/footprints/overlap.py)

![Raster and footprint remapping: RemapStatus, Raster, remap.grids.affine, RasterGrid, LocalRectilinearGrid, GridCell, IdentifiedContribution, IndexedContribution, remap.footprints.overlap.](design/api-raster-and-footprint-remapping.svg)

[`remap.footprints.overlap`](src/orsia_geometry/remap/footprints/overlap.py) · [`remap.footprints.gridding`](src/orsia_geometry/remap/footprints/gridding.py)

![Raster and footprint remapping: OverlapStencil, remap.footprints.gridding, ValuesWithFootprints, CellStencils.](design/api-raster-and-footprint-remapping-2.svg)

### Image remapping

[`remap.image.coordinates`](src/orsia_geometry/remap/image/coordinates.py) · [`remap.image.geolocated`](src/orsia_geometry/remap/image/geolocated.py) · [`remap.image.resampling`](src/orsia_geometry/remap/image/resampling.py)

![Image remapping: remap.image.coordinates, ImageCoordinates, GeolocatedImage2D, GeolocatedImage3D, remap.image.resampling, ProjectedInterpolator, ImageStencils, ImageSamples.](design/api-image-remapping.svg)
