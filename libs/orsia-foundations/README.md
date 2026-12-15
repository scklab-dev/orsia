# Orsia Foundations

Use Orsia Foundations to average a spectrum over a band, change spectral coordinates or calculate how measurement errors affect a result. For a detector signal in electrons, use [Orsia Instrument](../orsia-instrument/README.md#exposure-integration) with absolute transmission and quantum efficiency.

## Measure the contrast of an absorption feature

In this example, a spectrometer samples a dip at 1650 nm. How much of the dip would remain in a broader band? Compare two relative response shapes on the same three vacuum wavelengths. The synthetic spectral radiances are in W m⁻² sr⁻¹ nm⁻¹.

![The central sample has radiance 0.02 and the two outer samples have 0.04. A flat response gives half the weight to the centre, while the peaked response gives it two thirds.](band-weights.svg)

```python
import numpy as np
from orsia_foundations import BandResponse, SpectralCoordinate, SpectralGrid

grid = SpectralGrid(
    SpectralCoordinate.WAVELENGTH_NM, np.array([1649, 1650, 1651], dtype=np.float64)
)
radiance = np.array([0.04, 0.02, 0.04], dtype=np.float64)
flat = BandResponse(grid, np.ones(3, dtype=np.float64))
peaked = BandResponse(grid, np.array([0.5, 1, 0.5], dtype=np.float64))
for band in (flat, peaked):
    mean = band.mean(radiance)
    print(f"{mean:.5f}  {1 - mean / 0.04:.1%}")
# 0.03000  25.0%
# 0.02667  33.3%
```

The central sample is 50% below the continuum of 0.04. Both bands include brighter wavelengths, so both reduce the contrast. Even for the flat response, the three samples have unequal weights: the centre contributes to both adjacent intervals, each endpoint to only one.

## Band means

`BandResponse(grid, response_shape)` takes a finite, nonnegative, dimensionless response in the grid dtype. Its integral must be positive. The `normalised_shape` integrates to one and has units reciprocal to the grid coordinate. Each entry in `coefficients` is the product of the normalised shape and the integration weight at that point. Use these dimensionless coefficients directly in a weighted sum, without a second integration. Treat the response arrays and grid as read-only.

`band.mean` returns a scalar in the units and dtype of the input density. For integration, density conversion and band means, supply a finite vector in grid order and precision. Two arrays of the same length can still refer to different spectral points.

## Spectral curves

Construct `SpectralCurve(wavelength_nm, values)` from `orsia_foundations` with two one-dimensional NumPy arrays of the same native `float32` or `float64` dtype. Supply at least two finite, positive, strictly increasing vacuum wavelengths in nm and one finite value per wavelength. Choose units and a physical range for your values. The curve keeps read-only copies in the input dtype. Curves compare by identity.

`curve.coverage` gives the closed interval from the first to the last wavelength. `curve.evaluate(wavelength_nm)` linearly interpolates within that interval for a one-dimensional `float32` or `float64` query array. It calculates in the wider of the sample and query dtypes and returns a fresh array in query order and dtype. It raises `ValueError` for queries outside the interval or results that are nonfinite in the query dtype.

## Grids and integration

Construct `SpectralGrid(coordinate, points, breaks=())` with `SpectralCoordinate.WAVELENGTH_NM` for vacuum wavelength or `SpectralCoordinate.WAVENUMBER_CM1` for vacuum wavenumber. Supply a one-dimensional NumPy `float32` or `float64` array of finite, positive, strictly increasing points. By default, all points belong to one segment. Each break is the zero-based index of the first point after a gap. Supply breaks in strictly increasing order and at least two points in each segment. The `intervals` attribute gives the closed bounds of each segment, from its first to its last point.

Within a segment, each pair of adjacent points contributes half its separation to the integration weight at each endpoint. The resulting `integration_weights` are in the grid's coordinate unit. `grid.integrate(values)` sums the products of these weights and the point values. A pair of points on opposite sides of a gap contributes no weight. The points define the dtype of the weights, the input values and the NumPy scalar integral.

The grid copies the input points so you can reuse the input buffer. `grid.points` and `grid.integration_weights` expose the grid's own NumPy arrays. Treat them as read-only: editing either array in place can make the points, intervals and weights inconsistent. Use `grid.has_same_points(other)` to check exact coordinate and point equality for pointwise operations. This check ignores breaks, integration weights and physical coverage.

## Physical coverage

Supply `coverage=SpectralCoverage(coordinate, intervals)` to declare the physical domain of a `SpectralGrid`. Supply a nonempty tuple of closed `(low, high)` intervals in the grid coordinate. Endpoints must be finite and positive, each interval must have positive width, and intervals must be ordered with a gap between consecutive intervals. Supply `intervals=None` for explicitly unknown coverage. Omitting `coverage` also leaves it unknown; the grid retains its sampled `intervals` in both cases.

The coverage bounds can differ from the first and last samples, and physical gaps can differ from quadrature breaks. Coverage neither creates samples nor changes quadrature. If integration must skip a physical gap, put a quadrature break at that gap. Use `coverage.covers(requested)` to check that each closed requested interval fits within a single declared interval. The check returns false if either coverage is unknown. It raises `ValueError` if the coordinates differ.

## Vacuum coordinate conversion

`convert_spectral_grid(grid, target_coordinate)` returns the original grid for an unchanged coordinate. Between nm and cm⁻¹, if `x` is the original point coordinate, the target point coordinate is `y = 10⁷ / x` in the target unit. The conversion reverses point and segment order to keep the target grid increasing, and computes new trapezoidal weights from the target coordinates. `convert_spectral_coverage(coverage, target_coordinate)` applies the same reciprocal rule to the coverage endpoints and reverses interval order. Grid conversion uses this rule independently of sample conversion. Unknown coverage stays unknown. The converted grid retains the source points dtype. Conversion fails if reciprocal points collapse in that dtype or if physical intervals or gaps collapse in the coverage representation.

`convert_transmission(grid, transmission, target_coordinate)` and `convert_density(grid, spectral_density, target_coordinate)` return the target grid and a new writable vector of values in target point order. Between coordinates, transmission values are only reordered and keep their own dtype. Density values are reordered and multiplied at each matched point by the absolute Jacobian `|dx/dy| = x / y`. The density integral is conserved within quadrature accuracy; numerical integrals can differ at finite grid spacing. Both operations preserve the supplied sample locations and perform no resampling.

## Covariance and signed bias

**Example: compare two bands derived from the same spectrum.** Continue with `flat` and `peaked` from the [contrast example](#measure-the-contrast-of-an-absorption-feature). Suppose the three original samples have independent errors with a standard deviation of 0.001 in radiance units. Use one row per output band and one column per original sample.

```python
from orsia_foundations.covariance import Covariance, propagate

noise = Covariance.from_variances(np.full(3, 0.001**2, dtype=np.float64))
weights = np.stack([flat.coefficients, peaked.coefficients])
bands = propagate(noise, weights)
print(bands.to_dense(max_bytes=1024))
```

The off-diagonal entries are about `4.17e-7` in squared radiance units. Both means use the same noisy samples. Keep these cross terms when [fitting a model](../orsia-inverse/README.md) to both means.

### Specify a covariance and a map

Import `Covariance`, `propagate` and `propagate_bias` from `orsia_foundations.covariance`. `Covariance.from_variances` accepts an `(N,)` vector with known zero cross terms. `Covariance.from_matrix` accepts a symmetric positive semidefinite `(N, N)` matrix. `Covariance.from_factor` accepts dense or CSR loadings `L` of shape `(N, K)` and defines `C = L Lᵀ`. The constructors copy their inputs. Check that entry `C[i, j]` uses the product of the units of coordinates `i` and `j`.

Pass the dense array or SciPy `csr_array` of coefficients `W` directly to `propagate(C, W)`. Match the columns of `W` to both axes of `C`. The rows of `W` set the output order of `W C Wᵀ`. To model correlated sources, supply their joint covariance, including cross terms, then use their sensitivities as `W`. A diagonal covariance declares that all cross terms are zero.

Keep signed bias, the expected value minus the nominal value, separate from `Covariance`. `propagate_bias(bias, W)` takes a finite float32 or float64 vector in the column order and input units of `W`. It returns `W b` as a read-only vector in row order and output units. A zero vector represents known zero bias. When the bias is unavailable, the caller retains `None` instead of passing a vector. Propagation leaves the measured values unchanged.

Use `variances()` for the diagonal, `apply` for a covariance product and `to_dense(max_bytes=...)` for a dense copy within a byte budget. Propagation and products return the common operand dtype, or `float64` for mixed precision. Keep unavailable covariance separate from a known zero covariance.

`sample_gaussian` draws centered errors using a caller-supplied NumPy generator, including for singular covariances. Samples are float64 with realizations in rows. `empirical_covariance` estimates a centered covariance from at least two sample rows with the sample-count-minus-one divisor.

`Covariance.whitening(min_correlation_eigenvalue_ratio=…)` checks the smallest-to-largest eigenvalue ratio of the correlation matrix against a strict lower bound. Changing the unit of a coordinate by a positive factor changes the scale of that component but not the correlation matrix. Use the resulting operator's `apply` and `apply_columns` methods to whiten vectors and matrix columns in the same coordinates. A rejected request returns `singular_covariance`, `ill_conditioned_covariance`, or `whitening_unavailable`. Dense whitening of projected covariances is limited to 512 coordinates. The package does not regularize a rejected covariance or replace it with its diagonal.

## Forward differentiation

`orsia_foundations.forwarddiff` evaluates first-order derivatives of Python models. Write a prediction with the supported ForwardDiff operations. The same prediction accepts ordinary NumPy arrays for a value-only evaluation and `Dual` values for differentiation. A `Dual` carries a value and its derivatives along one or more input directions. Its derivative array has shape `value.shape + (n_directions,)`.

`forwarddiff.jacobian(predict, p)` uses the coordinates of the one-dimensional parameter vector `p` to select differentiation directions. It seeds one unit direction per parameter and assembles the resulting derivatives in parameter order. The returned pair is the prediction and its Jacobian, with shape `prediction.shape + (p.size,)` for the Jacobian. For scalar differentiation use `derivative`. For supplied directions use the callable returned by `with_directional_derivatives`.

### ForwardDiff precision

- `Dual` requires matching native `float32` or `float64` value and derivative dtypes. Parameter vectors use either dtype, and supplied direction arrays must match the parameter dtype.
- An operation can combine `Dual` values with ordinary constants. All NumPy arrays, NumPy scalars and `Dual` operands in the operation must have the same dtype. ForwardDiff raises `ValueError` on a dtype mismatch. Python `int` and `float` scalars use the common dtype, or `float64` when no operand has an explicit dtype.
- To change precision, convert the operands before the operation. `Dual.astype` converts both the value and its derivatives and preserves the direction order. The prediction output determines the dtype of both results from `jacobian` or `derivative`, so a model can explicitly convert `float32` inputs and return `float64` results.

## Identify a gas

Import `GasSpecies` from `orsia_foundations`. `GasSpecies("CO2")` preserves spelling and case. A label must be nonempty. Check that the reader and model both recognize the same label. For physical constants use `orsia_foundations.constants`.

## Geographic points

Use `GeographicPoint(latitude_deg, longitude_deg)` from `orsia_foundations` for one horizontal position. Supply latitude in degrees north in [−90, 90] and longitude in degrees east in [−180, 360]. The constructor raises `ValueError` for nonfinite values or values outside these ranges.

The point is immutable and preserves the supplied longitude. Equality compares both coordinates exactly. Use `point.is_collocated_with(other)` to compare positions across longitude conventions. The latitudes must match exactly and the longitudes must agree within 1e-10 degrees modulo 360.

## Detector mapping samples

Import `OpticalDirections` and `DetectorCoordinates` from `orsia_foundations.detector_mapping`. These records pair each output row with one entry in the Boolean `valid` array of shape `(N,)`. `directions_i` has shape `(N, 3)` and gives optical unit vectors from the instrument towards the scene. `pixels_rc` has shape `(N, 2)` and gives continuous `(row, column)` coordinates with `(0, 0)` at the centre of the first pixel. Both value arrays use `float64`. Ignore values where `valid` is false. The records retain the arrays as supplied; treat the arrays as read-only to keep the rows and validity entries aligned.

## Timing

`orsia_foundations.time.TimeInterval` represents a closed interval of elapsed SI seconds at one UTC epoch. Equal bounds represent an instant. Interval containment and intersection require the same epoch; no calendar conversion or leap-second table is loaded.

`orsia_foundations.timebase.OpticalWindows` stores effective half-open windows and optional transmission per read. An empty slot has equal endpoints and cannot transmit light. `TemporalSupports` stores ordered light intervals by position, without transmission. An empty slice with an epoch means there is no opening; an empty slice without an epoch means the support is unknown.

## Optical axes and pupil pose

Orsia uses right-handed optical coordinates `(x, y, z)`. The positive z axis points towards the scene along the optical axis. In the ideal focal plane, x increases with column and y increases with row. The camera mount and attitude determine where these axes point on Earth.

For elapsed SI seconds `t_s` from the UTC epoch, `orsia_foundations.pose.PoseTrack.at(t_s)` returns the pupil origin in metres `(3,)` and a proper optical-to-ITRF rotation `(3, 3)`, both in `float64`. The rotation columns give the three optical axes in ITRF. For multiple cameras, supply the track for each camera's mount.

## Measurement boundaries

`orsia_foundations.image.PixelAddress` identifies a detector, row, column and optional port. `PixelAddresses` stores the addresses in read order and allows repeated visits to a pixel. `orsia_foundations.indexing.checked_positions` validates distinct zero-based positions without sorting them. `orsia_foundations.measurement.MeasurementResponse` describes an output space and its domain before any field evaluation; the last output axis varies fastest when flattened.

`orsia_foundations.radiometry.pupil_ray` transforms an optical direction using a `PoseTrack` at a declared UTC epoch. The resulting `PupilRay` points from the pupil towards the scene in ITRF. A `PointwisePupilRadiance` field computes values at requested wavelengths; a `TabulatedPupilRadiance` field provides its native segments in nm or cm⁻¹. Tabulated segments can share an endpoint with different values on its two sides. Spectral gaps do not establish zero radiance.

A field of either kind can implement `orsia_foundations.radiometry.HasPupilTimeBreaks`. Supply `time_breaks = PupilTimeBreaks(epoch, times_s)` for a UTC epoch and a strictly increasing tuple of finite elapsed SI seconds. Declare breaks in the field's temporal law or support at fixed times, independent of the ray. A ray crossing a static map boundary does not create a time break. With `None` or no metadata, the field uses the caller's epoch and declares no breaks.

## Run independent calculations

Create a `CpuThreadPoolExecutor` from `orsia_foundations.execution` in a `with` block. Pass the pool to operations that accept an executor. Choose `max_workers` within the available logical CPU count. You can restrict the selection with `cpus` on systems that support affinity. Otherwise the OS places the workers and you get a `RuntimeWarning`. `map` yields results in input order. Use `buffersize` to limit outstanding work.

Load numerical libraries before creating the first pool. Unsupported or conflicting numerical runtimes can raise `RuntimeError`. The pool limits pthreads OpenBLAS to one thread process-wide until the last pool exits. It also limits supported Accelerate and OpenMP calls in workers. Leave native thread limits and affinity unchanged while a pool is active. Keep shared inputs stable and give each task its own writable buffers and random generator.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
