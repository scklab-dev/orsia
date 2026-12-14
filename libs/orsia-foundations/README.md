# Orsia Foundations

Use `orsia_foundations` to integrate a sampled spectrum, express it in another spectral coordinate, or calculate its mean through a band response. The package also provides shared physical constants in `orsia_foundations.constants`.

Construct a gas identity with `GasSpecies(label)`. The constructor accepts any nonempty string and preserves its exact spelling and case. Each reader or model determines which labels it supports.

## Geographic points

Use `GeographicPoint(latitude_deg, longitude_deg)` from `orsia_foundations` for one horizontal position. Supply latitude in degrees north in [−90, 90] and longitude in degrees east in [−180, 360]. The constructor raises `ValueError` for nonfinite values or values outside these ranges.

The point is immutable and preserves the supplied longitude. Equality compares both coordinates exactly. Use `point.is_collocated_with(other)` to compare positions across longitude conventions. The latitudes must match exactly and the longitudes must agree within 1e-10 degrees modulo 360.

## Spectral curves

Construct `SpectralCurve(wavelength_nm, values)` from `orsia_foundations` with two one-dimensional NumPy arrays of the same native `float32` or `float64` dtype. Supply at least two finite, positive, strictly increasing vacuum wavelengths in nm and one finite value per wavelength. The caller defines the units and physical range of the values. The curve keeps read-only copies in the input dtype. Curves compare by identity.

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

## Band means

Construct `BandResponse(grid, response_shape)` with a finite, nonnegative, dimensionless response shape in the grid dtype. The constructor scales the response by its peak before computing the trapezoidal integral, then divides the scaled shape by that integral. The band mean depends on the relative response, even when the unscaled integral would overflow. The constructor raises `ValueError` if the integral is zero or the normalised response falls outside the grid dtype range. The `normalised_shape` has units reciprocal to the grid coordinate. The dimensionless `coefficients` are the products of the normalised shape and the integration weights.

The band response shares the supplied grid and owns both arrays. Treat `band.normalised_shape` and `band.coefficients` as read-only to keep the normalisation and band mean consistent.

`band.mean(spectral_density)` sums the products of the coefficients and the spectral densities. The mean is a NumPy scalar in the grid dtype, has the same unit as the input density and recovers a constant spectrum on the response's grid. Absolute detector sensitivity remains outside Foundations.

Integration, density conversion and band means take finite one-dimensional NumPy arrays in the declared grid's point order and dtype. They reject mismatched array lengths and cannot detect values from a different grid of the same length. Density values are expressed per unit of the declared coordinate.

Import `Float`, `FloatArray` and `FloatDType` from `orsia_foundations.precision`. Use `Float` as the bound on a type parameter `P` that can be `np.float32` or `np.float64`. Use `FloatArray[P]` for arrays with dtype `P`, and `FloatDType[P]` for the corresponding NumPy scalar type or dtype descriptor. Operations that require matching dtypes also check them at run time.

## Detector mapping samples

Import `OpticalDirections` and `DetectorCoordinates` from `orsia_foundations.detector_mapping`. These records pair each output row with one entry in the Boolean `valid` array of shape `(N,)`. `directions_i` has shape `(N, 3)` and gives optical unit vectors from the instrument towards the scene. `pixels_rc` has shape `(N, 2)` and gives continuous `(row, column)` coordinates with `(0, 0)` at the centre of the first pixel. Both value arrays use `float64`. Ignore values where `valid` is false. The records retain the arrays as supplied; treat the arrays as read-only to keep the rows and validity entries aligned.

## Timing

`orsia_foundations.time.TimeInterval` represents a closed interval of elapsed SI seconds at one UTC epoch. Equal bounds represent an instant. Interval containment and intersection require the same epoch; no calendar conversion or leap-second table is loaded.

`orsia_foundations.timebase.OpticalWindows` stores effective half-open windows and optional transmission per read. An empty slot has equal endpoints and cannot transmit light. `TemporalSupports` stores ordered light intervals by position, without transmission. An empty slice with an epoch means there is no opening; an empty slice without an epoch means the support is unknown.

## Measurement boundaries

`orsia_foundations.image.PixelAddress` identifies a detector, row, column and optional port. `PixelAddresses` stores the addresses in read order and allows repeated visits to a pixel. `orsia_foundations.indexing.checked_positions` validates distinct zero-based positions without sorting them. `orsia_foundations.measurement.MeasurementResponse` describes an output space and its domain before any field evaluation; the last output axis varies fastest when flattened.

`orsia_foundations.radiometry.pupil_ray` transforms an optical direction using a `PoseTrack` at a declared UTC epoch. The resulting `PupilRay` points from the pupil towards the scene in ITRF. A `PointwisePupilRadiance` field computes values at requested wavelengths; a `TabulatedPupilRadiance` field provides its native segments in nm or cm⁻¹. Tabulated segments can share an endpoint with different values on its two sides. Spectral gaps do not establish zero radiance.

A field of either kind can implement `orsia_foundations.radiometry.HasPupilTimeBreaks`. Supply `time_breaks = PupilTimeBreaks(epoch, times_s)` for a UTC epoch and a strictly increasing tuple of finite elapsed SI seconds. Declare breaks in the field's temporal law or support at fixed times, independent of the ray. A ray crossing a static map boundary does not create a time break. With `None` or no metadata, the field uses the caller's epoch and declares no breaks.

## Covariance and signed bias

Use [`orsia_foundations.covariance`](src/orsia_foundations/covariance.py) for covariance and signed-bias algebra on ordered vectors. The product or application selects the measurements and supplies the covariance in the selected order on both axes. If the covariance for those measurements is unavailable, the product or application's `covariance_for(positions)` returns `None`; the measurements retain their validity.

### Specify a covariance and a map

`Covariance.from_variances` accepts an `(N,)` vector with known zero cross terms. `Covariance.from_matrix` accepts a symmetric positive semidefinite `(N, N)` matrix. `Covariance.from_factor` accepts dense or CSR loadings `L` of shape `(N, K)` and defines `C = L Lᵀ`. The constructors copy their inputs. The caller establishes the units and ensures that entry `C[i, j]` uses the product of the units of coordinates `i` and `j`.

Pass the dense array or SciPy `csr_array` of coefficients `W` directly to `propagate(C, W)`. The caller establishes the correspondence between the columns of `W` and both axes of `C`; rows of `W` define the order of the resulting `W C Wᵀ`. To model correlated sources, supply their joint covariance, including cross terms, then use their sensitivities as `W`. A diagonal covariance declares that all cross terms are zero.

Keep signed bias, the expected value minus the nominal value, separate from `Covariance`. `propagate_bias(bias, W)` takes a finite float32 or float64 vector in the column order and input units of `W`. It returns `W b` as a read-only vector in row order and output units. A zero vector represents known zero bias. When the bias is unavailable, the caller retains `None` instead of passing a vector. Propagation leaves the measured values unchanged.

### Use the result

`apply` multiplies by the covariance; `variances` returns its diagonal. These operations and `propagate` use source storage and the projected map, without allocating an output-square matrix. Sparse projections stay sparse when composed with sparse maps. Use `to_dense(max_bytes=…)` to request a dense copy within an output-byte budget. Float32 and float64 are supported; propagation and products accumulate in float64 and return the common operand dtype, or float64 for mixed operands.

`sample_gaussian` draws centered errors using a caller-supplied NumPy generator, including for singular covariances. Samples are float64 with realizations in rows. `empirical_covariance` estimates a centered covariance from at least two sample rows with the sample-count-minus-one divisor.

`Covariance.whitening(min_correlation_eigenvalue_ratio=…)` checks the smallest-to-largest eigenvalue ratio of the correlation matrix against a strict lower bound. Changing the unit of a coordinate by a positive factor changes the scale of that component but not the correlation matrix. Use the resulting operator's `apply` and `apply_columns` methods to whiten vectors and matrix columns in the same coordinates. A rejected request returns `singular_covariance`, `ill_conditioned_covariance`, or `whitening_unavailable`. Dense whitening of projected covariances is limited to 512 coordinates. The package does not regularize a rejected covariance or replace it with its diagonal.

See the [workspace development guide](../../DEVELOPMENT.md#test-and-coverage-policy) for the numerical and import checks. The caller supplies the error model and any instrument-specific qualification.

## Forward differentiation

`orsia_foundations.forwarddiff` evaluates first-order derivatives of Python models. Write a prediction with the supported ForwardDiff operations. The same prediction accepts ordinary NumPy arrays for a value-only evaluation and `Dual` values for differentiation. A `Dual` carries a value and its derivatives along one or more input directions. Its derivative array has shape `value.shape + (n_directions,)`.

`forwarddiff.jacobian(predict, p)` uses the coordinates of the one-dimensional parameter vector `p` to select differentiation directions. It seeds one unit direction per parameter and assembles the resulting derivatives in parameter order. The returned pair is the prediction and its Jacobian, with shape `prediction.shape + (p.size,)` for the Jacobian. For scalar differentiation use `derivative`. For supplied directions use the callable returned by `with_directional_derivatives`.

### ForwardDiff precision

- `Dual` requires matching native `float32` or `float64` value and derivative dtypes. Parameter vectors use either dtype, and supplied direction arrays must match the parameter dtype.
- An operation can combine `Dual` values with ordinary constants. All NumPy arrays, NumPy scalars and `Dual` operands in the operation must have the same dtype. ForwardDiff raises `ValueError` on a dtype mismatch. Python `int` and `float` scalars use the common dtype, or `float64` when no operand has an explicit dtype.
- To change precision, convert the operands before the operation. `Dual.astype` converts both the value and its derivatives and preserves the direction order. The prediction output determines the dtype of both results from `jacobian` or `derivative`, so a model can explicitly convert `float32` inputs and return `float64` results.
- Import `FloatArray` from `orsia_foundations.precision` for annotations.
- The common dtype also applies to the fixed scale and weight arrays of `weighted_scaled_exp_product`. The fixed coefficients of `affine_exp_product` are evaluated in `float64` regardless of the array dtype. Both functions use binary scaling with double-precision arithmetic and round values and tangents to the common array dtype at the output.

The package builds a C++17 extension and includes the shared scalar differentiation header. `orsia_foundations.get_include()` locates that header in an installed package.

## CPU execution

Import `CpuThreadPoolExecutor` from [`orsia_foundations.execution`](src/orsia_foundations/execution.py). The application sets `max_workers`, owns the pool and can pass it to operations that accept a standard `concurrent.futures.Executor`. Use a context manager or call `shutdown()` explicitly. Workers start on demand. `submit` returns a `Future`, and `map` yields results in input order. Set `map(..., buffersize=N)` to bound the number of submitted tasks whose results have not been yielded.

The optional `cpus` argument selects distinct, nonnegative logical CPU IDs in the supplied order. When the OS exposes both affinity APIs, the default selection is the constructing thread's allowed set in ascending order. Each worker is pinned to a different selected CPU before its optional initializer runs. Otherwise, construction emits `RuntimeWarning` and the OS places the workers. In that case, `cpus` supplies only a count, and the default count comes from `os.process_cpu_count() or os.cpu_count() or 1`. An explicit `max_workers` must be a positive integer no greater than the selected count. `None` uses the full count. Separate pools can select the same CPUs.

The pool sets pthreads OpenBLAS to one thread for the process. The first pool saves the original limits, and the last pool restores them after its workers and their callbacks exit, including with `shutdown(wait=False)`. On macOS, Accelerate BLAS and LAPACK use one thread per call within each worker; this requires the Accelerate threading API from macOS 15 or later. When one OpenMP runtime is loaded, the pool serializes its CPU parallel regions in each worker. The Accelerate and OpenMP limits apply to worker initializers, tasks, and callbacks that run on a worker; they leave the corresponding settings of other threads unchanged.

Load the native dependencies used by your tasks before creating the first pool. The constructor loads NumPy and SciPy linear algebra before detecting runtimes. It raises `RuntimeError` if it detects an unsupported runtime, multiple OpenMP runtimes, or no supported BLAS runtime. The first import of `threadpoolctl` can set `KMP_DUPLICATE_LIB_OK` if it is absent. Leave native limits and affinity unchanged while a pool is active. The executor does not control libraries that it cannot detect or manage, GPU work, or other pools created by the application. Tasks receive shared references: keep borrowed inputs stable, give concurrent tasks separate writable buffers, and manage task RNGs explicitly.
