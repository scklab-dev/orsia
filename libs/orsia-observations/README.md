# Orsia Observations

Orsia Observations plans scans and processes measurements from calibrated reads or imported L1 bands. [Instrument](../orsia-instrument/README.md) supplies the native read contract. [Geometry](../orsia-geometry/README.md) supplies nadir motion, centres, footprints and sampling operators.

## Plan a scan

Use `orsia_observations.plan_scan` to obtain an `AcquisitionPlan` for a single-detector `GenericCamera`. Supply the camera as `instrument`, a smooth ITRF `pose_track` and both nominal ground sampling distances (GSDs) in metres. The scan covers `pose_track.validity` unless you supply a shorter `scan_interval` as a `TimeInterval` at the same UTC epoch.

At the midpoint of this interval, [Geometry](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time) estimates the pupil height `h` in metres and the speed `v` of the nadir point on WGS84 in m/s. Both must be positive. The planner uses these local values for the entire scan.

- **Across track:** `across_track_gsd_m` must match the centre pitch on the nadir tangent plane, `h * pitch_m / focal_length_m`, to relative tolerance `1e-9`. For filter imagers, `pitch_m` is the detector column pitch. For slit spectrometers, it is the detector row pitch divided by the absolute magnification along the slit. A mismatch raises `ValueError` because changing exposure time cannot change the optical sampling grid.
- **Along track:** the period between frame starts is `along_track_gsd_m / v` seconds. The integration time is `(along_track_gsd_m - along_track_gap_m) / v` seconds. The gap defaults to zero and must be nonnegative and smaller than the along-track GSD. It specifies travel without integration. Neighbouring ground footprints may still overlap.

The first exposure starts at the interval start. [Instrument](../orsia-instrument/README.md#plan-an-acquisition) schedules one read per selected pixel at the end of each complete exposure. The shutter stays open. The optional `pixels` selection follows `regular_frames` and defaults to the full detector. If no exposure fits, the plan contains no reads.

Call `plan.resolve()` to obtain the read schedule. Pointing changes at fixed pupil positions leave the schedule unchanged. Use the actual poses for geolocation: pointing, terrain and speed changes can alter the sampling distances on the ground.

### Check coverage of a ground line

`plan_scan` sets the timing. The [Toulouse notebook](../../notebooks/era5_hitran_instrument_responses.ipynb) checks the resulting coverage separately. Its full scan follows two adjacent ground lines, A and B, each 50 m along track and 100 m across track. Each detector row carries one of the eight filters.

For each band, the notebook takes the union of the [read footprints](../orsia-geometry/README.md#aggregate-by-footprint-overlap) from all frames so far. It intersects the eight unions with each line and divides the common area by that line's 5,000 m². A read can contribute to both lines. The table shows cumulative geometric coverage in the full simulation, rounded to two decimal places.

| Frames | Mosaic reads | A in all eight bands | B in all eight bands |
| --- | ---: | ---: | ---: |
| 1 to 7 | 26 | 0.00% | 0.00% |
| 1 to 8 | 30 | 100.00% | 50.78% |
| 1 to 9 | 32 | 100.00% | 100.00% |

Frame 8 supplies the first reads from row 0. Their footprints extend about 25.4 m into B, where the other seven bands already overlap. In frame 9, the two additional reads from row 0 cover the rest of B to the precision shown.

## Band placement, resampling, and selection

`orsia_observations.bands.BandImage` accepts an imported band on an `ImagePlacement`, with an optional affine or WGS84 centre grid. `assemble_band` places `CalibratedReads` on the same axis used for the band's values, response, and errors. A position of `-1` leaves an unplaced cell; a scheduled read with no DN retains its original missing-read status.

`place_centers` and `place_regions` use the same calendar and C-order read indices as `assemble_band`. Supply the native read positions of the geometry records if a selection or permutation produced them. Geometry status does not change radiometric admission. A valid horizontal centre is usable even if its altitude is unknown.

For orthorectification by centres, use Geometry’s `positions_between_grids` on source and target `CenterGrid` objects. Convert an affine raster to centres for that calculation and retain its affine in the placement. Pass the resulting source geometry mask and an interpolator factory that uses the target-to-source map. The same factory interface accepts a pixel map supplied by the caller. A rejected alignment contributes no band.

`orsia_observations.spatial.resample` accepts a method that builds an interpolator from the band's values and effective admission. Geometry evaluates the prepared interpolator by target rows. A linear interpolator supplies the same fixed coefficients for prediction, bias and covariance. Flags and time supports follow its nonzero contributors. A method that supplies only values and statuses does not transfer these capabilities.

`resample_by_overlap` returns the band and its `AreaCoverage` on the same target placement. It accepts a nominal affine raster or supplied pixel contours, including for imported L1 without a schedule or an instrument response. Radiometric admission applies to the mean and to the coverage union. An admitted missing contour can make total coverage unknown even when known intersections provide a usable value.

`orsia_observations.coaddition.coadd` uses explicit weights on bands that already share the same `ImagePlacement` instance. Supply a joint covariance provider on the concatenated aligned bands if their errors are known jointly. Separate band covariances do not establish cross terms. `coadd_coefficients` exposes the fixed operator for the same masks and weights without measured bands.

`orsia_observations.selection.select_measurements` selects admitted rows of `CalibratedReads` or cells of `BandImage` in request order. It returns exclusions with their original positions and status codes. The same selection applies to values, response rows, signed bias and both axes of a supplied covariance. A usable value stays selectable when its response or covariance is unavailable.

## Local uncertainty on explicit axes

For a processed product, use `BandImage.read_projection` or `MeasurementSelection.read_projection`. `ReadProjection` in `orsia_observations.measure` records the fixed linear coefficients and their native read axis. Placement, linear resampling and coaddition compose their actual coefficients. Selection keeps only the admitted rows in request order. The projection is available independently of prediction and error models. An imported band without read provenance or a values-only interpolator gives no projection. Coaddition requires a projection for every contributing band.

`weights` is a read-only `float64` CSR matrix `W`. Its rows follow flattened C-order band cells or the selected vector `y`. Use the validity mask for band cells: an empty row does not establish a zero measurement. Columns concatenate the full schedules of `sources` in order. Each source retains the original `CalibratedReads`, including `timing.read_ids` and any calibration sensitivity. Nonzero entries identify the reads that affect each row. Exposure intervals alone do not identify these reads.

For several products, pass their projections in measurement order to `stack_read_projections` from the same module. Reuse the same `CalibratedReads` instance wherever products share native reads. The result lists sources once, in first occurrence order. Distinct instances stay separate even if their read IDs coincide. Arrange the native Jacobian `J` and joint covariance `C` in this column order. Use `W @ J` for the processed Jacobian and `orsia_foundations.covariance.propagate(C, W)` for `W C Wᵀ`, including cross-product correlations. See the [shared-read retrieval test](../../tests/test_native_view_pipeline.py).

For a planned acquisition without measured bands, use `coadd_coefficients` on the intended admission masks. For separate exposures of one band, weights proportional to read sensitivity give the ratio of admitted total charge to admitted total sensitivity. Compose the planned placement, remapping and coaddition matrices in processing order. Apply the resulting `W` to `radiance` and `radiance_jacobian` from Instrument's [prepared spectral response](../orsia-instrument/README.md#reuse-a-spectral-response-for-repeated-predictions). An unavailable prediction with a nonzero coefficient makes that output unavailable. See the [synthetic coaddition test](../../tests/test_spectral_read_response.py).

When the map varies smoothly, use `orsia_observations.registration_uncertainty.propagate_coaddition` with `W` as the measurement Jacobian at fixed map parameters, and supply the derivatives of the complete processing chain at fixed input values as ordered `ParameterBlock` objects. For a shared parameter, put the sum of its sensitivities in one column. The joint covariance and optional signed bias follow the measurement columns first, then the parameter blocks in the supplied order. The caller establishes the order and units. For the joined Jacobian `J = [W, J_parameter]`, the outputs are `J C Jᵀ` and `J b`. The joint covariance includes cross terms between measurements and map parameters and between parameter blocks. Separate marginal models do not establish those terms.

A block with `jacobian=None` leaves the joint projection unavailable. The fixed-map measurement projection and other explicitly supplied, differentiable marginal projections remain usable. Use zero derivatives only when zero sensitivity is established. If a perturbation can change the stencil, admission, or acceptance of an estimated map, replay the processing on perturbed inputs to assess those changes.

## Native spectral metadata

Use `orsia_observations.spectra.ReadSpectralMetadata` to describe all scheduled reads, including reads with no DN and planned reads before acquisition. For `CalibratedReads`, pass the metadata to `select_measurements` as `spectral_metadata=`. The metadata and the calibrated reads must share the same `ReadSchedule` instance. A missing spectral coordinate does not exclude a usable value.

If at least one requested value is admitted, `select_measurements` returns a `MeasurementSelection` that retains the supplied metadata in native order. Index the metadata and any independently supplied lines of sight with `positions` for admitted values and `excluded_positions` for gaps.

If the request is empty or no requested value is admitted, `select_measurements` returns a `SelectionRejection`. It provides `reason`, `excluded_positions` and `excluded_status`, but has no `spectral_metadata` or `positions` fields.

Supply channel centres and relative profiles, an along-slit coordinate, or interferometric metadata for the applicable reads. `signed_opd_m` is the nominal path of the first arm minus that of the second, in metres. For a spatial heterodyne spectrometer, `fringe_position_m` is the signed position relative to the port centre, in grating-plane metres, and `littrow_wavenumber_m_inv` is the vacuum Littrow reference in inverse metres. `SpatialHeterodyneSpectrometer.fringe_pixel` provides the centre and width used by its response. Use `NaN` for an unknown scalar coordinate and `None` for an unsupplied vector. These coordinates describe the samples; the read response still describes how each sample integrates light over wavelength, direction and time.

`port_difference_weights` takes explicit pairs of native positions and returns a sparse plus-minus operator and the positions of its defined pairs. The phase convention determines the sign independently of storage order. A pair with a missing or unusable read or an unknown port role has no output row. Apply the same coefficients to the values and Jacobian, and pass the retained pair positions to `compose_response` and `project_errors` for the prediction, signed bias and joint covariance.
