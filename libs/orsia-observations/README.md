# Orsia Observations

Build a band image from [calibrated detector reads](../orsia-instrument/README.md#compute-radiance-by-read) or start with an existing Level 1 image. You can align bands, combine repeated measurements of the same quantity and select the values for a [retrieval](../orsia-inverse/README.md). For a proposed camera, [plan a scan](#plan-a-scan) before simulating any reads.

## Combine two exposures with missing pixels

**Example: coadd two images of the same band.** The grids already coincide. Give the images equal weight. Where one exposure is missing, use the other. Where both are missing, keep the cell unavailable.

![At four positions, the two exposures give a mean of 4, a single value of 6, no value, and a mean of 10. Requesting positions 3, 2 and 0 returns 10 and 4 and excludes position 2.](coaddition.svg)

```python
import numpy as np
from orsia_instrument.reads import MeasurementStatus
from orsia_observations.bands import BandImage
from orsia_observations.coaddition import coadd
from orsia_observations.placement import ImagePlacement
from orsia_observations.selection import SelectionRejection, select_measurements

placement = ImagePlacement((1, 4))


def exposure(samples):
    values = np.array([samples], dtype=np.float64)
    valid = np.isfinite(values)
    status = np.where(valid, MeasurementStatus.VALID, MeasurementStatus.MISSING_READ)
    return BandImage(
        "radiance", "W m^-2 sr^-1 nm^-1", values, valid,
        np.zeros(values.shape, dtype=np.uint32), status.astype(np.uint8), placement,
    )


first = exposure([2, 6, np.nan, 8])
second = exposure([6, np.nan, np.nan, 12])
combined = coadd(((first, 1.0), (second, 1.0)))
selected = select_measurements(combined, [3, 2, 0])
if isinstance(selected, SelectionRejection):
    raise ValueError(selected.reason)
print(combined.values_rc)           # [[ 4.  6. nan 10.]]
print(selected.y)                   # [10.  4.]
print(selected.excluded_positions)  # [2]
```

At cell 0, the mean is `(2 + 6) / 2 = 4`. At cell 1, only the first exposure contributes, so the result stays at 6. `selected.positions` gives the original positions in the order of `selected.y`. Use that order for predictions and covariance. If no requested value is usable, inspect `reason` and `excluded_status` on the rejection.

## Band placement, resampling, and selection

**Start with reads or images.** Use `assemble_band` from `orsia_observations.bands` to place `CalibratedReads` by schedule position. Use `-1` for an unplaced cell. A scheduled read with no digital number (DN) keeps its missing-read status. For imported images, use `BandImage` as in the example, with a grid on `ImagePlacement` if you know it. In either case, flat indices count from zero across each row before advancing to the next.

`place_centers` and `place_regions` use the same calendar and C-order read indices as `assemble_band`. Supply the native read positions of the geometry records if a selection or permutation produced them. Geometry status does not change radiometric admission. A valid horizontal centre is usable even if its altitude is unknown.

**Align the images.** Equal shapes alone do not establish that the pixels cover the same ground. Choose the mapping that matches your input:

- **Pixel centres:** use [Geometry](../orsia-geometry/README.md#sample-using-a-reference-to-source-pixel-map) to compute `positions_between_grids`, or use a [registration estimate](../orsia-registration/README.md) to map target positions to source pixels. Pass the map and source geometry mask to an interpolator for `orsia_observations.spatial.resample`. A linear interpolator can transfer the same coefficients to the prediction, signed bias and covariance. A values-only method cannot.
- **Footprints:** use `resample_by_overlap` in the same module. It returns a band and its `AreaCoverage`. A missing contour can leave the total coverage unknown even when other intersections give a usable mean.

**Combine and select.** Share one `ImagePlacement` instance across the aligned inputs of `coadd`. Supply their joint covariance in concatenated band order when known. Separate band covariances do not specify the cross terms.

`orsia_observations.selection.select_measurements` selects admitted rows of `CalibratedReads` or cells of `BandImage` in request order. It returns exclusions with their original positions and status codes. The same selection applies to values, response rows, signed bias and both axes of a supplied covariance. A usable value stays selectable when its response or covariance is unavailable.

## Local uncertainty on explicit axes

For a processed product, use `BandImage.read_projection` or `MeasurementSelection.read_projection`. `ReadProjection` in `orsia_observations.measure` records the fixed linear coefficients and their native read axis. Placement, linear resampling and coaddition compose their actual coefficients. Selection keeps only the admitted rows in request order. The projection is available independently of prediction and error models. An imported band without read provenance or a values-only interpolator gives no projection. Coaddition requires a projection for every contributing band.

`weights` is a read-only `float64` matrix `W` in compressed sparse row (CSR) format. Its rows follow flattened C-order band cells or the selected vector `y`. Use the validity mask for band cells: an empty row does not establish a zero measurement. Columns concatenate the full schedules of `sources` in order. Each source retains the original `CalibratedReads`, including `timing.read_ids` and any calibration sensitivity. Nonzero entries identify the reads that affect each row. Exposure intervals alone do not identify these reads.

For several products, pass their projections in measurement order to `stack_read_projections` from the same module. Reuse the same `CalibratedReads` instance wherever products share native reads. The result lists sources once, in first occurrence order. Distinct instances stay separate even if their read IDs coincide. Arrange the native Jacobian `J` and joint covariance `C` in this column order. Use `W @ J` for the processed Jacobian and `orsia_foundations.covariance.propagate(C, W)` for `W C Wᵀ`, including cross-product correlations.

For a planned acquisition without measured bands, use `coadd_coefficients` on the intended admission masks. For separate exposures of one band, weights proportional to read sensitivity give the ratio of admitted total charge to admitted total sensitivity. Compose the planned placement, remapping and coaddition matrices in processing order. Apply the resulting `W` to `radiance` and `radiance_jacobian` from Instrument's [prepared spectral response](../orsia-instrument/README.md#reuse-a-spectral-response-for-repeated-predictions). An unavailable prediction with a nonzero coefficient makes that output unavailable.

### Account for alignment errors

When the map varies smoothly, use `orsia_observations.registration_uncertainty.propagate_coaddition` with `W` as the measurement Jacobian at fixed map parameters, and supply the derivatives of the complete processing chain at fixed input values as ordered `ParameterBlock` objects. For a shared parameter, put the sum of its sensitivities in one column. The joint covariance and optional signed bias follow the measurement columns first, then the parameter blocks in the supplied order. Keep the same order and units in the sensitivities and the error model. For the joined Jacobian `J = [W, J_parameter]`, the outputs are `J C Jᵀ` and `J b`. The joint covariance includes cross terms between measurements and map parameters and between parameter blocks. Separate marginal models do not establish those terms.

A block with `jacobian=None` leaves the joint projection unavailable. The fixed-map measurement projection and other explicitly supplied, differentiable marginal projections remain usable. Use zero derivatives only when zero sensitivity is established. If a perturbation can change the stencil, admission, or acceptance of an estimated map, replay the processing on perturbed inputs to assess those changes.

## Native spectral metadata

Use `orsia_observations.spectra.ReadSpectralMetadata` to describe all scheduled reads, including reads with no DN and planned reads before acquisition. For `CalibratedReads`, pass the metadata to `select_measurements` as `spectral_metadata=`. The metadata and the calibrated reads must share the same `ReadSchedule` instance. A missing spectral coordinate does not exclude a usable value.

If at least one requested value is admitted, `select_measurements` returns a `MeasurementSelection` that retains the supplied metadata in native order. Index the metadata and any independently supplied lines of sight with `positions` for admitted values and `excluded_positions` for gaps.

If the request is empty or no requested value is admitted, `select_measurements` returns a `SelectionRejection`. It provides `reason`, `excluded_positions` and `excluded_status`, but has no `spectral_metadata` or `positions` fields.

Supply channel centres and relative profiles, an along-slit coordinate, or interferometric metadata for the applicable reads. `signed_opd_m` is the nominal path of the first arm minus that of the second, in metres. For a spatial heterodyne spectrometer, `fringe_position_m` is the signed position relative to the port centre, in grating-plane metres, and `littrow_wavenumber_m_inv` is the vacuum Littrow reference in inverse metres. `SpatialHeterodyneSpectrometer.fringe_pixel` provides the centre and width used by its response. Use `NaN` for an unknown scalar coordinate and `None` for an unsupplied vector. These coordinates describe the samples; the read response still describes how each sample integrates light over wavelength, direction and time.

`port_difference_weights` takes explicit pairs of native positions and returns a sparse plus-minus operator and the positions of its defined pairs. The phase convention determines the sign independently of storage order. A pair with a missing or unusable read or an unknown port role has no output row. Apply the same coefficients to the values and Jacobian, and pass the retained pair positions to `compose_response` and `project_errors` for the prediction, signed bias and joint covariance.

## Plan a scan

Use `orsia_observations.plan_scan` to obtain an `AcquisitionPlan` for a single-detector `GenericCamera`. Supply the camera as `instrument`, a smooth Earth-fixed (ITRF) `pose_track` and both nominal ground sampling distances (GSDs) in metres. The scan covers `pose_track.validity` unless you supply a shorter `scan_interval` as a `TimeInterval` at the same UTC epoch.

At the midpoint of this interval, [Geometry](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time) estimates the pupil height `h` in metres and the speed `v` of the nadir point on WGS84 in m/s. Both must be positive. The planner uses these local values for the entire scan.

- **Across track:** `across_track_gsd_m` must match the centre pitch on the nadir tangent plane, `h * pitch_m / focal_length_m`, to relative tolerance `1e-9`. For filter imagers, `pitch_m` is the detector column pitch. For slit spectrometers, it is the detector row pitch divided by the absolute magnification along the slit. A mismatch raises `ValueError` because changing exposure time cannot change the optical sampling grid.
- **Along track:** the period between frame starts is `along_track_gsd_m / v` seconds. The integration time is `(along_track_gsd_m - along_track_gap_m) / v` seconds. The gap defaults to zero and must be nonnegative and smaller than the along-track GSD. It specifies travel without integration. Neighbouring ground footprints may still overlap.

The first exposure starts at the beginning of the interval. [Instrument](../orsia-instrument/README.md#plan-an-acquisition) schedules one read per selected pixel at the end of each complete exposure. The shutter stays open. The optional `pixels` selection follows `regular_frames` and defaults to the full detector. If no exposure fits, the plan contains no reads.

Call `plan.resolve()` to obtain the read schedule. Pointing changes at fixed pupil positions leave the schedule unchanged. Use the actual poses for geolocation: pointing, terrain and speed changes can alter the sampling distances on the ground.

### Check coverage of a ground line

Timing alone cannot tell you when all bands cover a ground line. A [simulated scan over Toulouse](../../notebooks/era5_hitran_instrument_responses.ipynb) follows two adjacent ground lines, A and B, each 50 m along track and 100 m across track. Each detector row carries one of the eight filters.

For each band, the example takes the union of the [read footprints](../orsia-geometry/README.md#aggregate-by-footprint-overlap) from all frames so far. It intersects the eight unions with each line and divides the common area by that line's 5,000 m². A read can contribute to both lines. The table shows cumulative geometric coverage in the full simulation, rounded to two decimal places.

| Frames | Mosaic reads | A in all eight bands | B in all eight bands |
| --- | ---: | ---: | ---: |
| 1 to 7 | 26 | 0.00% | 0.00% |
| 1 to 8 | 30 | 100.00% | 50.78% |
| 1 to 9 | 32 | 100.00% | 100.00% |

Frame 8 supplies the first reads from row 0. Their footprints extend about 25.4 m into B, where the other seven bands already overlap. In frame 9, the two additional reads from row 0 cover the rest of B to the precision shown.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
