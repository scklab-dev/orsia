# Orsia Observations

`orsia_observations` turns [calibrated detector reads](../orsia-instrument/README.md#process-detector-measurements) into band images or a vector of measurements for a [retrieval](../orsia-inverse/README.md). You can also start with Level 1 images. When you combine reads, the retrieval needs a prediction for the same combination. Orsia can track which reads contributed, how much each contributed and when the detector collected the light.

You can use the same processing to **evaluate a proposed instrument**. Plan a scan, check which ground areas all bands cover and calculate how the processing affects sensitivity and uncertainty before you collect any data.

## From acquisition to usable measurements

| Step | What you can do with `orsia_observations` |
| --- | --- |
| 1. [Plan a scan](#plan-a-scan) | For a filter imager or slit spectrometer, `plan_scan` calculates the frame period and exposure duration from the trajectory and requested ground spacing. It checks the across-track spacing against the optics. |
| 2. [Build a band image](#build-a-band-image) | Place calibrated reads in rows and columns with `assemble_band`. Use `place_centers` and `place_regions` to put their ground centres and footprints in the same order. |
| 3. [Combine acquisitions](#combine-acquisitions) | Use `coadd` to calculate a weighted mean of the valid observations at each cell of a shared grid. |
| 4. [Select measurements](#select-measurements) | Use `select_measurements` to extract valid reads or image pixels in the order the retrieval expects. Inspect which positions it excluded and why. |

**You can work with [spectral channels or interferometer ports](#spectrometry-and-interferometry) without building an image.** If the model predicts individual reads, go straight to step 4. If you already have aligned images, start at step 3 for repeated exposures or step 4 for a single image.

![Select calibrated reads directly or select pixels from band images. You can assemble the images from reads or import Level 1 images. Both paths preserve the requested order of valid measurements.](diagrams/measurement-paths.svg)

## Band placement, resampling, and selection

**Example: two acquisitions of the same ground area.** A detector observes three ground cells twice in the same band. The retrieval needs one radiance per cell in the order `[1, 2, 0]`. We will build one image per exposure, combine the two images and keep the valid cells in the requested order.

### Build a band image

**Step 2.** Each exposure covers the same three cells. The schedule lists them from right to left, but the image columns run from left to right. The `CalibratedReads` object `reads` contains these six entries in schedule order, with radiances in W m⁻² sr⁻¹ nm⁻¹:

| Schedule position | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exposure | First | First | First | Second | Second | Second |
| Ground cell | 2 | 1 | 0 | 2 | 1 | 0 |
| Radiance | Missing | 10 | 10 | Missing | Missing | 14 |

For each output cell, give [`assemble_band`](src/orsia_observations/bands.py) the position of its read in the schedule. For cell 0, those positions are **2 and 5**. Put them first in the two index arrays. Keep positions 0 and 3 for cell 2 even though both reads are missing.

<details>
<summary>Run the example: create the six calibrated reads in Python</summary>

In the [source environment](../../DEVELOPMENT.md#environment), run this setup and then the code for steps 2, 3 and 4 in the same session. The two exposures span seconds 0 to 1 and 2 to 3 from the same UTC epoch. In this example, `NaN` marks a missing read.

```python
from datetime import UTC, datetime

import numpy as np
from orsia_foundations.image import PixelAddresses
from orsia_foundations.timebase import OpticalWindows
from orsia_instrument.reads import CalibratedReads, MeasurementStatus
from orsia_instrument.scheduling import ReadSchedule

pixels = PixelAddresses(
    rc=np.array([[0, 2], [0, 1], [0, 0]] * 2, dtype=np.intp),
    detectors=("detector",),
    detector_index=np.zeros(6, dtype=np.intp),
    ports=(),
    port_index=np.full(6, -1, dtype=np.intp),
)
bounds = np.array([[0, 1]] * 3 + [[2, 3]] * 3, dtype=np.float64)
timing = ReadSchedule(
    epoch=datetime(2026, 1, 1, tzinfo=UTC),
    read_ids=np.arange(100, 106, dtype=np.int64),
    pixels=pixels,
    accumulation_bounds_s=bounds,
    windows=OpticalWindows(bounds[:, None, :]),
)
values = np.array([np.nan, 10, 10, np.nan, np.nan, 14], dtype=np.float64)
valid = np.isfinite(values)
status = np.where(valid, MeasurementStatus.VALID, MeasurementStatus.MISSING_READ)
reads = CalibratedReads(
    timing=timing,
    quantity="radiance",
    unit="W m^-2 sr^-1 nm^-1",
    values=values,
    valid=valid,
    flags=np.zeros(6, dtype=np.uint32),
    status=status.astype(np.uint8),
)
```

</details>

```python
from orsia_observations.bands import assemble_band
from orsia_observations.placement import ImagePlacement

placement = ImagePlacement((1, 3))  # One row, three columns
first = assemble_band(reads, placement, np.array([2, 1, 0], dtype=np.intp))
second = assemble_band(reads, placement, np.array([5, 4, 3], dtype=np.intp))

print(first.values_rc)   # [[10. 10. nan]]
print(second.values_rc)  # [[14. nan nan]]
```

`assemble_band` copies the values without interpolation. List zero-based schedule positions across each row before advancing to the next row (C order). Each read can appear at most once per image. A missing read retains its `MISSING_READ` status. Use `-1` when no read corresponds to a cell. That cell has status `UNPLACED`.

If you have ground centres or footprints, apply the same ordering to the geometry. For the second image, `place_centers` and `place_regions` also need the indices `[5, 4, 3]` and the schedule `reads.timing`. If you selected or reordered the geometry records, supply their original read positions. A horizontal centre can remain usable when the altitude is unknown. Geometry status and radiometric validity are independent.

<details>
<summary>Alternative input: start with two aligned Level 1 images</summary>

Run this block instead of step 2 and its setup, then continue with step 3. Include the grid in `ImagePlacement` when you know it. Use `valid_rc` to decide which values to include and `status_rc` and `flags_rc` to inspect quality. A cell with `INCOMPLETE_SUPPORT` can still have a usable radiance.

These imported images contain values and quality information only. In this example, `NaN` marks a missing read. The two images share one `ImagePlacement` because their cells already correspond.

```python
import numpy as np
from orsia_instrument.reads import MeasurementStatus
from orsia_observations.bands import BandImage
from orsia_observations.placement import ImagePlacement

placement = ImagePlacement((1, 3))


def exposure(samples):
    values = np.array([samples], dtype=np.float64)
    valid = np.isfinite(values)
    status = np.where(valid, MeasurementStatus.VALID, MeasurementStatus.MISSING_READ)
    return BandImage(
        quantity="radiance",
        unit="W m^-2 sr^-1 nm^-1",
        values_rc=values,
        valid_rc=valid,
        flags_rc=np.zeros(values.shape, dtype=np.uint32),
        status_rc=status.astype(np.uint8),
        placement=placement,
    )


first = exposure([10, 10, np.nan])
second = exposure([14, np.nan, np.nan])
```

</details>

### Combine acquisitions

**Step 3.** In the two images from [step 2](#build-a-band-image), each column covers the same ground in both exposures. Give `first` a weight of 1 and `second` a weight of 3. At cell 0, both values are valid, so the combined radiance is **13**: `(1 × 10 + 3 × 14) / (1 + 3)`.

```python
from orsia_observations.coaddition import coadd

combined = coadd(((first, 1.0), (second, 3.0)))
print(combined.values_rc)  # [[13. 10. nan]]
print(combined.valid_rc)   # [[ True  True False]]
```

[`coadd`](src/orsia_observations/coaddition.py) divides the weighted sum at each cell by the sum of the weights of its valid observations. At cell 1, only the first exposure contributes, so the result is `1 × 10 / 1 = 10`. At cell 2, neither exposure contributes. The cell stays in the image with status `NO_CONTRIBUTION`.

Apply the same weights to the model predictions `p₁` and `p₂` for the two exposures at each cell:

| Cell | First image | Second image | Effective weights | Combined radiance | Prediction to compare with it |
| --- | ---: | ---: | --- | ---: | --- |
| 0 | 10 | 14 | ¼, ¾ | 13 | `(p₁ + 3 p₂) / 4` |
| 1 | 10 | Missing | 1, 0 | 10 | `p₁` |
| 2 | Missing | Missing | None | Unavailable | Exclude this cell |

[Compare with a four-cell example using equal weights](coaddition.svg)

Before combining acquisitions, check that they are physically and temporally compatible. Two arrays of the same shape can cover different ground areas. If the grids differ, [resample the images](#change-grids) onto a shared grid first. All inputs to `coadd` must share the same `ImagePlacement` instance, quantity and unit. Supply finite, nonnegative weights per image or per cell. Only valid values with positive weight contribute. To retain the link to the original reads, supply a read projection for every contributing image.

### Select measurements

**Step 4.** The retrieval requests cells `[1, 2, 0]` from the [combined image](#combine-acquisitions). [`select_measurements`](src/orsia_observations/selection.py) takes **10** from cell 1, skips invalid cell 2 and takes **13** from cell 0. The measurement vector is `y = [10, 13]`.

```python
from orsia_instrument.reads import MeasurementStatus
from orsia_observations.selection import SelectionRejection, select_measurements

selected = select_measurements(combined, [1, 2, 0])
if isinstance(selected, SelectionRejection):
    raise ValueError(selected.reason)

print(selected.positions)           # [1 0]
print(selected.y)                   # [10. 13.]
print(selected.excluded_positions)  # [2]
for code in selected.excluded_status:
    print(MeasurementStatus(code).name)  # NO_CONTRIBUTION
```

Use `selected.positions` to match each element of `y` to its prediction. Compare `y[0]` with the first exposure's prediction at cell 1 and `y[1]` with the weighted mean at cell 0.

For a `BandImage`, positions count cells from zero in C order. To select individual reads directly, pass `CalibratedReads` instead. For example, `select_measurements(reads, [5, 2])` returns the two radiances for cell 0 in reverse exposure order, `y = [14, 10]`. Omit `positions` to request all values. Repeated or out-of-range positions raise `ValueError`.

`MeasurementSelection` uses the order of `y` for the available response, signed bias and both axes of the covariance. A missing response or covariance does not exclude a valid value. Inspect `excluded_positions` and `excluded_status` for gaps. If nothing remains, `SelectionRejection.reason` distinguishes `empty_request` from `no_valid_value`.

### Change grids

Use [`resample`](src/orsia_observations/spatial.py) to put a band on a target `ImagePlacement`. In `result = resample(band, target=target, interpolator=interpolator)`, the interpolator determines what each output pixel represents. Choose it from `orsia_geometry.sampling`:

- **Value at a target centre.** Use [`positions_between_grids`](../orsia-geometry/README.md#sample-using-a-reference-to-source-pixel-map) or a [registration estimate](../orsia-registration/README.md) to express each target centre in source pixel coordinates. Pass the resulting `TargetToSourceMap` to `Bilinear(mapping)` to interpolate between neighbours or to `Nearest(mapping)` to select the closest source centre.
- **Mean over a target footprint.** For an intensive quantity such as radiance, use `AreaOverlap(source=footprints, area_crs=crs)`. Supply source footprints or a `RasterGrid` and a projected coordinate reference system with axes in metres. By default, the target raster defines the cells. Pass `target_cells` to `AreaOverlap` to override those cells or to supply footprints when the target has no raster.

![The same target cell crosses four source pixels. Interpolation estimates the value at the cross. Area weighting gives more weight to valid pixels with larger shaded intersections.](diagrams/resampling.svg)

`resample` supplies the band values and `band.valid_rc` to the interpolator. If you also pass `source_admit_rc`, a source pixel must pass both masks. You can reuse the same interpolator for bands that share the same geometry. Each call returns a `ResamplingResult` with two fields:

- **`result.band`** holds the resampled `BandImage` on `target`, in the original units and precision. For centre sampling, every source pixel with nonzero weight must pass the mask. For `AreaOverlap`, each admitted pixel's weight is its intersection area with the target cell divided by the sum of all contributing areas. Without a positive intersection, the cell has no value.
- **`result.coverage`** is `None` for centre sampling. With `AreaOverlap`, it holds an `AreaCoverage` for the same source mask. `fraction_rc` divides the area of the union of the intersections by the target cell area, counting shared ground only once. If an admitted source contour is missing, the fraction can be `NaN` even when the known intersections give a usable mean. Check `result.band.valid_rc` separately.

All three interpolators supply fixed linear coefficients. `resample` uses them to transfer the available read projection, response, errors, source flags and exposure intervals. For a custom interpolator, implement [`InterpolationMethod.prepare`](../orsia-geometry/src/orsia_geometry/sampling.py). If the prepared interpolator supplies only values and sampling statuses, `resample` cannot transfer this information.

## Contributing reads and exposure intervals

To model cell 0 from individual detector reads, you need to know which reads contributed to each image. When you start from calibrated reads, Orsia can preserve this information through placement, fixed linear resampling and coaddition. For imported images, supply the read projection, exposure intervals and response explicitly if you need them.

**Reads and weights.** `BandImage.read_projection` maps the original reads to image cells. `MeasurementSelection.read_projection` keeps the rows for the selected measurements in `y` order. In this example, `y[0]` comes entirely from schedule position 1. For `y[1]`, positions 2 and 5 carry weights of ¼ and ¾. Direct selection gives each retained read a weight of 1.

**Exposure intervals.** `assemble_band` links a cell to its scheduled exposure windows. [Temporal support](src/orsia_observations/temporal_support.py) records the union of the contributing windows in `BandImage.temporal_support`. Overlapping or touching intervals merge. Two exposures separated by a gap remain two intervals, even when they produce one value. Combining intervals for a cell requires a common UTC epoch. If any contributor lacks timing information, the cell's exposure intervals are unknown.

Read the rows in `y` order. At cell 0, the second exposure carries three times the weight of the first, even though the two windows have the same duration in this illustration.

![Cell 1 gives the first value, 10, from the first exposure alone. Cell 0 gives the second value, 13, with weights of one quarter and three quarters. The gap between exposures remains outside both intervals.](diagrams/weights-and-time.svg)

**Predictions.** When the input responses are available, [`compose_response`](src/orsia_observations/measure.py) applies the processing coefficients to the predicted values. Call `selected.response.predict(field)` with the radiance field at the entrance pupil if `selected.response` is available. Check the returned status for each prediction before comparing it with `selected.y`. At cell 0, both predictions must be available. At cell 1, only the first matters.

## Local uncertainty on explicit axes

At cell 1 in the example, the variance is that of the first exposure alone. At cell 0, let `V₁` and `V₂` be the error variances of the two radiances and `C₁₂` their covariance. The variance of the weighted mean is `(V₁ + 6 C₁₂ + 9 V₂) / 16`. Separate image variances leave the middle term unknown. For a covariance that spans images, give `coadd` a `covariance_provider` for their joint covariance, with cells in C order within each successive input image.

### Propagate read errors and sensitivities

For fixed geometry, weights and validity masks, [`ReadProjection.weights`](src/orsia_observations/measure.py) gives the matrix `W` that maps calibrated reads to the output. It is a read-only `float64` matrix in compressed sparse row (CSR) format. Each row represents one image cell in C order or one element of `y`. For an image, check `valid_rc` before interpreting a row. An empty row can mean that the cell has no value.

The columns follow the complete schedules of `ReadProjection.sources` in sequence. Each source retains its read IDs in `timing.read_ids` and any calibration sensitivity. Arrange the read errors and derivatives in this column order:

| Input | Result after processing |
| --- | --- |
| Signed bias `b` in measurement units | `W b` |
| Joint error covariance `C` in squared measurement units | `W C Wᵀ` |
| Jacobian `J` of predicted reads with respect to the parameters of interest | `W J` |

Two pixels that share a read also share its noise, even if the original reads have independent errors. To account for shared reads across products, pass their projections in measurement order to `stack_read_projections`. Reuse the same `CalibratedReads` instance for shared reads. The result lists each source once, in first occurrence order. Distinct instances remain separate even if their read IDs match. Use the resulting `W` in `orsia_foundations.covariance.propagate(C, W)` and `W @ J`.

### Account for alignment errors

A registration error can change the weights of the source pixels that contribute to a target pixel. When the mapping varies smoothly, [`propagate_coaddition`](src/orsia_observations/registration_uncertainty.py) estimates the effect to first order. Supply `W` at fixed map parameters and the derivatives of the complete processing chain at fixed input values in ordered `ParameterBlock` objects. For a shared parameter, sum its contributions in one column.

The joint Jacobian `D` consists of `W` followed by the parameter blocks. Use the same order and units for the joint covariance `C_joint` and optional signed bias `b_joint`. Include cross terms between measurements and parameters and between parameter blocks. The outputs are `D C_joint Dᵀ` and `D b_joint`.

Use `jacobian=None` for an unknown derivative. The joint result then remains unavailable, while the fixed-map result and any supported marginal results remain usable. If a perturbation can change the set of interpolated neighbours, the validity mask or the acceptance of a registration estimate, rerun the processing on perturbed inputs to assess its effect.

## Evaluate a proposed instrument

### Plan a scan

[`orsia_observations.plan_scan`](src/orsia_observations/planning.py) returns an `AcquisitionPlan` for a single-detector `GenericCamera` with a `FilterBasedImager` or `SlitSpectrometer`. Other optical models raise `TypeError`. Supply a smooth Earth-fixed (ITRF) `pose_track` and the nominal ground sampling distances (GSDs) in metres. The scan spans `pose_track.validity` unless you supply a shorter `scan_interval` at the same UTC epoch.

At the scan midpoint, [Geometry](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time) estimates the pupil height `h` in metres and the speed `v` of the nadir point on WGS84 in m/s. Both must be positive. The planner uses these values throughout the scan.

- **Along track**, the time between frame starts is `along_track_gsd_m / v` seconds. The exposure lasts `(along_track_gsd_m - along_track_gap_m) / v` seconds. The gap is the distance travelled without integration. It defaults to zero and must satisfy `0 <= along_track_gap_m < along_track_gsd_m`. The ground footprints can still overlap.
- **Across track**, the optics set the pitch. For a filter imager, `pitch_m` is the detector column pitch. For a slit spectrometer, it is the detector row pitch divided by the absolute magnification along the slit. `across_track_gsd_m` must match `h * pitch_m / focal_length_m` on the nadir tangent plane to a relative tolerance of `1e-9`. A mismatch raises `ValueError` because changing exposure time cannot change this pitch.

The first exposure starts at the beginning of the interval. [Instrument](../orsia-instrument/README.md#plan-an-acquisition) schedules one read per selected pixel at the end of each complete exposure with the shutter open. The `pixels` argument follows `regular_frames` and defaults to the full detector. If no exposure fits, the plan contains no reads.

Call `plan.resolve()` to get the schedule. Pointing changes at fixed pupil positions leave it unchanged. To find the actual ground spacing and coverage, geolocate the reads with the acquisition poses and terrain.

### Check coverage of a ground line

**Example: when do all eight filters cover the same ground?** In the [simulated Toulouse scan](../../notebooks/era5_hitran_instrument_responses.ipynb), each detector row carries a different filter. Two adjacent ground lines, A and B, each measure 50 m along track and 100 m across track. A single footprint can intersect both lines.

For each band, the notebook takes the union of its [read footprints](../orsia-geometry/README.md#aggregate-by-footprint-overlap) up to the current frame. It intersects all eight unions with each line and divides the common area by the line's 5,000 m². The full simulation gives these cumulative coverage fractions:

| Frames | Mosaic reads | A in all eight bands | B in all eight bands |
| --- | ---: | ---: | ---: |
| 1 to 7 | 26 | 0.00% | 0.00% |
| 1 to 8 | 30 | 100.00% | 50.78% |
| 1 to 9 | 32 | 100.00% | 100.00% |

![Cumulative coverage in the simulated Toulouse scan. All eight bands first overlap in frame 8, covering A and the western 50.78% of B. By frame 9 the common area spans both lines to the precision shown.](diagrams/toulouse-coverage.svg)

Frame 8 supplies the first reads from row 0. Their footprints cover A and extend about 25.4 m into B, where the other seven bands already overlap. Frame 9 covers the rest of B to the precision shown. This calculation measures geometric coverage. The retrieval also needs valid measurements in the required bands.

### Predict performance before acquisition

To compare processing choices before measurements exist, call `orsia_observations.coaddition.coadd_coefficients` with the shared placement, a sequence of `(validity_mask, weight)` pairs and a slice of target rows. Each pair describes one planned image. For separate exposures of one band, weighting each radiance by its read sensitivity gives the total signal charge divided by the total sensitivity of the contributing reads.

Compose the planned placement, resampling and coaddition matrices in processing order to obtain `W`. Apply `W` to `radiance` and `radiance_jacobian` from Instrument's [prepared spectral response](../orsia-instrument/README.md#reuse-a-spectral-response-for-repeated-predictions). A missing prediction with a nonzero coefficient makes that output unavailable. Apply the same weights to the [joint error model](#propagate-read-errors-and-sensitivities) to compare the change in sensitivity with the change in noise.

## Spectrometry and interferometry

If your model predicts each spectral sample, keep the original read schedule. [`ReadSpectralMetadata`](src/orsia_observations/spectra.py) describes every scheduled read, including planned reads and those with no digital number. The coordinates identify the samples. The response describes how each read integrates light over wavelength, direction and time.

### Select spectral channels

Supply channel centres and relative profiles or an along-slit coordinate in metres. Pass the metadata as `spectral_metadata=` to `select_measurements` with `CalibratedReads` that share the same `ReadSchedule` instance. Use `NaN` for an unknown scalar coordinate and `None` for an omitted vector. A missing coordinate does not exclude a valid measurement.

The selection keeps the metadata in schedule order even when you reorder the values. Use `positions` to look up the coordinates and any separately supplied lines of sight for `y`. Use `excluded_positions` to inspect gaps. A `SelectionRejection` has neither `positions` nor `spectral_metadata`.

### Calculate the difference between interferometer ports

You can process interferometer reads even though `plan_scan` cannot schedule them. Specify the ordered arms, phase offsets and physical port roles. `signed_opd_m` is the optical path of the first arm minus that of the second, in metres. For a spatial heterodyne spectrometer, `fringe_position_m` is the signed position from the port centre in grating-plane metres. `littrow_wavenumber_m_inv` is the vacuum Littrow reference in inverse metres. `SpatialHeterodyneSpectrometer.fringe_pixel` gives the centre and width used by the response.

Give `port_difference_weights` explicit pairs of original read positions for the same optical sample. The port roles determine the sign: **positive port minus negative port**, regardless of storage order. Known roles must be complementary and refer to the same ordered arms. A missing or invalid read or an unknown port role leaves the pair without an output row.

The function returns sparse coefficients and the original positions of the retained pairs. Apply the coefficients to the values and Jacobian. Use the same coefficients and pair positions with `compose_response` and `project_errors` for the predictions, signed bias and joint covariance. If a read occurs in several pairs, its error affects each of those differences.

[Orsia libraries](../../README.md#libraries)
