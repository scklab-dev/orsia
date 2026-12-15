# Orsia Instrument

With `orsia-instrument`, you can [compare instrument designs](#compare-instrument-designs) by giving each one the same scene. The library predicts how many electrons each pixel collects and simulates the raw pixel value that the instrument records as a digital number (DN).

For a fixed filter or a filter mosaic, use the same [Level 1B processing](#produce-level-1b-frames) for recorded and simulated frames. For other optical models and readout sequences, the library provides [native calibration and projection operations](#process-detector-measurements).

## Produce Level 1B frames

[`FrameImager`](src/orsia_instrument/frames.py) in `orsia_instrument.frames` defines the measurement mode for a single detector with a `FixedFilterImager`. Give each `OpticalFilter` a distinct `band_id`. Reuse the same filter object wherever that band recurs in a mosaic. The filter mounted over a pixel determines both its simulated transmission and its output band.

Configure the camera, optical frame, exposure duration and optional frame period once. Each frame has one simultaneous reset and one read per selected pixel with the shutter open. By default the mode reads the full detector. A mode with a sparse readout supplies a deterministic `pixels(frame)` rule. `instrument.schedule(interval)` returns the complete read axis for the UTC interval and rejects an empty acquisition.

1. **Obtain telemetry.** For recorded data, decode the acquisition interval, full `DetectorReads` and flight configuration into `FrameTelemetry`. The configuration identifies the `FilterLayout` by block dimensions and band identifiers. Keep lost reads on the schedule with `received=False`. For a simulation, `raw = instrument.simulate(scene, acquisition, rng=rng)` returns the same telemetry. Only `FrameAcquisition` needs the simulated pose and readout laws.
2. **Supply calibration and navigation.** Bind `RadiometricCalibration` to `raw.reads.timing`. `ReadSensitivity.resolve` defaults to electrons per unit spectral radiance in W m⁻² sr⁻¹ nm⁻¹. Use the estimated pupil poses for navigation. The [Toulouse scan](../../notebooks/era5_hitran_instrument_responses.ipynb) uses identical simulated and estimated poses as a controlled case.
3. **Process the frames.** `l1b = instrument.to_l1b(raw, calibration, navigation)` verifies the detector addresses, read IDs, timing, shutter windows, filter layout, radiance quantity and units before forming bands. A mismatch raises `ValueError`. The mode [calibrates the DN](#process-detector-measurements) and uses navigation to compute the response and ground centres at the exposure midpoints. The default surface is the WGS84 ellipsoid. Set `surface` for terrain and configure `footprint_sampling` for geometric footprints of the active detector area during each exposure.

Each `band = l1b.bands[band_id]` contains the smallest detector rectangle enclosing that band’s scheduled pixels across the acquisition. Each frame uses that same rectangle. The image stacks the rectangles vertically in `l1b.frame_numbers` order. A scheduled pixel contributes its own radiance with unit weight. A lost read keeps its time and position with status `MISSING_READ`. Unscheduled cells and other filters inside the rectangle have status `UNPLACED`. Both kinds of gaps contain `NaN`. The mode preserves separate exposures because adjacent frames can cover different ground.

`band.placement.grid` holds WGS84 centres in degrees. A missing ground intersection leaves a pair of `NaN` coordinates without changing radiometric admission. `band.placement.footprints` holds the optional contours. `l1b.native`, `l1b.read_band_ids`, `l1b.centers` and `l1b.footprints` follow the complete read axis. For each admitted cell, `band.read_projection` identifies its source and coefficient. The response, signed bias and available covariance follow the same placement. [Observations](../orsia-observations/README.md) can then align products, combine repeated measurements and select values for retrieval.

## Compare instrument designs

### Absorption contrast by filter

The [instrument notebook](../../notebooks/era5_hitran_instrument_responses.ipynb) compares a wide filter with a mosaic of eight narrow filters. Both cameras observe the same spectrum for about 3.79 ms. The notebook repeats the calculation after adding a synthetic absorption feature that reduces the radiance by 70% at 1649 nm.

The table compares the mean electron counts for the wide filter and the mosaic band with the strongest contrast.

| Band | Original spectrum | With absorption | Electrons lost | Fraction lost |
| --- | ---: | ---: | ---: | ---: |
| Wide (1650 nm) | 11,566 | 10,190 | 1,376 | 11.9% |
| Mosaic (1649.375 nm) | 2,188 | 1,292 | 896 | 40.9% |

The narrow band loses about 41% of its signal. The wide filter also passes light at wavelengths where the absorption is weak, so the loss amounts to only 12%. Yet the wide filter collects so much more light that it loses more electrons.

To decide which loss is easier to measure, imagine taking two independent exposures with each camera, one per spectrum, and subtracting the counts. How much would that difference vary if you repeated the experiment?

Suppose the only sources of noise are photon noise and read noise of 3 electrons RMS per exposure. For the wide filter, the loss is about 9 times the standard deviation of the difference. For the mosaic band, it is about 15 times. **The absorption stands out more clearly in the narrow band.** Collecting fewer photons reduces the fluctuations in the electron count enough to offset the smaller loss.

<details>
<summary>Estimate the noise from the mean counts in the table</summary>

The [readout model](src/orsia_instrument/readout.py) draws the number of photoelectrons from a Poisson distribution, so its variance equals the mean count. Each read adds independent noise with a standard deviation of 3 electrons. This estimate neglects dark current, optical background, saturation and digitisation.

Both exposures contribute noise. Their variances add when we subtract the counts, so the standard deviation of the difference is `sqrt(original + with_absorption + 2 * 3²)` electrons. Dividing the loss by that standard deviation gives `1376 / 148 ≈ 9` for the wide filter and `896 / 59 ≈ 15` for the mosaic band.

</details>

The choice can change with the detector. If both cameras have the same high read noise and it dominates photon noise, the two differences have nearly the same spread. The larger loss in the wide filter then becomes an advantage.

### Check the response of one pixel

To see where the mean counts come from, start with a single pixel behind a Gaussian filter centred at 1650 nm. The filter has a full width at half maximum of 4 nm. We can check that the response falls to half its peak 2 nm on either side of the centre before we simulate an exposure.

Run the setup and the following blocks in order in the [workspace environment](../../DEVELOPMENT.md#environment).

<details>
<summary>Set up the camera, a fixed viewing direction and a uniform scene</summary>

```python
from datetime import UTC, datetime
import numpy as np
from orsia_foundations import SpectralCurve
from orsia_foundations.pose import OpticalFrame
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    AcquisitionPlan, Detector, EntranceOptics, FixedFilterImager, FocalPlaneArray,
    GenericCamera, IdealPointImage, OpticalFilter, gaussian_transmission,
    optical_response, regular_frames,
)

epoch = datetime(2026, 1, 1, tzinfo=UTC)
detector = Detector("chip", (1, 1), (10e-6, 10e-6), quantum_efficiency=0.5)
profile = gaussian_transmission(centre_nm=1650, fwhm_nm=4, peak=0.9)
objective = SpectralCurve(
    np.array([1640, 1660], dtype=np.float64), np.array([0.8, 0.8], dtype=np.float64),
)
camera = GenericCamera(
    EntranceOptics(focal_length_m=0.1, pupil_area_m2=1e-4, transmission=objective),
    FixedFilterImager(OpticalFilter(profile), IdealPointImage()),
    FocalPlaneArray.single(detector),
)


class FixedPose:
    validity = TimeInterval(epoch, 0, 1)
    earth_frame = "ITRF"
    optical_frame = OpticalFrame(("east", "south", "down"))

    def at(self, t_s):
        origin = np.array([6878137, 0, 0], dtype=np.float64)
        rotation = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
        return origin, rotation


class UniformScene:
    def spectrum(self, ray, t_s, lambda_nm):
        return np.full_like(lambda_nm, 0.02)


pose = FixedPose()
scene = UniformScene()
```

</details>

For an on-axis ray, the entire point image falls on the pixel. At the centre wavelength, the objective transmits 80% of the light and the filter transmits 90%. The detector converts half the photons that reach it into signal electrons on average. Multiplying the pupil area by these three factors gives an effective area of `1e-4 * 0.8 * 0.9 * 0.5 = 3.6e-5` m².

```python
area = optical_response(
    camera, epoch=epoch,
    directions_i=np.array([[0, 0, 1]], dtype=np.float64),
    times_s=np.array([0], dtype=np.float64),
    wavelength_nm=np.array([1648, 1650, 1652], dtype=np.float64),
)
print(area[0, 0, 0])  # [1.8e-05 3.6e-05 1.8e-05]
```

`area[0, 0, 0]` selects the first row, column and ray. The three remaining values give the effective area in m² at 1648, 1650 and 1652 nm. Both outer values are half the central one, as expected.

<a name="exposure-integration"></a>

### Mean photoelectron count

Now expose the pixel for 10 ms. The camera looks straight down at a uniform scene with a spectral radiance of 0.02 W m⁻² sr⁻¹ nm⁻¹ at the entrance pupil. The shutter stays open until the detector reads the pixel.

```python
frames = regular_frames(detector, start_s=0, stop_s=0.01, exposure_duration_s=0.01)
timing = AcquisitionPlan(epoch=epoch, detector=frames).resolve()
acquisition = camera.acquisition(
    timing, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1,
)
mean = acquisition.charge(scene)
print(mean.electrons, mean.valid)
```

The pixel collects about **2,546 signal electrons on average**. To predict the charge, `acquisition.charge(scene)` integrates over the whole passband, all contributing directions and the time the shutter is open. It converts the incident energy to photons at each wavelength and weights their contribution by the effective area and shutter transmission.

A gap in the input spectrum where the pixel responds makes the prediction unavailable. Check `mean.valid` before using `mean.electrons`. For a missing prediction, `mean.status` tells you why.

<a name="simulate-an-l0-acquisition-by-read"></a>

### Variation in raw pixel values

At 2 electrons per digital number (DN) and an offset of 10 DN, the mean signal corresponds to about 1,283 DN. For one exposure, the photon noise and read noise give a standard deviation of `sqrt(2546 + 3²) / 2`, or about 25 DN before rounding. We can check that estimate by simulating the same exposure 100 times.

```python
from orsia_instrument.readout import ReadoutLaw

electronics = ReadoutLaw(
    gain_e_per_dn=2, offset_dn=10, dark_rate_e_s=0, read_noise_e_rms=3,
    full_well_e=20_000, adc_max_dn_override=16_383,
)
rng = np.random.default_rng(42)
samples = [acquisition.simulate_reads(scene, electronics, rng) for _ in range(100)]
assert all(s.received[0] and s.flags[0] == 0 for s in samples)
pixel_values_dn = [s.dn[0] for s in samples]
print(np.mean(pixel_values_dn), np.std(pixel_values_dn))
```

The simulated standard deviation is about 26 DN, close to the estimate. Reusing `rng` gives a fresh draw each time. The assertion checks that every read arrived without a warning flag. Saturation or clipping can reduce the apparent variation in raw pixel values.

To repeat this check with the [two cameras in the notebook](../../DEVELOPMENT.md#swir-spectral-response-and-band-radiance), simulate pairs of exposures with and without the absorption. For each camera, compare the mean difference with its spread and record how often the detector saturates. Saturation can hide part of the loss.

<a name="compute-radiance-by-read"></a>

## Process detector measurements

### Valid and missing measurements

Three pixels share a 10 ms exposure. The instrument records a raw value of 110 DN for the first pixel and 10 DN for the last. The middle measurement never arrives. The processing pipeline has to distinguish that gap from the zero radiance measured by the last pixel.

A **read** is a measurement of one pixel at a specified time. Keep a place for every scheduled read, as the middle column shows. `raw.received` tells you which reads arrived. After calibration, `reads.valid` tells you which radiances you can use.

In this example, the electronic offset is 10 DN and the gain is 2 electrons per DN. Dark current and optical background contribute no charge.

![Read 0 gives 200 signal electrons and a radiance of 0.02 W m⁻² sr⁻¹ nm⁻¹. For read 1, the stored zero marks a missing read, so calibration returns NaN. Read 2 matches the offset and gives a valid zero radiance.](calibration.svg)

The code below uses `DetectorReads` to store the raw pixel values and the `received` mask. Simulated reads already have this format.

<details>
<summary>Set up the three reads and their calibration</summary>

This example runs independently in the [workspace environment](../../DEVELOPMENT.md#environment).

```python
from datetime import UTC, datetime
import numpy as np
from orsia_foundations.time import TimeInterval
from orsia_instrument import AcquisitionPlan, Detector, regular_frames
from orsia_instrument.calibration import RadiometricCalibration, calibrate
from orsia_instrument.reads import DetectorReads, ReadSensitivity

epoch = datetime(2026, 1, 1, tzinfo=UTC)
detector = Detector("chip", (1, 3), (10e-6, 10e-6), quantum_efficiency=0.8)
frames = regular_frames(detector, start_s=0, stop_s=0.01, exposure_duration_s=0.01)
timing = AcquisitionPlan(epoch=epoch, detector=frames).resolve()
sensitivity = ReadSensitivity.resolve(
    timing, 10_000, validity=TimeInterval(epoch, 0, 1),
    convention="flat spectrum per nm",
)
calibration = RadiometricCalibration(sensitivity, gain_e_per_dn=2, offset_dn=10, dark_rate_e_s=0)
```

</details>

```python
raw = DetectorReads(
    timing, dn=np.array([110, 0, 10], dtype=np.uint32),
    received=np.array([True, False, True]), flags=np.zeros(3, dtype=np.uint32),
)
reads = calibrate(raw, calibration)
print(reads.values)  # [0.02  nan 0.  ]
print(reads.valid)   # [ True False  True]
```

The two zeros occur at different stages. The zero in `raw.dn[1]` holds the place of a missing read, so calibration leaves `reads.values[1]` at `NaN`. For the last pixel, subtracting the offset from the measured 10 DN gives **a valid zero** in `reads.values[2]`.

For the first pixel, subtracting the 10 DN offset and multiplying by 2 electrons per DN gives 200 signal electrons. The sensitivity is 10,000 electrons per radiance unit, so the radiance is `200 / 10000 = 0.02` W m⁻² sr⁻¹ nm⁻¹. With a flat reference spectrum per nm, this is the constant spectral radiance that would produce the same signal through the band.

When dark current or warm optics also contribute charge, [calibration](src/orsia_instrument/calibration.py) subtracts their estimated contributions before dividing by sensitivity:

```text
signal_e = (dn - offset_dn) * gain_e_per_dn - dark_charge_e - optical_background_e
radiance = signal_e / sensitivity_e_per_radiance_unit
```

A read can arrive and still be unusable. The detector might have saturated, for instance, or the shutter might have stayed closed. **Select radiances with `reads.valid`**. For an excluded read, `reads.status` gives the reason.

### Geolocate detector coordinates

If you removed the gap and paired the two remaining radiances with the first two positions in the schedule, you would put the zero in the wrong place. Each position identifies a detector, row, column and set of exposure times. To find the ground location, you also need the camera’s viewing direction and pose at the time of observation.

Use `detector_projection(camera)` to map a detector row and column to a viewing direction. If the focal plane has several detectors, you must specify `detector_id`.

For a `FilterBasedImager`, omit `wavelength_nm`. For a `SlitSpectrometer`, dispersion shifts the image along the detector, so supply a finite, positive vacuum wavelength in nm as `wavelength_nm`. For other models, including `TwoBeamInterferometer` and `PartiallySampledInterferometer`, `detector_projection` raises `TypeError` because no built-in projection is available.

Pass the projection as `detector` to `detector_to_ground` in [Orsia Geometry](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time). Geometry uses the pose to trace the ray to the surface.

That point locates the nominal ray at one instant. During a scan, the camera moves while the shutter is open, and each pixel receives light from a range of directions. To see whether two bands observed the same area, compare their [ground footprints](../orsia-observations/README.md#check-coverage-of-a-ground-line).

The [frame mode](#produce-level-1b-frames) places the radiance and geometry together and retains the validity mask.

## Reference

### Choose a spectral model

`GenericCamera` combines the entrance optics, an optical model and a focal plane array. Choose the model according to what changes the spectrum that reaches a pixel. `FixedFilterImager`, `LinearVariableFilterImager` and `FabryPerotImager` all derive from `FilterBasedImager`.

| Optical configuration | Model | Effect on the measurement |
| --- | --- | --- |
| One filter for the whole image | [`FixedFilterImager`](src/orsia_instrument/instruments/fixed_filter_imager.py) with `OpticalFilter` | Each pixel sees the same passband. |
| Different passbands in blocks of pixels | `FixedFilterImager` with [`FilterMosaic`](src/orsia_instrument/filters/mosaic.py) | Each receiving pixel applies its own block’s filter, even when a blurred spot spans several blocks. |
| A passband that shifts along a row or column | [`LinearVariableFilterImager`](src/orsia_instrument/instruments/linear_variable_filter_imager.py) | The position of the spot within a pixel affects the wavelengths it transmits. |
| Resonances that shift with incidence angle | [`FabryPerotImager`](src/orsia_instrument/instruments/fabry_perot_imager.py) | A collimated ray passes through an etalon and an order-sorting filter. Several orders can contribute to one pixel. |
| A dispersed slit image | [`SlitSpectrometer`](src/orsia_instrument/instruments/slit_spectrometer.py) | Wavelength and position across the slit both affect the detector column. |
| A fringe sampled across detector columns | [`SpatialHeterodyneSpectrometer`](src/orsia_instrument/instruments/spatial_heterodyne_spectrometer.py) | All columns in a row of one output see the same angular field. Each pixel averages a different part of the fringe. |
| One or two complementary images | [`TwoBeamInterferometer`](src/orsia_instrument/instruments/two_beam_interferometer.py) | Optical path difference controls the fraction of light in each output. |
| Several optical paths observed simultaneously or in sequence | [`PartiallySampledInterferometer`](src/orsia_instrument/instruments/partially_sampled_interferometer.py) | Channels share the pupil and occupy separate detector regions. Each channel can have its own modulation. |

The [camera interface](src/orsia_instrument/camera.py) describes the response arrays and detector selection. When configuring the [detector layout](src/orsia_instrument/components.py), distinguish the pixel pitch from the active area. Light that falls in a gap is already lost. Including that loss in the point spread function or quantum efficiency would count it twice.

For a custom model, [`OpticalInstrument`](src/orsia_instrument/instruments/optical_instrument.py) defines how to declare the directions and wavelengths that can contribute and the fraction of photons that reach the active area before conversion. Missing optical characterisation must remain distinguishable from zero transmission.

<a name="native-read-axis"></a>

### Plan an acquisition

A reset starts a new accumulation of charge. A shutter opening determines when scene light can contribute. A read samples the accumulated charge. If you read the same pixel twice without a reset, the second read includes the earlier charge even if the first measurement never arrived.

[Scheduling](src/orsia_instrument/scheduling.py) covers regular frames, staggered rows, repeated reads and shutter windows. `regular_frames` schedules one read per selected pixel at the end of each complete exposure. `AcquisitionPlan.resolve()` matches those intervals to the shutter openings. For a moving camera, you can also [plan a scan](#plan-a-scan) from the pose and desired ground sampling distances.

### Plan a scan

[`orsia_instrument.planning.plan_scan`](src/orsia_instrument/planning.py) returns an `AcquisitionPlan` for a single-detector `GenericCamera` with a `FilterBasedImager` or `SlitSpectrometer`. Other optical models raise `TypeError`. Supply a smooth Earth-fixed (ITRF) `pose_track` and the nominal ground sampling distances (GSDs) in metres. The scan spans `pose_track.validity` unless you supply a shorter `scan_interval` at the same UTC epoch.

At the scan midpoint, [Geometry](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time) estimates the pupil height `h` in metres and the speed `v` of the nadir point on WGS84 in m/s. Both must be positive. The planner uses these values throughout the scan.

- **Along track**, the time between frame starts is `along_track_gsd_m / v` seconds. The exposure lasts `(along_track_gsd_m - along_track_gap_m) / v` seconds. The gap is the distance travelled without integration. It defaults to zero and must satisfy `0 <= along_track_gap_m < along_track_gsd_m`. The ground footprints can still overlap.
- **Across track**, the optics set the pitch. For a filter imager, `pitch_m` is the detector column pitch. For a slit spectrometer, it is the detector row pitch divided by the absolute magnification along the slit. `across_track_gsd_m` must match `h * pitch_m / focal_length_m` on the nadir tangent plane to a relative tolerance of `1e-9`. A mismatch raises `ValueError` because changing exposure time cannot change this pitch.

The first exposure starts at the beginning of the interval. `regular_frames` schedules one read per selected pixel at the end of each complete exposure with the shutter open. The `pixels` argument follows `regular_frames` and defaults to the full detector. If no exposure fits, the plan contains no reads.

Call `plan.resolve()` to get the schedule. To configure `FrameImager` directly from the same ground distances, use `orsia_instrument.planning.scan_cadence` to obtain the exposure duration and frame period in seconds. Pointing changes at fixed pupil positions leave it unchanged. To find the actual ground spacing and coverage, geolocate the reads with the acquisition poses and terrain.

### Calculate the difference between interferometer ports

For interferometers, `orsia_instrument.spectra` supplies lower-level processing operations. The frame mode does not produce interferometer Level 1B products. Specify the ordered arms, phase offsets and physical port roles. `signed_opd_m` is the optical path of the first arm minus that of the second, in metres. For a spatial heterodyne spectrometer, `fringe_position_m` is the signed position from the port centre in grating-plane metres. `littrow_wavenumber_m_inv` is the vacuum Littrow reference in inverse metres. `SpatialHeterodyneSpectrometer.fringe_pixel` gives the centre and width used by the response.

Give `port_difference_weights` explicit pairs of original read positions for the same optical sample. The port roles determine the sign: **positive port minus negative port**, regardless of storage order. Known roles must be complementary and refer to the same ordered arms. A missing or invalid read or an unknown port role leaves the pair without an output row.

The function returns sparse coefficients and the original positions of the retained pairs. Apply the coefficients to the values and Jacobian. Use the same coefficients and pair positions with `compose_response` and `project_errors` from `orsia_instrument.measure` for the predictions, signed bias and joint covariance. If a read occurs in several pairs, its error affects each of those differences.

### Resolve changes during the exposure

For a spatially varying [scene](../orsia-scene/README.md), the acquisition traces rays from the entrance pupil at different times. The pose supplies the pupil position and orientation in the International Terrestrial Reference Frame (ITRF). It must share the schedule’s UTC epoch and the acquisition’s `OpticalFrame` object.

A single sample at the centre of a pixel can miss a boundary that crosses the pixel during exposure. Near a boundary, start with the default integrated sampling. Increase the time sampling and refine the angular sampling separately to check how each affects the signal. The [acquisition interface](src/orsia_instrument/acquisition.py) describes when you can use `sampling="midpoint"` to reduce scene evaluations.

### Compare predicted and measured radiance

The [raw reads and sensitivity](src/orsia_instrument/reads.py) must share the same `ReadSchedule` object. Calibration must cover the whole interval from reset to read.

For predictions, `acquisition.read_response(sensitivity).predict(scene)` divides the mean scene charge by the sensitivity for each read. Reuse the measurement schedule and sensitivity, then compare radiances only where both results are valid.

For a simulated calibration, the charge from a unit reference spectrum gives the sensitivity. Recomputing it for each design compares separately calibrated instruments. Keeping the original sensitivity shows how an optical change affects measurements under the original calibration.

### Reuse a spectral response for repeated predictions

When the spectrum is the same along all rays, `acquisition.prepare_spectral_response(grid)` computes the integration weights once. Each read includes all charge since reset, so its spectrum must represent that whole interval. If the spectrum changes during the interval, a `SpectralTimeline` lets you predict charge across those changes.

For spectra that are constant over each accumulation, the [prepared response](src/orsia_instrument/acquisition.py) provides `radiance` and `radiance_jacobian` for a fixed sensitivity. The timeline option predicts charge only. Prepare a new response when the optics, timing, spectral grid or times of spectral changes differ.

### Optical background and calibration errors

Warm optics can contribute electrons even when the scene is dark. The [thermal models](src/orsia_instrument/thermal.py) calculate this background from component emission or tabulated rates. `simulate_reads` includes it when you supply `thermal_model` and `temperatures`. For correction, set `RadiometricCalibration.thermal_model` and pass the estimated temperatures to `calibrate`.

Subtracting the mean background leaves its shot noise in the measurement. Two reads of the same pixel after the same reset share the background charge accumulated through the earlier read. Their covariance from this source equals that mean charge divided by the product of the two sensitivities. Different pixels or resets share none of this noise.

In the [calibration error model](src/orsia_instrument/calibration.py), `background.radiance_covariance(sensitivity, positions)` gives this contribution in squared radiance units. The positions are the indices of the valid reads you want to compare in the original schedule. Specify each index once, in the order you want for the covariance matrix.
