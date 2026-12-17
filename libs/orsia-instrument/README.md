# Orsia Instrument

Use `orsia-instrument` to turn detector readings into radiances. You can start with **recorded telemetry** or **simulate an acquisition** from a scene. Once you have Level 0 (L0), both paths use the same instrument and the same processing steps.

Use [`orsia_instrument.selection`](selection.md) to select components from a Level 1B product for retrieval. Before acquisition, you can [apply the same rules to planned components](selection.md#predict-performance-before-acquisition) to select the corresponding Jacobian rows and errors.

For observation planning, [predict the detector command and assess the measurements](#predict-an-observation) before simulating charge.

## Process an acquisition

Choose an [instrument](#delivered-measurements) and keep the acquisition plan that specifies which pixels to read and when. Here `mounted` combines the instrument, platform and fixed optical mount. Each step returns a [product](src/orsia_instrument/products.py) in memory.

| Product | Creation | Result |
| --- | --- | --- |
| [L0](#obtain-l0) | Decode telemetry into `L0` or simulate it with `l0 = mounted.simulate_l0(scene, plan)` | `l0.reads.dn` holds raw digital numbers (DN). `l0.reads.received` tells you which reads arrived. |
| [Level 1A (L1A)](#create-l1a) | `l1a = instrument.to_l1a(l0, plan)` | `l1a.samples` holds corrected detector signals in electrons or electrons per second. |
| [Level 1B (L1B)](#create-l1b) | `l1b = mounted.to_l1b(l1a)` | `l1b.measurements` groups radiances by scene element and acquisition cycle. `l1b.unit` gives their unit. |

The example follows one pixel through a 10 ms exposure. The imager observes a uniform scene through a fixed filter centred at 1650 nm. We know the input spectral radiance, so we can check how closely L1B recovers it.

Run the Python blocks in order in the [workspace environment](../../DEVELOPMENT.md#environment). At L0, choose either the simulation or the decoded read.

### Configure the instrument and plan the exposure

`FixedFilterImager` produces one radiance per pixel per exposure. For simulation, set `Detector.readout` to a `ReadoutParameters` instance. `digitize()` uses these parameters to convert charge to DN. The installed channel sets the inclusive ADC limit `DetectorPlacement.adc_max_dn`. Simulation raises `ValueError` if either is missing for a scheduled detector.

`DetectorCalibration` supplies the estimates used to convert DN back to electrons. Here the estimates match the simulated detector. Planning and processing ignore `readout`, so you can omit it for recorded data.

```python
from datetime import UTC, datetime

import numpy as np

from orsia_foundations import SpectralCurve
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FocalPlaneArray,
    IdealPointImage,
    OpticalFilter,
    gaussian_transmission,
)
from orsia_instrument.instruments import DetectorCalibration, FixedFilterImager
from orsia_instrument.simulation.readout import ReadoutParameters

epoch = datetime(2026, 1, 1, tzinfo=UTC)
interval = TimeInterval(epoch, 0, 0.01)
profile = gaussian_transmission(centre_nm=1650, fwhm_nm=4, peak=0.9)
objective = SpectralCurve(
    np.array([1640, 1660], dtype=np.float64),
    np.array([0.8, 0.8], dtype=np.float64),
)
electronics = ReadoutParameters(
    gain_e_per_dn=2,
    offset_dn=10,
    dark_rate_e_s=0,
    read_noise_e_rms=3,
    full_well_e=20_000,
)
detector = Detector("chip", (1, 1), (10e-6, 10e-6), quantum_efficiency=0.5, readout=electronics)
instrument = FixedFilterImager(
    configuration="single-pixel",
    entrance=EntranceOptics(focal_length_m=0.1, pupil_area_m2=1e-4, transmission=objective),
    fpa=FocalPlaneArray.single(detector, adc_max_dn=16_383),
    filter=OpticalFilter(profile, band_id="1650"),
    optical_psf=IdealPointImage(),
    detector_calibration=DetectorCalibration(gain_e_per_dn=2, offset_dn=10, dark_rate_e_s=0),
)
```

To [plan the scan](#plan-a-scan), mount the instrument on a [platform](../orsia-geometry/README.md#choose-platform-pointing). The pose gives the pupil position in metres and the rotation from the [common optical axes](../orsia-foundations/README.md#optical-axes-and-pupil-pose) to the International Terrestrial Reference Frame (ITRF). Here the pupil starts 500 km above the equator and moves south at 5,000 m/s. The rotation columns point east, south and down at the start of the scan.

```python
from orsia_geometry.frames import CartesianStates
from orsia_geometry.geolocation.pose import OpticalMount, Platform


def trajectory(times_s):
    zeros = np.zeros_like(times_s)
    position = np.column_stack((zeros + 6878137, zeros, -5000 * times_s))
    velocity = np.column_stack((zeros, zeros, zeros - 5000))
    return CartesianStates(epoch, "ITRF", times_s, position, velocity)


def attitude(times_s):
    rotation = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
    return np.broadcast_to(rotation, (len(times_s), 3, 3))


platform = Platform(trajectory, validity=interval, frame="ITRF", attitude=attitude)
mount = OpticalMount(np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
mounted = instrument.mount_on(platform, mount=mount)
plan = mounted.plan_acquisition(along_track_gsd_m=50.0)
```

The central sight travels one 50 m step in 10 ms. The resulting `AcquisitionPlan` schedules one read at 0.01 s after the UTC epoch. Planning uses nominal motion and excludes any separate platform jitter. Keep `plan` for L1A processing even if you later revise the trajectory.

### Obtain L0

**From a simulation.** Supply the scene radiance at the entrance pupil. The mounted instrument uses the realized trajectory and attitude. Here the spectral radiance is 0.02 W m⁻² sr⁻¹ nm⁻¹ at every wavelength in the band.

```python
class UniformScene:
    def spectrum(self, ray, t_s, lambda_nm):
        return np.full_like(lambda_nm, 0.02)


scene = UniformScene()
l0 = mounted.simulate_l0(scene, plan)
assert l0.reads.received[0] and l0.reads.flags[0] == 0
print(l0.reads.dn)  # [1283]
```

By default, `simulate_l0` uses the mean charge without random draws. It still applies the full-well limit, rounds to integer DN and clips to the converter range. To [simulate noise](#variation-in-raw-pixel-values), select photon shot noise, dark shot noise, or independent or correlated read noise with [`AcquisitionNoise`](src/orsia_instrument/simulation/readout.py). Pass the selection as `noise` and a NumPy random generator as `rng` to `simulate_l0`.

For [pointing jitter](../orsia-geometry/reference.md#platform-jitter), sample one history before mounting the instruments and pass it as `jitter` to `Platform`. Each instrument evaluates the same motion at its own exposure times. Changing `time_samples_per_exposure` changes the integration rule while preserving the motion.

For optical background, set `instrument.thermal_model` and pass `temperatures` to `simulate_l0` for each acquisition. When using `ImagerThermalModel`, the simulation uses the current instrument’s camera. `instrument.straylight` adds mean photoelectrons before `instrument.optical_coupling` redistributes the increments. `FocalPlaneArray.electronic_coupling` acts on the accumulated charge after well saturation and read noise, before conversion to DN. Each coupling receives the full schedule and a `float64` vector in read order and returns a vector on the same axis.

**From recorded telemetry.** If your decoder already returns `L0`, go directly to [L1A](#create-l1a). Otherwise, wrap the decoded [detector reads](src/orsia_instrument/acquisition/reads.py) and optical states as shown below.

<details>
<summary>Construct L0 from the same 1283 DN read instead of simulating it</summary>

```python
from orsia_instrument.acquisition.reads import DetectorReads
from orsia_instrument.products import L0

reads = DetectorReads(
    timing=plan.resolve(),
    dn=np.array([1283], dtype=np.uint32),
    received=np.array([True]),
    flags=np.array([0], dtype=np.uint32),
)
l0 = L0(
    reads=reads,
    configuration="single-pixel",
    states=(("1650", None, None),),
    through_s=0.01,
)
```

Here the decoded counters, pixel addresses and timing match `plan.resolve()` exactly. For flight data, preserve the decoded schedule so that `to_l1a` can check it against the command.

Use the flight configuration identifier and one `(band, port, opd_m)` tuple per read. The last two fields identify the interferometer port and optical path difference in metres. Both are `None` for this filter. Use `None` for the whole tuple if the state is unknown. Set `through_s` to the elapsed time covered by the acquisition, in seconds since the read epoch.

</details>

A missing read has `received=False`. A received zero DN is a measurement. For an onboard sum, `l0.sums` lists the read IDs in each group. Only the first ID carries the rounded count, and `l0.scale` gives DN per count.

### Create L1A

Pass the raw product and the original plan to the instrument. The processor matches read IDs to the command and checks the pixel addresses and timing. An unexpected ID or a mismatch in address, timing or configuration raises `ValueError`.

```python
l1a = instrument.to_l1a(l0, plan)
sample = l1a.samples[0]
assert sample.valid, sample.status
print(sample.signal, l1a.unit)  # 2546.0 e-
```

The detector offset is 10 DN and the gain is 2 electrons per DN. With no dark current or optical background, the corrected charge is **(1283 − 10) × 2 = 2546 electrons**. A lost read, saturation or an unknown optical state can make a sample unusable. In that case `sample.signal` is `NaN` and `sample.status` gives the reason.

For repeated reads between resets, the processor subtracts the previous charge from the current charge to recover each increment. It subtracts dark charge and optical background. A matched dark reference replaces the modelled dark correction. For modulated measurements, the processor divides corrected charge by the effective open time in seconds times the relative sensitivity. The resulting L1A signal is a photocurrent in electrons per second.

L1A retains the timing, viewing directions, optical states and reference roles. You can now form L1B without the DN, the simulated scene or the physical trajectory.

### Create L1B

For this imager the processor divides the corrected charge by the sensitivity of the pixel. By default, it calculates that sensitivity as the charge a flat spectrum of unit spectral radiance would produce in the same exposure.

```python
l1b = mounted.to_l1b(l1a)
measurement = l1b.measurements[0]
component = measurement.components[0]
assert component.valid, component.status
print(component.label, round(component.value, 8), l1b.unit)
# 1650 0.01999662 W m^-2 sr^-1 nm^-1
```

The sensitivity is about 127,321.55 electrons per unit spectral radiance. Dividing 2,546 electrons by this sensitivity gives **0.01999662 W m⁻² sr⁻¹ nm⁻¹**. Rounding to integer DN at L0 accounts for the small difference from the input of 0.02. In the simulation, `instrument.predict(l1b, scene)` gives the unrounded prediction using the optical response and signed weights retained in L1B.

`l1b.values` and `l1b.status` are one-dimensional arrays in measurement order, then component order. Missing components keep their place with a `NaN` value. Use `measurement.complete` when you need every component and sufficient common coverage. `measurement.cycle_closed` only tells you whether `through_s` has reached the last scheduled contribution. You can [select valid components](selection.md#select-level-1b-components) from an incomplete measurement.

`mounted.to_l1b(l1a)` uses the nominal platform motion without the separate jitter history. For reconstructed navigation, supply `navigation=estimated_platform` at the same epoch. Use `navigation=mounted.platform` only when the processing model should know the realized motion exactly. All three options retain the instrument mount.

### Reprocess an acquisition

- **From L0:** rerun `to_l1a` with the original plan if you change the detector calibration, sample geometry, optical states or reference assignments. Then regenerate L1B.
- **From L1A:** rerun `to_l1b` if you change navigation or radiometric sensitivity while keeping the channel geometry and states fixed. Keep the same `configuration` identifier. A `swath` requires navigation. When calling `instrument.to_l1b` directly without navigation, native measurements retain instrument-relative directions and predictions use an identity pose at the origin.

Keep the camera, poses and calibration laws fixed while using a product. To study an error in the optical prescription, plan with the nominal instrument and use `dataclasses.replace` to change the filter on a simulation variant. Simulate the original plan with that variant and process the resulting L0 with the nominal instrument. Keep the commanded channel identifiers unchanged. By default, `SpectralResponses` uses the processing instrument’s camera. Supply `SpectralResponses.camera` to use a separate estimate.

### Delivered measurements

All [instruments](src/orsia_instrument/instruments/__init__.py) implement the same [processing methods](src/orsia_instrument/instruments/base.py). The instrument determines which samples contribute to each measurement and what its components represent.

`instrument.plan_acquisition` requires the predicted optical `pose_track` and schedules [frame starts by ground travel](#plan-a-scan). Set `exposure_s` to fix only the integration time. For a fixed cadence, build an `AcquisitionPlan` separately with `regular_frames` and its `frame_period_s` argument.

| Instrument | Acquisition and L1B components | L1B unit |
| --- | --- | --- |
| [`FixedFilterImager`](src/orsia_instrument/instruments/fixed_filter.py) | One uniform `filter`, one radiance per pixel and exposure | W m⁻² sr⁻¹ nm⁻¹ |
| [`MosaicImager`](src/orsia_instrument/instruments/fixed_filter.py) | With `pattern_rc`, retain the native positions of each motif per exposure. With `swath`, register the observations and combine them by band in each cell. | W m⁻² sr⁻¹ nm⁻¹ |
| [`LinearVariableFilterImager`](src/orsia_instrument/instruments/linear_variable_filter.py) | Separate observations at each filter position that passes over a `swath` cell | W m⁻² sr⁻¹ nm⁻¹ |
| [`SlitSpectrometer`](src/orsia_instrument/instruments/slit.py) | One dispersed spectrum per slit row and exposure | W m⁻² sr⁻¹ nm⁻¹ |
| [`FabryPerotImager`](src/orsia_instrument/instruments/fabry_perot.py) | Separate multi-order responses per `swath` cell | W m⁻² sr⁻¹ |
| [`InterferometricImager`](src/orsia_instrument/instruments/opd_imaging.py) | One port or simultaneous sum and signed difference at a fixed optical path difference (OPD) per exposure or at selected OPDs across exposures | W m⁻² sr⁻¹ |
| [`PartiallySampledInterferometer`](src/orsia_instrument/instruments/psi.py) | Successive observations of the same `swath` cell, grouped by band and OPD | W m⁻² sr⁻¹ |
| [`FourierTransformSpectrometer`](src/orsia_instrument/instruments/fourier_transform.py) | Reconstruct a spectrum per field or `swath` cell from a `SteppedOPD` sweep across exposures. | W m⁻² sr⁻¹ (m⁻¹)⁻¹ |
| [`SpatialHeterodyneSpectrometer`](src/orsia_instrument/instruments/spatial_heterodyne.py) | Reconstruct a spectrum per field and exposure from the spatial fringes. | W m⁻² sr⁻¹ (m⁻¹)⁻¹ |

For `MosaicImager`, specify either `pattern_rc` in detector rows and columns or a `Swath`. The scan orders bands by their first appearance on the detector in row-major order. To specify a different cube order, list each band identifier once in `bands`.

For `PartiallySampledInterferometer`, supply one `PSIBand` per detector region in product order. Each band specifies its identifier, filter transmission, pupil fraction, output port and OPD law. For both interferometric imagers, `paths_m` selects the signed OPDs in metres and their order. Discrete laws default to distinct paths in order of first occurrence. For a `LinearOPD` ramp, specify the exact centre-ray paths to retain. Missing targets remain flagged in the product.

**Direct measurements.** To use measured sensitivities instead of the flat-spectrum calculation, set `SpectralResponses.sensitivity` in electrons per unit spectral radiance per increment.

**Mosaic scans.** `planned_coverage` computes the fraction of each target cell covered in all bands. The L1B processor repeats this calculation with reconstructed navigation and admitted samples. It intersects the unions of the projected footprints for each band. `Swath.minimum_coverage` applies to individual components and their common area. The processor divides the sum of charges by the sum of sensitivities, weighting both sums by the fraction of the cell each contribution covers. `l1b.cube` indexes line, cross-track position and component for rectangular swaths with equal component counts.

**Integrated radiance.** Supply `SpectralResponses.scales` in (e⁻ s⁻¹)/(W m⁻² sr⁻¹) by channel band ID. Use a fixed reference maximum over modulation states, with the sum of the two absolute responses for complementary ports. The processor divides photocurrent by this scale before forming the sum and the physical plus port minus the physical minus port. Missing or nonpositive scales invalidate the affected radiances. Use the detector identifier as the scale key for single-band measurements and `PSIBand.band_id` for a multiband interferometer.

**Spectral reconstruction.** `Reconstruction` specifies a piecewise linear density basis, a calibrated resolution and a relative singular-value cutoff. The forward matrix includes the calibrated fringe phase and continuous intensity. The processor weights its rows and the photocurrents by the same window and solves by pseudoinverse. It rejects insufficient rank and spatial heterodyne grids that straddle Littrow. The result assumes a common spectrum over the grouped samples. The basis must cover the transmitted band. Verify the supplied resolution, spectral filtering and alias rejection independently for the optical configuration.

### Joint errors

[`DetectorNoise`](src/orsia_instrument/level1/correction.py) estimates shot and read noise from the received counts and the calibration. Shared charge and reused dark references contribute covariance. Changing the estimator leaves sample values unchanged. Without an estimator the detector errors are unknown.

[`JointErrors`](src/orsia_instrument/errors.py) stores signed bias in signal units and residual covariance in squared units. Use the `errors` callbacks on `DetectorCalibration` and `SpectralResponses` for additional characterized errors in sample and component order, respectively. Give shared standardized perturbations the same source name across both levels. Their signed effects add before forming the covariance. Coordinate effects use keys with the coordinate name, unit and frame. Supply `coordinate_bias` on these support axes. For integrated radiances, `SpectralResponses.scale_errors` accepts the joint errors of the absolute scales in mapping order. For each radiance `B` with scale `K`, the derivative `-B / K` propagates these errors across all components using that scale. Supply other effects of navigation or registration on radiance when known. The fixed-weight propagation alone does not estimate them. `None` denotes an unknown residual covariance and NaN denotes an unknown entry.

Use `JointErrors.select(positions)` to restrict the signal axis to distinct indices in request order. The result preserves coordinate support and the dense or sparse representation of the residual.

## Produce Level 1B frames

Use this separate interface if you need one image stack per fixed-filter band. It processes `FrameTelemetry` directly into frames. For separate L0, L1A and L1B products, use [the instrument methods](#process-an-acquisition).

[`FrameImager`](src/orsia_instrument/imaging/frames.py) in `orsia_instrument.imaging.frames` defines the measurement mode for a single detector with `FixedFilterOptics`. Give each `OpticalFilter` a distinct `band_id`. Reuse the same filter object wherever that band recurs in a mosaic. The filter mounted over a pixel determines both its simulated transmission and its output band.

Configure the camera, exposure duration and optional frame period once. Each frame has one simultaneous reset and one read per selected pixel with the shutter open. By default the mode reads the full detector. A mode with a sparse readout supplies a deterministic `pixels(frame)` rule. `instrument.schedule(interval)` returns the complete read axis for the UTC interval and rejects an empty acquisition.

1. **Obtain telemetry.** For recorded data, decode the acquisition interval, full `DetectorReads` and flight configuration into `FrameTelemetry`. The configuration identifies the `FilterLayout` by block dimensions and band identifiers. Keep lost reads on the schedule with `received=False`. For a simulation, `raw = instrument.simulate(scene, acquisition, rng=rng)` returns the same telemetry. `FrameAcquisition` supplies the acquisition interval and simulated pose. The camera supplies the detector readout parameters.
2. **Supply calibration and navigation.** Bind `RadiometricCalibration` to `raw.reads.timing`. `ReadSensitivity.resolve` defaults to electrons per unit spectral radiance in W m⁻² sr⁻¹ nm⁻¹. Use the estimated pupil poses for navigation.
3. **Process the frames.** `l1b = instrument.to_l1b(raw, calibration, navigation)` verifies the detector addresses, read IDs, timing, shutter windows, filter layout, radiance quantity and units before forming bands. A mismatch raises `ValueError`. The mode [calibrates the DN](#process-detector-measurements) and uses navigation to compute the response and ground centres at the exposure midpoints. The default surface is the WGS84 ellipsoid. Set `surface` for terrain and configure `footprint_sampling` for geometric footprints of the active detector area during each exposure.

Each `band = l1b.bands[band_id]` contains the smallest detector rectangle enclosing that band’s scheduled pixels across the acquisition. Each frame uses that same rectangle. The image stacks the rectangles vertically in `l1b.frame_numbers` order. A scheduled pixel contributes its own radiance with unit weight. A lost read keeps its time and position with status `MISSING_READ`. Unscheduled cells and other filters inside the rectangle have status `UNPLACED`. Both kinds of gaps contain `NaN`. The mode preserves separate exposures because adjacent frames can cover different ground.

`band.placement.grid` holds WGS84 centres in degrees. A missing ground intersection leaves a pair of `NaN` coordinates without changing radiometric admission. `band.placement.footprints` holds the optional contours. `l1b.native`, `l1b.read_band_ids`, `l1b.centers` and `l1b.footprints` follow the complete read axis. For each admitted cell, `band.read_projection` identifies its source and coefficient. The response, signed bias and available covariance follow the same placement. For [component selection](selection.md#select-level-1b-components), use the separate `L1B` product.

## Compare instrument designs

### Absorption contrast by filter

The [instrument notebook](../../notebooks/era5_hitran_instrument_responses.ipynb) compares a wide filter with a mosaic of eight narrow filters. Both cameras observe the same spectrum for about 3.51 ms. The notebook repeats the calculation after adding a synthetic absorption feature that reduces the radiance by 70% at 1649 nm.

The table compares the mean electron counts for the wide filter and the mosaic band with the strongest contrast. The losses in electrons use the rounded counts.

| Band | Original spectrum | With absorption | Electrons lost | Fraction lost |
| --- | ---: | ---: | ---: | ---: |
| Wide (1650 nm) | 10,716 | 9,441 | 1,275 | 11.9% |
| Mosaic (1649.375 nm) | 2,027 | 1,198 | 829 | 40.9% |

The narrow band loses about 41% of its signal. The wide filter also passes light at wavelengths where the absorption is weak, so the loss amounts to only 12%. Yet the wide filter collects so much more light that it loses more electrons.

To decide which loss is easier to measure, imagine taking two independent exposures with each camera, one per spectrum, and subtracting the counts. How much would that difference vary if you repeated the experiment?

Suppose the only sources of noise are photon noise and read noise of 3 electrons RMS per exposure. For the wide filter, the loss is about 9 times the standard deviation of the difference. For the mosaic band, it is about 15 times. **The absorption stands out more clearly in the narrow band.** Collecting fewer photons reduces the fluctuations in the electron count enough to offset the smaller loss.

<details>
<summary>Estimate the noise from the mean counts in the table</summary>

The [readout model](src/orsia_instrument/simulation/readout.py) draws the number of photoelectrons from a Poisson distribution, so its variance equals the mean count. Each read adds independent noise with a standard deviation of 3 electrons. This estimate neglects dark current, optical background, saturation and digitisation.

Both exposures contribute noise. Their variances add when we subtract the counts, so the standard deviation of the difference is `sqrt(original + with_absorption + 2 * 3²)` electrons. Dividing the loss by that standard deviation gives `1275 / 142 ≈ 9` for the wide filter and `829 / 57 ≈ 15` for the mosaic band.

</details>

The choice can change with the detector. If both cameras have the same high read noise and it dominates photon noise, the two differences have nearly the same spread. The larger loss in the wide filter then becomes an advantage.

### Check the response of one pixel

Reuse the [single-pixel instrument](#configure-the-instrument-and-plan-the-exposure) and [simulated scene](#obtain-l0) to check the optical response before digitisation. The Gaussian filter has a full width at half maximum of 4 nm. Its response should fall to half its peak 2 nm on either side of 1650 nm.

For an on-axis ray, the entire point image falls on the pixel. At the centre wavelength, the objective transmits 80% of the light and the filter transmits 90%. The detector converts half the photons that reach it into signal electrons on average. Multiplying the pupil area by these three factors gives an effective area of `1e-4 * 0.8 * 0.9 * 0.5 = 3.6e-5` m².

```python
from orsia_instrument import optical_response

camera = instrument.camera
area = optical_response(
    camera,
    epoch=epoch,
    directions_i=np.array([[0, 0, 1]], dtype=np.float64),
    times_s=np.array([0], dtype=np.float64),
    wavelength_nm=np.array([1648, 1650, 1652], dtype=np.float64),
)
print(area[0, 0, 0])  # [1.8e-05 3.6e-05 1.8e-05]
```

`area[0, 0, 0]` selects the first row, column and ray. The three remaining values give the effective area in m² at 1648, 1650 and 1652 nm. Both outer values are half the central one, as expected.

<a name="exposure-integration"></a>

### Mean photoelectron count

Now expose the pixel for 10 ms. The camera scans a uniform scene with a spectral radiance of 0.02 W m⁻² sr⁻¹ nm⁻¹ at the entrance pupil. The shutter stays open until the detector reads the pixel.

```python
acquisition = mounted.acquisition(plan.resolve(), time_samples_per_exposure=1)
mean = acquisition.charge(scene)
print(mean.electrons, mean.valid)
```

The pixel collects about **2,546 signal electrons on average**. To predict the charge, `acquisition.charge(scene)` integrates over the whole passband, all contributing directions and the time the shutter is open. It converts the incident energy to photons at each wavelength and weights their contribution by the effective area and shutter transmission.

A gap in the input spectrum where the pixel responds makes the prediction unavailable. Check `mean.valid` before using `mean.electrons`. For a missing prediction, `mean.status` tells you why.

<a name="simulate-an-l0-acquisition-by-read"></a>

### Variation in raw pixel values

At 2 electrons per digital number (DN) and an offset of 10 DN, the mean signal corresponds to about 1,283 DN. For one exposure, the photon noise and read noise give a standard deviation of `sqrt(2546 + 3²) / 2`, or about 25 DN before rounding. We can check that estimate by simulating the same exposure 100 times.

```python
rng = np.random.default_rng(42)
samples = [acquisition.simulate_reads(scene, rng) for _ in range(100)]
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
from orsia_instrument.acquisition.reads import DetectorReads, ReadSensitivity
from orsia_instrument.level1.calibration import RadiometricCalibration, calibrate

epoch = datetime(2026, 1, 1, tzinfo=UTC)
detector = Detector("chip", (1, 3), (10e-6, 10e-6), quantum_efficiency=0.8)
frames = regular_frames(detector, start_s=0, stop_s=0.01, exposure_duration_s=0.01)
timing = AcquisitionPlan(epoch=epoch, detector=frames).resolve()
sensitivity = ReadSensitivity.resolve(
    timing,
    10_000,
    validity=TimeInterval(epoch, 0, 1),
    convention="flat spectrum per nm",
)
calibration = RadiometricCalibration(sensitivity, gain_e_per_dn=2, offset_dn=10, dark_rate_e_s=0)
```

</details>

```python
raw = DetectorReads(
    timing,
    dn=np.array([110, 0, 10], dtype=np.uint32),
    received=np.array([True, False, True]),
    flags=np.zeros(3, dtype=np.uint32),
)
reads = calibrate(raw, calibration)
print(reads.values)  # [0.02  nan 0.  ]
print(reads.valid)  # [ True False  True]
```

The two zeros occur at different stages. The zero in `raw.dn[1]` holds the place of a missing read, so calibration leaves `reads.values[1]` at `NaN`. For the last pixel, subtracting the offset from the measured 10 DN gives **a valid zero** in `reads.values[2]`.

For the first pixel, subtracting the 10 DN offset and multiplying by 2 electrons per DN gives 200 signal electrons. The sensitivity is 10,000 electrons per radiance unit, so the radiance is `200 / 10000 = 0.02` W m⁻² sr⁻¹ nm⁻¹. With a flat reference spectrum per nm, this is the constant spectral radiance that would produce the same signal through the band.

When dark current or warm optics also contribute charge, [calibration](src/orsia_instrument/level1/calibration.py) subtracts their estimated contributions before dividing by sensitivity:

```text
signal_e = (dn - offset_dn) * gain_e_per_dn - dark_charge_e - optical_background_e
radiance = signal_e / sensitivity_e_per_radiance_unit
```

A read can arrive and still be unusable. The detector might have saturated, for instance, or the shutter might have stayed closed. **Select radiances with `reads.valid`**. For an excluded read, `reads.status` gives the reason.

### Geolocate detector coordinates

If you removed the gap and paired the two remaining radiances with the first two positions in the schedule, you would put the zero in the wrong place. Each position identifies a detector, row, column and set of exposure times. To find the ground location, you also need the camera’s viewing direction and pose at the time of observation.

Use `camera.mount_on(platform, mount=mount)` to obtain a `MountedCamera`, or `instrument.mount_on(platform, mount=mount)` for a `MountedInstrument` that also plans scans and processes products. Both support the following operations:

- `mounted.acquisition(timing, time_samples_per_exposure=...)` configures optical prediction for a resolved read schedule using the realized pose.
- `mounted.detector_to_ground(pixels_rc, times_s, surface=...)` locates continuous `(row, column)` coordinates using that same pose. For processing, supply `navigation=estimated_platform` to use the reconstructed motion instead. Check the [status of each ray](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time).
- `mounted.stare_at(site_itrf_m, pixel_rc=...)` returns a new assembly that points the chosen ray at a fixed site before jitter. Mount other instruments on the returned platform to share this pointing command.

The last two operations use `detector_projection(camera)` to map a detector row and column to a viewing direction. If the focal plane has several detectors, you must specify `detector_id`.

For a `FilterBasedImager`, omit `wavelength_nm`. For `SlitOptics`, dispersion shifts the image along the detector, so supply a finite, positive vacuum wavelength in nm as `wavelength_nm`. For other models, including `TwoBeamOptics` and `MultiChannelOptics`, `detector_projection` raises `TypeError` because no built-in projection is available.

For a separate pose model, pass the projection as `detector` to `detector_to_ground` in [Orsia Geometry](../orsia-geometry/reference.md#geolocation-at-a-known-exposure-time). Geometry uses the pose to trace the ray to the surface.

That point locates the nominal ray at one instant. During a scan, the camera moves while the shutter is open, and each pixel receives light from a range of directions. To see whether two bands observed the same area, compare their [ground footprints](selection.md#check-coverage-of-a-ground-line).

The [frame mode](#produce-level-1b-frames) places the radiance and geometry together and retains the validity mask.

## Point a pixel at a site

**Example: hold a site on an off-centre pixel during an exposure.** Run the [trajectory and pointing blocks](../orsia-geometry/README.md#build-a-platform-trajectory) through **Choose platform pointing** first. They supply `np`, `validity`, a nadir `platform` and `OpticalMount`. For this camera, replace the aligned mount with a tilted mount whose pupil is 1 m from the platform origin. Pointing platform +Z at the site would ignore both the mount and the pixel direction.

```python
from orsia_foundations import SpectralCurve
from orsia_instrument import (
    Detector, EntranceOptics, FixedFilterOptics, FocalPlaneArray, GenericCamera,
    IdealPointImage, OpticalFilter,
)

mount = OpticalMount(
    offset_p_m=np.array([1, 0, 0], dtype=np.float64),
    optical_to_platform=np.array(
        [[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]], dtype=np.float64,
    ),
)
detector = Detector("chip", (3, 3), (10e-6, 10e-6), quantum_efficiency=0.5)
band = SpectralCurve(np.array([500, 510], dtype=np.float64), np.ones(2, dtype=np.float64))
camera = GenericCamera(
    EntranceOptics(focal_length_m=0.1, pupil_area_m2=1e-4, transmission=band),
    FixedFilterOptics(OpticalFilter(1.0), IdealPointImage()),
    FocalPlaneArray.single(detector),
)
mounted = camera.mount_on(platform, mount=mount)
```

Choose row 0, column 2, with `(0, 0)` at the first pixel centre. The site lies near the ground track at 5 s. Convert WGS84 latitude and longitude in radians and ellipsoidal height in metres to an ITRF position. `stare_at` returns a new mounted camera, `tracking`. The original `platform` still follows nadir. `tracking.platform` points the selected pixel at the site.

```python
from orsia_geometry.earth.geodetic import to_geocentric
from orsia_geometry.geolocation.status import GeolocationStatus

site = to_geocentric(np.deg2rad(37.226), np.deg2rad(-53.897), np.float64(0))
tracking = mounted.stare_at(site, pixel_rc=(0, 2))
exposure_s = np.array([4.9995, 5, 5.0005], dtype=np.float64)
pixels_rc = np.array([[0, 2], [0, 2], [0, 2]], dtype=np.float64)
hit = tracking.detector_to_ground(pixels_rc, exposure_s, surface="ellipsoid")
assert np.all(hit.status == GeolocationStatus.OK)
error_m = np.linalg.norm(to_geocentric(*hit.ground_llh.T) - site, axis=1)
print(error_m)
```

`error_m` measures the distance to the site at the start, midpoint and end of the 1 ms exposure. Geometry traces the ray from the pupil to the first surface contact. Check the status before using `ground_llh`: `OUT_OF_FIELD` marks an unsupported detector coordinate, `MISS` means the ray misses the surface and `INDETERMINATE` means Geometry could not resolve the contact. An `OK` contact can still be in front of the intended site.

### Share platform jitter between instruments

Draw one [jitter history](../orsia-geometry/reference.md#platform-jitter) and create `flight` by adding it to a copy of `tracking.platform`. **Mount both cameras on `flight`** to share the pointing command and the jitter. Give each camera its own `OpticalMount`.

The rotation errors have a standard deviation of 1 microradian per axis at each point on the jitter grid. Each camera interpolates the same history at its own exposure times. A finer integration step adds no random draws.

```python
from dataclasses import replace
from orsia_geometry.geolocation.jitter import GaussianJitter

model = GaussianJitter(sigma_rad=(1e-6, 1e-6, 1e-6), max_step_s=0.0001)
jitter = model.sample(validity, np.random.default_rng(42))
flight = replace(tracking.platform, jitter=jitter)

imager = camera.mount_on(flight, mount=mount)
second_mount = replace(mount, offset_p_m=np.zeros(3, dtype=np.float64))
second_imager = camera.mount_on(flight, mount=second_mount)

actual = imager.detector_to_ground(pixels_rc, exposure_s, surface="ellipsoid")
second = second_imager.detector_to_ground(pixels_rc, exposure_s, surface="ellipsoid")
assert np.all(actual.status == GeolocationStatus.OK)
assert np.all(second.status == GeolocationStatus.OK)
offset_m = to_geocentric(*second.ground_llh.T) - to_geocentric(*actual.ground_llh.T)
print(np.linalg.norm(offset_m, axis=1))
```

The pointing command holds the site on pixel `(0, 2)` of `imager` before jitter. Both cameras have the same tilt and undergo the same rotation at any given instant. Their pupils are 1 m apart along the platform X axis. With this tilt, the two rays from pixel `(0, 2)` hit the ground about 0.80 m apart at each of the three times.

### Compare actual and estimated ground positions

For `imager` alone, compare two navigation choices. By default, `detector_to_ground` uses the motion of `flight`, including jitter (`actual` above). Passing `navigation=tracking.platform` keeps the same mount but uses only the commanded attitude (`estimated`).

```python
estimated = imager.detector_to_ground(
    pixels_rc, exposure_s, surface="ellipsoid", navigation=tracking.platform,
)
assert np.all(estimated.status == GeolocationStatus.OK)
delta_m = to_geocentric(*actual.ground_llh.T) - to_geocentric(*estimated.ground_llh.T)
print(np.linalg.norm(delta_m, axis=1))
```

The distances between `actual` and `estimated` are approximately 0.30, 0.44 and 0.75 m at the start, midpoint and end of the exposure. These offsets measure the effect of jitter on `imager` alone.

By default, [Level 1B processing](#create-l1b) excludes the added platform jitter and uses the same navigation as `estimated` in this example. To use recorded attitude, pass `Platform(trajectory, attitude=attitude_at)` as `navigation`. Both platforms must use the same epoch.

For optical prediction, [configure the acquisition](#geolocate-detector-coordinates) on `imager`. If you already have optical directions, use `imager.pose` in the [ray tracing example](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time).

## Reference

### Import instrument modules

Import camera components and common scheduling types from `orsia_instrument`. Import `Instrument` and the [configured instruments](#delivered-measurements) from `orsia_instrument.instruments`. For individual operations, use the module paths below relative to `orsia_instrument`.

| Task | Modules |
| --- | --- |
| Mount a camera or a configured instrument | `camera.mounted`, `instruments.base` |
| Predict measurements and compare commands | `acquisition.forecast`, `acquisition.assessment`, `acquisition.search`, `acquisition.orbit` |
| Plan a scan and interpret detector reads | `acquisition.planning`, `acquisition.scheduling`, `acquisition.reads`, `acquisition.spectra` |
| Predict charge and response or simulate raw counts | `simulation.prediction`, `simulation.thermal`, `simulation.readout` |
| Correct and calibrate detector data | `level1.correction`, `level1.calibration` |
| Acquire frames and assemble bands | `imaging.frames`, `imaging.placement`, `imaging.bands` |
| Work with products, responses, errors and component selections | `products`, `measure`, `errors`, `selection` |

### Choose a spectral model

For optical calculations alone, `GenericCamera` combines the entrance optics, an optical model and a focal plane array. Import these components from `orsia_instrument`, except for `SpatialHeterodyneOptics` from `orsia_instrument.optics.spatial_heterodyne`. Choose the model according to what changes the spectrum that reaches a pixel. `FixedFilterOptics`, `LinearVariableFilterOptics` and `FabryPerotOptics` all derive from `FilterBasedImager`.

| Optical configuration | Model | Effect on the measurement |
| --- | --- | --- |
| One filter for the whole image | [`FixedFilterOptics`](src/orsia_instrument/optics/fixed_filter.py) with `OpticalFilter` | Each pixel sees the same passband. |
| Different passbands in blocks of pixels | `FixedFilterOptics` with [`FilterMosaic`](src/orsia_instrument/filters/mosaic.py) | Each receiving pixel applies its own block’s filter, even when a blurred spot spans several blocks. |
| A passband that shifts along a row or column | [`LinearVariableFilterOptics`](src/orsia_instrument/optics/linear_variable_filter.py) | The position of the spot within a pixel affects the wavelengths it transmits. |
| Resonances that shift with incidence angle | [`FabryPerotOptics`](src/orsia_instrument/optics/fabry_perot.py) | A collimated ray passes through an etalon and an order-sorting filter. Several orders can contribute to one pixel. |
| A dispersed slit image | [`SlitOptics`](src/orsia_instrument/optics/slit.py) | Wavelength and position across the slit both affect the detector column. |
| A fringe sampled across detector columns | [`SpatialHeterodyneOptics`](src/orsia_instrument/optics/spatial_heterodyne.py) | All columns in a row of one output see the same angular field. Each pixel averages a different part of the fringe. |
| One or two complementary images | [`TwoBeamOptics`](src/orsia_instrument/optics/two_beam.py) | Optical path difference controls the fraction of light in each output. |
| Several optical paths observed simultaneously or in sequence | [`MultiChannelOptics`](src/orsia_instrument/optics/multi_channel.py) | Channels share the pupil and occupy separate detector regions. Each channel can have its own modulation. |

The [camera interface](src/orsia_instrument/camera/model.py) describes the response arrays and detector selection. When configuring the [detector layout](src/orsia_instrument/camera/components.py), distinguish the pixel pitch from the active area. Light that falls in a gap is already lost. Including that loss in the point spread function or quantum efficiency would count it twice.

For a custom model, [`OpticalInstrument`](src/orsia_instrument/optics/model.py) defines how to declare the directions and wavelengths that can contribute and the fraction of photons that reach the active area before conversion. Missing optical characterisation must remain distinguishable from zero transmission.

<a name="native-read-axis"></a>

### Plan an acquisition

A reset starts a new accumulation of charge. A shutter opening determines when scene light can contribute. A read samples the accumulated charge. If you read the same pixel twice without a reset, the second read includes the earlier charge even if the first measurement never arrived.

[Scheduling](src/orsia_instrument/acquisition/scheduling.py) covers regular frames, staggered rows, repeated reads and shutter windows. `regular_frames` schedules one read per selected pixel at the end of each complete exposure. `AcquisitionPlan.resolve()` matches those intervals to the shutter openings. For a moving camera, you can also [plan a scan](#plan-a-scan) from the pose and desired ground sampling distances.

### Plan a scan

`instrument.plan_acquisition` delegates ground-step scans to [`plan_scan`](src/orsia_instrument/acquisition/planning.py). Automatic selection of the central ray requires one detector with `FilterBasedImager` or `SlitOptics`. For other cameras, supply an optical unit `reference_ray` and a positive `along_track_gsd_m` to `plan_scan` or `AcquisitionMode`. Supply a smooth predicted optical `pose_track` in ITRF, including any mirror rotation. The scan spans `pose_track.validity` unless you supply a shorter `scan_interval` at the same UTC epoch.

**Ground travel.** The planner follows the explicit ray or the central ray of the placed detector or slit. It calls [Geometry’s `ground_travel_clock`](../orsia-geometry/README.md#measure-ground-travel) once to convert cumulative distances into times on WGS84. The clock includes resolved reversals and excludes terrain relief. An invalid interval, unresolved motion or a required ray that misses the ellipsoid raises `ValueError`.

**Frame starts.** The first exposure starts at the beginning of the interval. Each subsequent frame starts when the reference sight has travelled one step from the previous start. Set `along_track_gsd_m` to prescribe a positive step in metres. Otherwise the planner selects two rays half a transverse pitch on either side of the centre. At each start it calls `projected_separation_m` to obtain the current step. The planner adds this step to the cumulative distance and asks the clock for the next start. The transverse pitch is one detector column for a filter imager or one detector row divided by the absolute along-slit magnification for a slit spectrometer.

**Exposure ends.** By default, integration ends after the sight travels the step minus `along_track_gap_m`. The gap defaults to zero and must be smaller than each step and nonnegative. With `exposure_s` set, the planner uses that duration in seconds. A nonzero gap or an overlap with the next start raises `ValueError`. A complete exposure can fit even when the next start falls outside the interval.

The returned `AcquisitionPlan` contains one read per selected pixel at the end of each complete exposure, with the shutter open. `pixels` follows `regular_frames` and defaults to the full detector. If no exposure fits, the plan contains no reads. `plan.resolve()` gives the schedule. Pass the same plan and the realized optical pose to `simulate_l0` to evaluate pointing errors without changing the commanded times.

### Predict an observation

Use `MountedInstrument.predict_acquisition(mode=..., interval=..., initial_platform_state=...)` for all nine instrument classes. The prediction retains the command, nominal optical states and platform check. You can query geometric support without computing the product response.

1. Define `AcquisitionMode` in `orsia_instrument.acquisition.forecast`. Its positive `sequence` fixes the original frame index and distance origin. Specify `period_s` with `0 < exposure_s <= period_s`, use the [ground trigger](#plan-a-scan) by omitting the period, or supply an explicit `DetectorSchedule` as `schedule`. Generated frames use the mode's `pixels` and `shutter`, defaulting to all pixels and a continuously open shutter. Pixel callbacks must be deterministic by frame index.
2. Supply `interval` within `sequence`, both in elapsed SI seconds at the platform UTC epoch. Prediction schedules the full sequence without jitter. It keeps cycles from reset end through collection stop inside the closed interval, including reads after collection stops. The filtered `plan` retains the shutter, read identifiers and original order. Invalid timing, epoch or support raises `ValueError`.
3. Inspect `platform_check` separately from the measurements. Without [motion evidence](../orsia-geometry/README.md#verify-platform-motion), the check stays `unverified` unless a violation is established. Pass the retained `plan` to `simulate_l0` on the realized platform to replay the same command.

Generated frames apply the same pixel selection to each detector in placement order. The read ID is the original frame number times the total pixel count, plus the number of pixels in preceding placements, plus the row-major offset within the detector. For different pixel selections or timing by detector, use an explicit schedule. Native measurement elements on a multi-detector FPA start with the zero-based placement index.

The following methods accept an optional `through_s` (finite inclusive read cutoff in elapsed seconds), `dem` (terrain for projection, default zero-height WGS84) and `realized` platform. Replaying a different motion preserves the nominal check, original read IDs and schedule. Omit the cutoff to use every read.

- **Point visibility.** `visibility(point)` accepts `orsia_geometry.geolocation.target.GroundPoint(lat_deg, lon_deg)`. For each scene increment, the method samples each open interval at Gauss-Legendre nodes, subdividing at optical time knots. The point must be visible from the pupil and inside at least one [angular rectangle](../orsia-geometry/README.md#find-a-detector-coordinate-or-crossing-time) at a sample. Several reads can share the same field. Geometric inclusion does not establish a nonzero response.
- **Native coverage.** `coverage(grid=..., cells=..., sampling=...)` uses a projected metric `RasterGrid`, a tuple of distinct zero-based `(row, column)` addresses and a `FootprintDiscretization`. It projects each angular rectangle separately, then clips the union to each cell. `fractions` gives the area of the union of available reads divided by the cell area in row-major cell order. An unknown source that could increase this fraction gives `None`. The study grid leaves the instrument and its product unchanged.
- **Measurement support.** `assess(target, rules=...)` applies the instrument's L1B formation and [selection](selection.md#predict-performance-before-acquisition) rules. Omit `target` for the whole product. Supply a tuple of cell addresses for a `Swath` product, or a point for any instrument. For a point, native products retain their cycles and views. A swath groups point hits with unit spatial weights, without an area threshold. Point fractions are `None`. For registered cells, the method applies the inclusive `Swath.minimum_coverage` to individual components and their common area. Reconstruction requires common support across the modulation states.

`visibility` and `coverage` return `ReadGeometry` with contributing `read_ids`. Both `ReadGeometry` and `Assessment` retain scene increments in `contributions`, including pending reads. The useful windows start after the previous read in the reset cycle, including dark or reference predecessors. `Channel.fields` retains separate rectangles; `Channel.field` gives their envelope. `resolve()` keeps cumulative windows for simulation.

`Assessment.measurements` gives component labels, availability, contributing read IDs and cycle closure before selection. The calculation assumes nominal telemetry, applies onboard grouping and checks calibration with the instrument response. Both spectral reconstructions use the L1B rank threshold. Predicted availability excludes later telemetry losses, saturation and noise. Incompatible calibration, reference counters or onboard groups raise `ValueError` during assessment. Native geometry remains available independently. An empty plan gives no measurements and an `empty_request` rejection.

### Compare observations and plan an orbit

Pass the same request object to `find_observations` as its second argument and to `OrbitPlanner.plan_orbit` as a value in the `requests` mapping. Import the following requests and `SpeedProfile` from `orsia_instrument.acquisition.objectives`:

| Request | Admission test |
| --- | --- |
| `VisibilityRequest` | At least one sampled hit on `point`. |
| `CoverageRequest` | The union fraction reaches `minimum_coverage` in every requested cell of the study grid. |
| `MeasurementRequest` | At least one selected complete measurement for the point or each requested product cell. `rules.required` can specify a sufficient subset of labels. `rules.require_complete` still applies. Registered components must meet the common coverage threshold together. |
| `SiteRequest` | A continuous centred scene on the product grid with `rules`, or on the independent grid specified by `coverage`. Only this request applies scene margins and optional speed constraints. |

`orsia_instrument.acquisition.search.find_observations` tests `starts_s` in ascending order and the pointing laws in `Adjustments.platform_pointing` in supplied order. Omission keeps the nominal value. Each distinct finite departure must lie in the closed `Adjustments.start` window. Without a window only the original departure is valid. The mode can prohibit changes with `allow_start` or `allow_pointing`. Invalid changes raise `ValueError`.

The search translates relative commands, skips sequences outside pose support and keeps complete cycles in the passage intersection. Each attempt starts from the same platform state. `solutions` requires verified motion and an admitted objective. `rejected` contains violations. `unverified` includes unresolved geometry and possible point visits between samples. The `report` contains `ReadGeometry` or `Assessment` according to the request.

Use `OrbitPlanner` from `orsia_instrument.acquisition.orbit` with an initial state, orbit end and finite tuple of `ScanCommand` candidates. Each command specifies a mode and optionally a pointing law and a replacement product `grid` for a swath. For scene requests, grid rows follow the straight reference track in projected metres and columns increase to the right.

1. For a scene, combine admitted areas within the scan. [Continuous scenes](../orsia-geometry/README.md#continuous-scenes) must meet the specified `length_m`, or span as many consecutive lines as there are columns. Along-track and across-track margins each default to 10% of the corresponding useful dimension.
2. If the scene requires `slowdown`, also set `tolerance_m_s` on the request. Supply the `speeds` callback to either search to obtain a `SpeedProfile` for the command and slowdown. Geometry calculates simultaneous WGS84 speeds using angular velocity relative to ITRF. The absolute difference between reference ray speed and nadir speed divided by `slowdown` must stay within tolerance from first integration to last, including gaps. A pass requires all extrema or a guaranteed error bound.
3. `OrbitPlan.explored` lists commands by nominal sequence start, then generation order. The planner tests transitions in order of first integration, using the nominal order for ties. It tries omission before inclusion. Inclusion requires a successful platform transition and compatible detector cycles. The platform can move after collection stops, but each pixel must finish its last read before or at its next reset end. The planner checks the return to the nominal law at `stop_s` before ranking. `OrbitPlan.phases` retains the resulting platform laws, including idle intervals.
4. Maximize the number of distinct satisfied identifiers. For each scene request, retain the scene with minimum `abs(along_error_m) / length_m + abs(across_error_m) / width_m`. Other objectives have zero cost. Minimize the sum of costs at equal request count. Keep the first equal result. `SiteReport.read_ids` identifies the supporting reads in `scan.plan.resolve()` order.

This exhaustive subset search suits small candidate sets. `explored` records the tested commands. The result only ranks those commands and the supplied footprint discretization. The planner does not synthesize transitions, search continuous departure times or model moving mirrors.

### Calculate the difference between interferometer ports

For interferometers, `orsia_instrument.acquisition.spectra` supplies lower-level processing operations. The frame mode does not produce interferometer Level 1B products. Specify the ordered arms, phase offsets and physical port roles. `signed_opd_m` is the optical path of the first arm minus that of the second, in metres. For a spatial heterodyne spectrometer, `fringe_position_m` is the signed position from the port centre in grating-plane metres. `littrow_wavenumber_m_inv` is the vacuum Littrow reference in inverse metres. `SpatialHeterodyneOptics.fringe_pixel` gives the centre and width used by the response.

Give `port_difference_weights` explicit pairs of original read positions for the same optical sample. The port roles determine the sign: **positive port minus negative port**, regardless of storage order. Known roles must be complementary and refer to the same ordered arms. A missing or invalid read or an unknown port role leaves the pair without an output row.

The function returns sparse coefficients and the original positions of the retained pairs. Apply the coefficients to the values and Jacobian. Use the same coefficients and pair positions with `compose_response` and `project_errors` from `orsia_instrument.measure` for the predictions, signed bias and joint covariance. If a read occurs in several pairs, its error affects each of those differences.

### Resolve changes during the exposure

For a spatially varying [scene](../orsia-scene/README.md), the acquisition traces rays from the entrance pupil at different times. The pose supplies the pupil position and orientation in the International Terrestrial Reference Frame (ITRF). Use the schedule’s UTC epoch and the pose for the camera’s mount.

A single sample at the centre of a pixel can miss a boundary that crosses the pixel during exposure. Near a boundary, start with the default integrated sampling. Increase the time sampling and refine the angular sampling separately to check how each affects the signal. The [charge prediction interface](src/orsia_instrument/simulation/prediction.py) describes when you can use `sampling="midpoint"` to reduce scene evaluations.

### Compare predicted and measured radiance

The [raw reads and sensitivity](src/orsia_instrument/acquisition/reads.py) must share the same `ReadSchedule` object. Calibration must cover the whole interval from reset to read.

For predictions, `acquisition.read_response(sensitivity).predict(scene)` divides the mean scene charge by the sensitivity for each read. Reuse the measurement schedule and sensitivity, then compare radiances only where both results are valid.

For a simulated calibration, the charge from a unit reference spectrum gives the sensitivity. Recomputing it for each design compares separately calibrated instruments. Keeping the original sensitivity shows how an optical change affects measurements under the original calibration.

### Reuse a spectral response for repeated predictions

When the spectrum is the same along all rays, `acquisition.prepare_spectral_response(grid)` computes the integration weights once. Each read includes all charge since reset, so its spectrum must represent that whole interval. If the spectrum changes during the interval, a `SpectralTimeline` lets you predict charge across those changes.

For spectra that are constant over each accumulation, the [prepared response](src/orsia_instrument/simulation/prediction.py) provides `radiance` and `radiance_jacobian` for a fixed sensitivity. The timeline option predicts charge only. Prepare a new response when the optics, timing, spectral grid or times of spectral changes differ.

### Optical background and calibration errors

Warm optics can contribute electrons even when the scene is dark. The [thermal models](src/orsia_instrument/simulation/thermal.py) calculate this background from component emission or tabulated rates. `simulate_reads` includes it when you supply `thermal_model` and `temperatures`. For correction, set `RadiometricCalibration.thermal_model` and pass the estimated temperatures to `calibrate`.

Subtracting the mean background leaves its shot noise in the measurement. Two reads of the same pixel after the same reset share the background charge accumulated through the earlier read. Their covariance from this source equals that mean charge divided by the product of the two sensitivities. Different pixels or resets share none of this noise.

In the [calibration error model](src/orsia_instrument/level1/calibration.py), `background.radiance_covariance(sensitivity, positions)` gives this contribution in squared radiance units. The positions are the indices of the valid reads you want to compare in the original schedule. Specify each index once, in the order you want for the covariance matrix.
