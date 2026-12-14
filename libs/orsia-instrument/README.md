# Orsia Instrument

Convert decoded detector counts to radiance, or predict the counts a proposed instrument would record. Both workflows use the same read schedule. A read identifies a physical pixel and a time, so you can process repeated visits to one pixel and gaps in the data.

- **With recorded data**, [calibrate the reads](#compute-radiance-by-read) and [geolocate each pixel](#geolocate-detector-coordinates) at the exposure time.
- **With a proposed design**, [calculate the optical response](#assemble-the-camera), [plan exposures](#plan-an-acquisition) and [simulate noisy counts](#simulate-an-l0-acquisition-by-read) for a [scene](../orsia-scene/README.md).

## Compute radiance by read

**Example: distinguish a missing read from a dark signal.** Three pixels share one 10 ms exposure. The electronics add an offset of 10 digital numbers (DN). The gain is 2 electrons per DN. For this synthetic calibration, one unit of spectral radiance produces 10,000 electrons per read. Dark current and optical background are zero.

![Read 0 gives 110 DN, or 200 signal electrons and radiance 0.02. Read 1 is missing. Read 2 equals the offset, so its radiance is a valid zero.](calibration.svg)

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
raw = DetectorReads(
    timing, dn=np.array([110, 0, 10], dtype=np.uint32),
    received=np.array([True, False, True]), flags=np.zeros(3, dtype=np.uint32),
)
sensitivity = ReadSensitivity.resolve(
    timing, 10_000, validity=TimeInterval(epoch, 0, 1),
    quantity="radiance", unit="W m^-2 sr^-1 nm^-1", convention="flat spectrum per nm",
)
calibration = RadiometricCalibration(sensitivity, gain_e_per_dn=2, offset_dn=10, dark_rate_e_s=0)
reads = calibrate(raw, calibration)
print(reads.values)  # [0.02  nan 0.  ]
print(reads.valid)   # [ True False  True]
```

The first value is `(110 - 10) * 2 / 10000 = 0.02` W m⁻² sr⁻¹ nm⁻¹. The zero stored in the second DN slot is a placeholder. Keep `received`, `valid`, `status` and the read positions when [assembling a band](../orsia-observations/README.md#band-placement-resampling-and-selection).

Use the exact `ReadSchedule` instance for the counts and sensitivity. Calibration must cover the entire accumulation interval. For real reads, supply the measured gain and offset, mean dark current and sensitivity in electrons per output unit for your reference spectrum. Calibration subtracts cumulative mean dark and [optical background](#optical-background) charge before dividing by sensitivity.

Set `RadiometricCalibration.thermal_model` and pass the estimated `temperatures` to `calibrate` for optical background correction. The calibration model and temperature type can differ from those used for simulation. Correction removes the estimated mean. It leaves shot noise in the measurement and preserves saturation flags.

### Propagate calibration errors

The optional `error_model(raw, values, valid, background)` receives the same `OpticalBackground` used for correction as its fourth argument. To include its shot noise, add `background.radiance_covariance(sensitivity, positions)` to the other covariance contributions for admitted reads. This fresh float64 matrix follows the requested position order. Two reads of the same pixel and reset share the charge variance accumulated through the earlier read. Divide this shared mean charge by the product of the two sensitivities to obtain the covariance in squared output units. Different pixels or resets contribute zero cross-covariance.

### Compare a prediction with calibrated reads

After [configuring an acquisition](#exposure-integration), use `acquisition.read_response(sensitivity).predict(scene)` to predict the calibrated values. The sensitivity must refer to the exact schedule instance used to configure the acquisition. Prediction uses the sensitivity at read time and can run before DN are available. An optional response attached to `CalibratedReads` must share the exact sensitivity record with calibration. Selecting response outputs preserves all preceding increments in the schedule. An unknown input remains unavailable. A shutter-closed read with a known prefix can have zero signal charge without representing scene radiance.

## Native read axis

`orsia_instrument.scheduling.ReadSchedule` describes every expected read in input order. Each read retains its physical pixel address, optional optical port label, accumulation bounds, collection stop and shutter windows. `collection_stop_s` repeats the end of optical collection for each read of a cycle in elapsed SI seconds. For a manually constructed schedule, omission means that collection continues through the last read in each cycle. The detector ID and local row and column identify the charge accumulator. Reads of the same pixel and reset share their optical history regardless of the presence of a port label. `DetectorReads` keeps missing samples on that axis, distinct from received zero counts. `CalibratedReads` keeps radiometric admission separate from support status and optional response or errors.

## Assemble the camera

**Example: check one pixel at the centre and half-maximum of a filter.** Use a 1 cm² entrance pupil, 80% objective transmission from 1640 to 1660 nm, a Gaussian filter with peak transmission 0.9 and detector quantum efficiency (QE) of 0.5 electrons per photon. The ideal point image falls entirely inside the pixel.

```python
from datetime import UTC, datetime
import numpy as np
from orsia_foundations import SpectralCurve
from orsia_instrument import (
    Detector, EntranceOptics, FixedFilterImager, FocalPlaneArray, GenericCamera,
    IdealPointImage, OpticalFilter, gaussian_transmission, optical_response,
)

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
area = optical_response(
    camera, epoch=datetime(2026, 1, 1, tzinfo=UTC),
    directions_i=np.array([[0, 0, 1]], dtype=np.float64),
    times_s=np.array([0], dtype=np.float64),
    wavelength_nm=np.array([1648, 1650, 1652], dtype=np.float64),
)
print(area[0, 0, 0])  # [1.8e-05 3.6e-05 1.8e-05]
```

At the centre, the electron-weighted effective area is `1e-4 * 0.8 * 0.9 * 0.5 = 3.6e-5` m². A full width at half maximum of 4 nm places both outer samples at half that response. This calculation describes one direction at an instant. To predict electrons, integrate the scene radiance over directions, wavelengths and time.

### Set the detector and optics

Give `GenericCamera` the entrance optics, an optical instrument and the focal plane array (FPA). Specify the detector shape in `(rows, columns)` and `pitch_xy_m` in metres along increasing column and row. For a sensitive rectangle smaller than the pitch, supply `active_size_xy_m`. Use QE for photons incident on that rectangle to avoid counting the fill-factor loss twice.

`FocalPlaneArray.single(detector)` centres the optical axis between the outer pixel centres. Override `optical_axis_rc` for an offset axis. For multiple detectors, give each `DetectorPlacement` a distinct detector ID and the focal-plane position of the centre of pixel `(0, 0)` in metres. Address pixels with `PixelAddress(detector_id, row, col)`.

Use `IdealPointImage` or a pre-detector point spread function (PSF) such as `GaussianPSF`. A measured response that already includes pixel collection would count that effect twice. Light lost in gaps or omitted Gaussian tails is not redistributed.

Import [`SpectralCurve`](../orsia-foundations/README.md#spectral-curves) from `orsia_foundations`. Supply absolute fractions without peak normalisation. The instrument components require scalar and tabulated transmission and QE values to be in `[0, 1]`. A scalar is an explicit constant approximation, including for QE. The application selects the applicable characterisation and checks its validity over the acquisition.

### Set internal optical transmission

For all three filter imagers, `SlitSpectrometer` and `SpatialHeterodyneSpectrometer`, set the optional `internal_transmission` keyword for losses specific to the instrument's internal optics. Use a constant fraction or a piecewise-linear `SpectralCurve` in vacuum nm. The default `1.0` adds no loss. The model multiplies the factor at each wavelength before detector QE and exposure integration. A constant zero gives no photoelectrons and requires no incident spectrum. A curve restricts the model to its tabulated domain and supplies wavelength breakpoints for exposure integration. The model gives zero outside that domain. Those zeros do not establish physical rejection outside the table.

Use the factor only for losses that the other optical calibrations do not already include. For a `TwoBeamInterferometer`, use the existing port-pair `transmission` for internal losses common to both ports. For a `PartiallySampledInterferometer`, set the transmission on each channel's optical model. The channel's `pupil_fraction` describes flux allocation.

Use `gaussian_transmission` or `lorentzian_transmission` for a uniform analytic filter. Both take `centre_nm`, `fwhm_nm` and an absolute `peak`. The profiles have unbounded tails. Define the wavelength range with the other optical and detector calibrations before integrating a scene. For tabulated filters, model zeros outside the tables do not establish physical rejection there.

## Follow the light to the detector

Supply spectral radiance at the entrance pupil, before the objective and filter. Use [Orsia Scene](../orsia-scene/README.md) for a spectrum that varies with direction and time. The instrument applies optical losses, the PSF and the fraction of light each active pixel collects.

For a detector-only bench measurement, spectral irradiance measured at the sensor is already downstream of the optics. The corresponding calculation integrates irradiance over the active rectangle and exposure, and weights each wavelength by `QE(λ) × λ/(h c)`. The camera operators in this package start at the entrance pupil; supplying bench irradiance as incident radiance would use the wrong units and apply the optics again.

### Pointwise optical response

`optical_response` returns electron-weighted effective area in m². It multiplies the pupil area projected along the ray by the fraction reaching the active rectangle and by the detector QE. Supply unit directions in the optical frame, one elapsed time in SI seconds per direction at a UTC epoch, and a shared vector of positive vacuum wavelengths in nm.

The `float64` result uses `(row, column, ray, wavelength)` order. For one pixel, pass `pixel=PixelAddress(...)` to obtain `(ray, wavelength)`. For a multi-detector FPA, use `detector_id` to choose a detector for a full matrix. Directions at or behind the horizon give zero.

### Plan an acquisition

To derive the frame period and exposure duration from a pose track and nominal ground sampling distances, use [Observations `plan_scan`](../orsia-observations/README.md#plan-a-scan).

For simultaneous exposures on one detector, use `regular_frames` from `orsia_instrument`. Supply the `Detector`, `start_s`, `stop_s` and `exposure_duration_s` to obtain a `DetectorSchedule`. Times are elapsed SI seconds from the acquisition epoch. The first reset ends at `start_s`. Each frame starts `frame_period_s` after the previous start. The period defaults to the positive exposure duration and cannot be shorter. Each selected pixel has one read at the end of the exposure. Only complete frames that end at or before `stop_s` contribute reads. If none fit, the schedule is empty.

By default, each frame covers the detector. Pass `pixels` as an iterable of distinct zero-based `(row, column)` pairs or as a function `pixels(frame)` that returns the pairs for each zero-based frame index. The schedule orders reads by frame, row and column. For a detector of shape `(rows, cols)`, the read ID is `(frame * rows + row) * cols + col`. An empty selection skips a frame without changing subsequent times or IDs.

In the [Toulouse scan](../orsia-observations/README.md#check-coverage-of-a-ground-line), `pixels(frame)` selects columns 49 and 50 of row `7 - frame` for ground line A and row `8 - frame` for B whenever the row is in range. The full scan uses 32 reads over nine frames. The selection identifies the intended line for each read. Its footprint determines how much of each line the read actually covers.

For row offsets or multiple reads after one reset, use `DetectorSchedule.from_windows` with detector IDs, row and column ranges and a timing function. Each `CollectionCycle` describes one physical pixel and the ordered `ScheduledRead` samples after a common reset.

Pass the schedule as `detector` and the UTC epoch as `epoch` to `AcquisitionPlan`. Its `resolve()` method intersects the detector collection cycles with global shutter openings to produce a `ReadSchedule`. Closing the shutter shortens light collection without changing the reset or read times. `ShutterSchedule` defaults to permanently open. An empty `(0, 2)` `float64` window array closes it. Each nonempty window can supply a transmission in `(0, 1]`.

### Exposure integration

Use `camera.acquisition(timing, pose, optical_frame=frame, time_samples_per_exposure=n)` to configure a `ReadSchedule` and a pupil pose in the International Terrestrial Reference Frame (ITRF) once. The pose must share the optical frame instance and the schedule's UTC epoch. Choose a positive integer `time_samples_per_exposure` for quadrature on each open segment after splitting at optical time knots and any declared scene breaks. Keep the optical configuration and pose fixed while using the acquisition.

`acquisition.charge(scene)` integrates each physical increment once and sums the increments within each reset cycle. Each increment accounts for the open windows and their transmission, camera response, detector quantum efficiency, solid angle and photon conversion at each wavelength. The result is `orsia_instrument.acquisition.ExpectedCharge`: float64 cumulative mean signal in electrons before dark charge and electronics, with validity and status in native read order. Non-valid reads contain NaN.

The `PupilRadiance` scene receives a dated pupil ray. It supplies either pointwise radiance density per nm or a table with native spectral segments in nm or cm⁻¹. A tabulated field can report `"zero"` for a ray and time. When the optical and QE bands are established, this declaration or an all-zero table covering those bands gives zero contribution without evaluating ray-dependent spectral breakpoints. A table missing part of the required band makes the prediction unavailable. The integrator partitions the union of angular windows and the contributing spectral intervals without bridging gaps in the optical support.

A field can declare fixed time breaks at the schedule epoch. For a discontinuous field such as a [scene raster](../orsia-scene/README.md#native-raster-scenes), set `max_ray_slope_step` to a positive dimensionless limit on sampling intervals in `x/z` and `y/z`. Refine this limit and the time sampling separately. A feature smaller than the sampling interval may go undetected.

### Sample the scene at mid-exposure

Use `acquisition.charge(scene, sampling="midpoint")` when one spectrum can represent the scene across a pixel and throughout its exposure. The default `sampling="integrated"` resolves scene variation across rays and times. Compare the two predictions near spatial boundaries or temporal changes: a single sample can miss part of the signal or an unavailable region.

For each filter imager pixel, midpoint sampling requires one read in its reset cycle, one shutter opening and a valid [pixel centre direction](#geolocate-detector-coordinates). Adjacent windows with equal transmission count as one opening. The acquisition evaluates the scene along the centre ray in ITRF halfway between opening and closing. It applies the spectral weights integrated over the full opening, including shutter transmission, optical time knots and the configured angular quadrature. Scene breaks do not add samples in this mode. Tabulated spectra retain their native segments. For pointwise spectra, the acquisition requests all contributing wavelengths together.

All other cycles use integrated sampling, including every read of a multi-read cycle. This preserves the charge already collected if the scene dims between reads. Pointwise spectra also use integrated sampling when the instrument declares ray-dependent bands or spectral knots. An unavailable midpoint spectrum gives a non-valid read. The pose must cover the entire opening in either mode.

## Simulate an L0 acquisition by read

**Example: compare a mean prediction with a noisy Level 0 (L0) read.** Continue with `camera` and `detector` from [the one-pixel camera example](#assemble-the-camera). The camera looks straight down from a fixed position above the equator. The scene has a constant radiance of 0.02 W m⁻² sr⁻¹ nm⁻¹ throughout a 10 ms exposure.

```python
from orsia_foundations.pose import OpticalFrame
from orsia_foundations.time import TimeInterval
from orsia_instrument import AcquisitionPlan, regular_frames
from orsia_instrument.readout import ReadoutLaw

epoch = datetime(2026, 1, 1, tzinfo=UTC)
frames = regular_frames(detector, start_s=0, stop_s=0.01, exposure_duration_s=0.01)
timing = AcquisitionPlan(epoch=epoch, detector=frames).resolve()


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
acquisition = camera.acquisition(
    timing, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1,
)
scene = UniformScene()
mean = acquisition.charge(scene)
electronics = ReadoutLaw(
    gain_e_per_dn=2, offset_dn=10, dark_rate_e_s=0, read_noise_e_rms=3,
    full_well_e=20_000, adc_max_dn_override=16_383,
)
sample = acquisition.simulate_reads(scene, electronics, np.random.default_rng(42))
print(mean.electrons, sample.dn)
```

The expected signal is about 2546 electrons. With a gain of 2 electrons per DN and an offset of 10 DN, the nominal reading is about 1283 DN. The simulated sample includes photon and read noise. Use `mean.electrons` to compare designs without random scatter. Vary the random draws to study the spread of measured counts.

`orsia_instrument.readout.simulate_reads` draws one Poisson count per physical increment with your random generator. The mean is the sum of scene, optical background and dark charge in electrons. Both simulation entry points accept `thermal_model` and `temperatures` as keywords. An `ImagerThermalModel` must use the same camera instance as the simulation. The result uses the same `DetectorReads` as a decoder. Gain, offset, dark current, read noise and full-well capacity come from `ReadoutLaw`. The analogue-to-digital converter (ADC) limit comes from the `DetectorPlacement` of each scheduled detector. A missing installed limit raises `ValueError` unless `ReadoutLaw(adc_max_dn_override=..., ...)` supplies an explicit common limit for a simulated variant. Dark charge uses the full time since reset, independently of optical openings. Full-well saturation and ADC clipping use separate flags.

Use `acquisition.simulate_reads(scene, electronics, rng)` to reuse the acquisition settings. Pass `sampling="midpoint"` to apply the [same scene sampling rules as for charge](#sample-the-scene-at-mid-exposure) before drawing the counts.

### Reuse a spectral response for repeated predictions

`acquisition.prepare_spectral_response(grid)` returns an `orsia_instrument.acquisition.SpectralReadResponse` for repeated predictions on a `SpectralGrid`. Use it when one tabulated spectrum represents the scene over the complete angular and temporal support of each read, including its preceding increments since reset. Spectra can differ between reads. The camera response can still depend on direction and time.

Supply `float32` or `float64` spectral densities in W m⁻² sr⁻¹ per nm or per cm⁻¹, as declared by the grid. Use `(spectral_point,)` for a common spectrum or `(read, spectral_point)` for one spectrum per read in schedule order. `response.charge(density)` returns the same `ExpectedCharge` type as `acquisition.charge(scene)`. A spectral gap in a contributing band gives `OUTSIDE_MODEL` and `NaN`. A shutter-closed read with no prior signal can have valid zero charge.

Use the same `ReadSensitivity` as for DN calibration when calling `radiance`. For a simulated calibration, apply `charge` to a declared reference spectrum with unit amplitude and use the resulting electrons per unit to construct the sensitivity. `charge_jacobian` and `radiance_jacobian` accept signed density derivatives with shape `(read, spectral_point, parameter)`; the latter holds the sensitivity fixed. When testing changes to filter centre or width, prepare a response for each optical variant on the same grid. Declare whether the perturbation holds filter peak or area fixed and whether it uses independent sensitivities or recalculates the reference for each variant.

For spectra that vary in time but remain uniform across rays, pass a `SpectralTimeline` from `orsia_instrument.acquisition` to `acquisition.prepare_spectral_response(grid, scene=timeline)`. Supply the UTC epoch, an `initial` spectrum and ordered `(time_s, spectrum)` changes. Each spectrum uses the prepared grid. Mark discontinuities explicitly. You can substitute new spectra for `response.charge(timeline)` if the epoch and change times stay fixed. Prepare again if the times change. This mode predicts charge only.

## Geolocate detector coordinates

Pass the `CentralDetectorProjection` returned by `detector_projection` as `detector` to `detector_to_ground` or `ground_to_detector` in [Orsia Geometry](../orsia-geometry/README.md#geolocation-at-a-known-exposure-time). The projection maps continuous `(row, column)` coordinates to optical-frame directions and back. In the optical frame, +z points towards the scene. Geometry uses the supplied exposure times, pose and surface (WGS84 ellipsoid or elevation grid).

For direct use, `pixels_to_directions` returns `OpticalDirections` with `directions_i` and `valid`. `directions_to_pixels` returns `DetectorCoordinates` with `pixels_rc` and `valid`. Both [result types](../orsia-foundations/README.md#detector-mapping-samples) preserve input order. The nominal projection fills invalid rows with `NaN`.

For any filter imager, call `detector_projection(camera)` with no wavelength. For a multi-detector FPA, specify `detector_id` to select the local grid and its placement. The projection uses the focal length, detector layout and optical axis position. Optical +x follows increasing column and +y follows increasing row. The same projection rule applies to all mounted filters.

For [`SlitSpectrometer`](#model-a-slit-spectrometer), call `detector_projection(camera, wavelength_nm=...)` with one finite positive vacuum wavelength in nm. Dispersion makes the nominal direction at a detector coordinate depend on the wavelength. The projection applies the signed magnifications and wavelength shift and requires the nominal ray to pass through the slit. Use a separate projection for each wavelength of interest. Geometry reports `out_of_field` for samples outside the nominal detector or slit.

The nominal detector field includes gaps between active rectangles. The projection excludes optical blur, transmission and quantum efficiency. A nominal location describes a ray at one instant; an exposure footprint requires the angular response and the acquisition interval.

If the instrument model has no built-in projection, `detector_projection` raises `TypeError`. In that case, pass an object that implements the `orsia_geometry.geolocation.detector.DetectorProjection` protocol directly to Geometry.

## Choose a spectral model

| How the instrument samples the spectrum | Model |
| --- | --- |
| One filter per pixel block | [Filter mosaic](#model-a-filter-mosaic) |
| Passband shifts continuously across the detector | [Linear variable filter](#model-a-linear-variable-filter) |
| Resonances vary with incidence angle | [Fabry-Perot etalon](#model-a-fabry-perot-etalon) |
| A slit image disperses across columns | [Slit spectrometer](#model-a-slit-spectrometer) |
| Columns sample a fringe | [Spatial heterodyne spectrometer](#spatial-heterodyne-spectrometry) |
| One or two outputs sample an optical path difference | [Two-beam interferometer](#model-a-two-beam-interferometer) |
| Multiple channels or time steps sample different paths | [Partially sampled interferometer](#model-a-partially-sampled-interferometer) |

Import the models from `orsia_instrument` unless a section specifies a different module.

## Model a filter mosaic

Pass `FilterMosaic(filters_rc, pixels_per_block_rc=(block_rows, block_columns))` as the `filter` of a `FixedFilterImager`. Supply a nonempty rectangular grid of `OpticalFilter` objects in block row and column order. The mosaic copies the grid containers and retains the filter objects. All blocks have the same positive integer size in native pixel rows and columns. The grid starts at pixel `(0, 0)`. At camera assembly, `mosaic.detector_shape_rc` must match the local shape of each detector exactly or assembly raises `ValueError`. Use `OpticalFilter(0.0)` for an opaque block.

For a zero-based native pixel `(row, column)`, `mosaic.filter_at((row, column))` returns the filter assigned to the block that contains that pixel. The imager uses that filter for both pointwise response and exposure integration. A callable filter law still receives the native pixel index. The imager applies the selected transmission to the retained optical PSF mass inside each receiving pixel’s active rectangle. A blurred ray can reach pixels in more than one block, where each block can have a different passband. Both operators preserve the native pixel grid. The model assumes transmission is uniform within an active pixel rectangle for a given ray and wavelength and excludes seams within pixels and additional lateral coupling.

## Model a linear variable filter

Mount a `LinearVariableFilter` in `LinearVariableFilterImager` for a static linear variable filter (LVF) registered to the detector plane. Supply `axis="x"` for increasing columns or `axis="y"` for increasing rows. `reference_position_m` is the coordinate on that axis where the reference profile is measured, in metres relative to the optical axis. It defaults to zero. `gradient_nm_per_m` is signed: with a positive gradient the passband moves to longer wavelengths as position increases. The profile translates without changing its local shape, peak or width. Mounting requires the shifted wavelength grids to remain positive and ordered across the active detector.

For position `s` on the gradient axis, the local absolute transmission `T(s, λ)` is the reference curve `T_ref` evaluated at `λ - gradient_nm_per_m × (s - reference_position_m)`. Interpolation is linear inside the reference curve and transmission is zero outside its shifted domain. Those zeros describe the model; supply a reference profile that includes any out-of-band transmission you need to model.

For a nonzero gradient use `IdealPointImage` or `GaussianPSF`. The position of the spot within the pixel affects the effective passband. Use `float64` when the shifted features are too close to resolve at lower precision.

## Model a Fabry-Perot etalon

Mount a `FabryPerotFilter` in `FabryPerotImager`. Supply the physical `spacing_m` between the mirrors, the constant `refractive_index` (at least one, with vacuum outside the etalon), `reflectivity` (the intensity reflectivity of each mirror, in `[0, 1)`), and `order_sorting_transmission` (an absolute `SpectralCurve` in vacuum nm). The etalon has parallel lossless mirrors, with their normal along the optical axis. The nominal field angle is the external incidence angle of a collimated ray. Snell's law gives the internal angle `theta_int` from this external angle. With `q = 2 × refractive_index × spacing_m × 10⁹ × cos(theta_int) / wavelength_nm`, the Airy intensity fraction is `1 / (1 + 4 × reflectivity × sin²(πq) / (1 - reflectivity)²)` (the equal-mirror case of [Marques et al., Eq. 1](https://discovery.ucl.ac.uk/id/eprint/10131370/)). The objective, internal transmission, order sorter and Airy fractions multiply the PSF mass on the active pixel. The camera applies QE separately. At zero reflectivity the filter reduces to the order sorter. The internal transmission is a separate wavelength factor and does not model cavity losses that change the Airy law.

Use a spectral grid that resolves all orders passed by the order sorter, including transmission between resonances. Choose `float64` for narrow features. The exposure calculation can raise `ValueError` if the precision or number of resonances prevents spectral sampling.

This local model does not include a converging beam at the etalon, spatial variation of the cavity, coating phase or dispersion, polarisation, coherent lateral coupling, or walk-off. It uses the same detector projection and PSF options as the uniform filter.

## Model a slit spectrometer

Supply `slit_x_bounds_m` across the slit and `slit_y_bounds_m` along the slit. Both are increasing pairs in metres relative to the optical axis in the objective's ideal focal plane. The spectrometer admits only forward rays whose ideal point image lies inside these closed bounds. The model assumes no blur before the slit.

Call the admitted slit-plane position `(x_s, y_s)`. Supply `reference_detector_rc` as the continuous `(row, column)` corresponding to `(x_s, y_s) = (0, 0)` at `reference_wavelength_nm`. Relative to that detector position, the nominal image `(x_d, y_d)` is in metres along increasing column and row. The signed parameters `(m_x, m_y)` are `magnification_xy`, and `D` is `dispersion_m_per_nm`. Wavelengths are in vacuum nm.

```text
x_d = m_x * x_s + D * (wavelength - reference_wavelength_nm)
y_d = m_y * y_s
```

At fixed wavelength, a change in `x_s` moves the image across detector columns. At a fixed pixel, the same change shifts its accepted wavelength band by `-m_x * change_in_x_s / D`.

Use `IdealPointImage` or `GaussianPSF` for `optical_psf`. The model excludes spectral line curvature, spatial distortion and diffraction at the slit.

## Spatial heterodyne spectrometry

Import `SpatialHeterodyneSpectrometer` and `SHSPortRegion` from `orsia_instrument.instruments.spatial_heterodyne_spectrometer`. Mount the instrument on a focal plane with one detector and supply a characterised filter with finite spectral support. Set `plus_region` and, for the complementary port, `minus_region` using zero-based, half-open `row_bounds` and `column_bounds`. Both regions must fit on the detector, have the same shape when both are supplied, and not overlap. Pixels outside the regions receive no optical signal. Omitting the minus region loses that port's light without redistributing it.

Each region has one native row per entry in `row_fields`, in increasing native row order. All columns in that row see the same angular field and sample different points of the fringe. The finite active pixel width averages the modulation; centre pitch sets the sampling limit. `port_at(pixel_rc)` gives the sign for a physical `(row, column)` address, or `None` outside the configured regions. A port label supplied in a read schedule must match that sign. Each repeated read can supply or omit the label without changing the charge history. `fringe_pixel(placement, pixel_rc)` returns the signed fringe position relative to the centre of its own region and the positive active width, both in grating-plane metres.

The model uses balanced paraxial optics. The input filter and `internal_transmission` both multiply the photon fraction in each port. Use `internal_transmission` for common losses such as grating efficiency, separate from the input filter. Any characterised opposite-side leakage contributes to charge and noise.

## Model a two-beam interferometer

Mount one `TwoBeamInterferometer` directly as `GenericCamera.instrument`. Supply at least one of `plus_port` and `minus_port` as an `InterferometerOutputPort`. For each port, supply half-open native `row_bounds` and `column_bounds`, and the continuous native `(row, column)` image of the optical axis as `optical_axis_rc`. The regions must fit on the same detector without overlapping. Set `magnification_xy` to signed dimensionless scales from the common ideal focal plane to detector metres along increasing column and row. The default is `(1, 1)`. A negative scale flips the corresponding axis. Each port has its own detector-plane `optical_psf`: `IdealPointImage` (default) or `GaussianPSF`.

Set `opd_m` to a signed scalar in metres for uniform optical path difference (OPD). For a strip calibration, supply a `StripOPD` with an ordered tuple of contiguous `OPDStrip` records. Each strip binds one signed OPD in metres to its `x_bounds_m` in the common focal plane relative to the optical axis. Each strip includes its lower edge and excludes its upper edge. Rays outside the strips give zero. The strip OPD is constant in y and time. For a time-dependent, field-independent path, supply a `SteppedOPD` as described below. The model assumes zero residual phase and ideal imaging up to the modulation plane.

At a vacuum wavelength `wavelength_nm`, the two port fractions are `transmission × (1 ± visibility × cos(2π × opd_m × 10⁹ / wavelength_nm)) / 2`, using the same ray's OPD for both ports. The constant `visibility` and absolute port-pair `transmission` both default to one and lie in `[0, 1]`. Transmission can also be a `SpectralCurve` in vacuum nm. The model projects and blurs the modulated light from each port onto its assigned pixels. A pixel can receive blurred light from more than one OPD strip. Light in gaps, outside the assigned region or in an uncollected output is lost without redistribution.

The camera applies the detector's QE to both outputs. `optical_response` returns a single `(R, C, N, K)` response, and exposure integration returns one charge per requested read. Unassigned pixels give zero. Pointwise requests outside the optical tables give zero; a lit sample outside the QE table raises `ValueError`. The built-in `detector_projection` does not support this instrument: a ray can have two nominal image positions. Use a calibration that selects an output port for geolocation.

## Model a partially sampled interferometer

Mount `PartiallySampledInterferometer(channels=...)` as `GenericCamera.instrument`. Each `InterferometerChannel` combines a passive `OpticalInstrument`, half-open native `row_bounds` and `column_bounds`, and a constant `pupil_fraction` in `(0, 1]`. Use disjoint regions on one detector and allocate at most the full entrance flux across all channels. The branch instrument defines the modulation and optical support. An unassigned pixel receives no light. Light outside a channel's region and unallocated flux are lost. The native schedule selects which pixels to read and when.

- **Time-stepped sampling:** Use a `TwoBeamInterferometer` as a channel instrument and set its `opd_m` to `SteppedOPD(validity=..., switch_times_s=..., paths_m=...)`. Set the channel region to contain the installed output ports. Both complementary ports, when installed, share that channel's allocated flux. The OPD changes with time while the image projection stays fixed. Successive reads of the same pixels can sample different paths.
- **Simultaneous sampling:** Use a `FabryPerotImager` in each channel with its own etalon spacing. Set each channel's `optical_axis_rc` to register the common optical axis at the corresponding continuous native `(row, column)` position. This lets separate detector regions image the same field in one exposure. Each etalon applies its own angle-dependent Airy response. The channel axis overrides the detector placement for imagers that use it; models with their own port geometry keep that geometry.

For `SteppedOPD`, specify signed paths in metres and strictly increasing switch times in elapsed SI seconds inside the closed validity interval at the acquisition UTC epoch. The first path applies from the start of validity. At each switch, the next path takes effect. The last path applies through the end of validity. An empty switch tuple holds one path for the full interval.

When the signal depends on the stepped OPD, native exposure integration splits open intervals at the switch times and uses the path at each quadrature time. If a contributing interval extends outside OPD validity, the native prediction reports `MISSING_CHARACTERIZATION`. At zero visibility, each installed port receives half the transmitted light before pixel collection; an opaque branch delivers zero. Neither case requires OPD coverage. Use `opd_m.at(epoch, time_s)` to look up a signed path for metadata when a read has a defined nominal path. A single nominal value cannot represent the full response of a read that accumulates light at several paths.

This realization assumes instantaneous switches. It has no model for the optical response while a mechanism moves between steps. For a transition with no usable optical characterization, close the shutter for its duration when constructing the read schedule.

## Optical background

Import `optical_background` and the thermal types from `orsia_instrument.thermal`. Call `optical_background(timing, thermal_model, temperatures)` to inspect the mean optical charge independently of the scene and electronics. `ThermalModel.rate_e_s(pixel, shutter, temperatures)` supplies the total detected background in electrons per second for a physical `PixelAddress` and `ShutterState.OPEN` or `ShutterState.CLOSED`. Keep temperatures constant during the acquisition. Omit both model and temperatures for zero background. Supplying only one raises `ValueError`.

### Compute rates from imager components

Use `ImagerThermalModel` with a `FixedFilterImager` or `LinearVariableFilterImager` camera when the objective, shutter and filter emit diffusely into the same cone. Each component is isothermal. Supply `objective_emissivity`, `shutter_emissivity` and a `filter_emissivity` mapping keyed by pixel. Each fraction is a constant or a `SpectralCurve` in vacuum nm. Supply the projected solid angle of the pupil as seen by the detector in `projected_solid_angle_sr`, either a constant in (0, π] sr or a function of pixel address. The entrance pupil area alone does not determine this angle.

For each acquisition, pass `ImagerTemperatures(objective_K, shutter_K, filter_K)` in kelvin. `component_rates` returns the three contributions in electrons per second. With the shutter retracted, objective emission passes through the camera's `internal_transmission` and the mounted filter. This model treats internal loss as nonemitting and upstream of the shutter. With the opaque blade closed, its emission replaces the objective contribution and passes through the filter. Filter emission reaches the detector directly in either state. Use a separate rate model for other paths.

For each visible component, the detected rate is `G × ∫ ε Bλ(T) τ_downstream × QE × λ/(hc) dλ`. Here `G` is the active pixel area times the projected solid angle, `ε` is the component emissivity, `Bλ` is Planck radiance per metre and `τ_downstream` is the product of the transmissions after emission. The photon conversion uses wavelength in metres. A fixed filter law must represent the pixel at its centre. The linear variable filter uses its mean transmission over the active rectangle.

The full QE curve defines the detector band. With constant QE, supply `detector_band_nm`. The calculation requires spectral coverage throughout this band, including where the filter blocks the scene. Missing coverage raises `ValueError`.

### Interpolate measured or computed rates

`ThermalRateTable(temperature_axes, samples)` takes distinct ordered axis names. Each `ThermalRateSample(pixel, shutter, temperatures_K, rate_e_s)` holds one total rate after QE, excluding scene and dark current. Its temperature tuple follows the declared axis order. Pass `TableTemperatures(by_axis_K)` for each acquisition. The table looks up positive kelvin temperatures by name and ignores extra names. No sensor identifiers are required.

The table selects nodes for the requested pixel and shutter state only. It returns an exact sample directly. Otherwise it brackets each coordinate between adjacent sampled values and uses multilinear interpolation. An exact coordinate needs only that plane. Missing axes, duplicate nodes, extrapolation or a missing corner of the requested cell raise `ValueError`.

### Integrate rates over the collection interval

`OpticalBackground.increment_e` and `cumulative_e` are read-only float64 vectors in native read order. The increment starts at reset end or the previous read of the same pixel in the cycle. It stops at the earlier of the current read and `collection_stop_s`. When collection has already stopped, the increment is zero. Otherwise the increment in electrons is `open_rate × open_seconds + closed_rate × closed_seconds`. A thermal model requires binary shutter windows. Partial transmission raises `ValueError`. The cumulative charge sums the increments since reset.

## Use a custom optical instrument

Supply your own `OpticalInstrument` to `GenericCamera` when the built-in models do not describe the optics. Use `validate_attachment` to check the optics and focal plane, `optical_support` to specify which directions and wavelengths can contribute to a pixel and `transmittance` to give the fraction reaching its active area. The camera applies QE separately. Include all contributing directions and wavelengths in the support, even when the passband varies with direction.

A custom model can raise `orsia_instrument.instruments.optical_instrument.OpticalCoverageError` if an otherwise contributing sample lacks dated characterization. The native charge, simulator and response then mark dependent reads unavailable. Return zero only for established zero transmission; a malformed response remains an error.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
