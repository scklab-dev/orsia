# Orsia

Orsia is a Python framework for optical Earth observation. Use Orsia to build a processing pipeline that estimates surface and atmospheric properties from real measurements. Before you build a new instrument, you can run simulated measurements through the same pipeline to predict its end-to-end performance.

![Calculate the radiance reaching the instrument from a known scene. Simulate the noisy raw pixel values the instrument would record. Convert recorded or simulated raw pixel values to radiance, or start with Level 1 radiance images. Fit a model to selected reads or pixels to estimate surface and atmospheric properties and their uncertainty. In simulations, subtract the known scene values from the estimates and check the retrieval errors against mission requirements.](docs/diagrams/pipeline-test.svg)

## Build an operational processing pipeline

**Instrument.** A read is a measurement of one detector pixel at a specific time. The instrument records the raw pixel value as a digital number (DN). For both recorded and simulated reads, [process the acquisition](libs/orsia-instrument/README.md#process-an-acquisition) to obtain corrected samples at Level 1A and radiances at Level 1B. Each instrument determines which samples to register, combine or reconstruct. If you have Level 1 radiance images, start at the next step.

**Observations.** Select measurements at the scale your model uses:

- For an instrument product, [select Level 1B components](libs/orsia-observations/README.md#select-level-1b-components) with their effective response and joint errors.
- If the model predicts radiance for each detector read, [select calibrated reads directly](libs/orsia-observations/README.md#band-placement-resampling-and-selection).
- If the model predicts radiance on a ground grid, start with the instrument’s Level 1B bands or imported radiance images. [Align the bands](libs/orsia-observations/README.md#band-placement-resampling-and-selection) on the grid so that corresponding pixels represent the same ground area. You can then combine repeated observations and select pixels for retrieval.

**Retrieval.** Your model predicts the selected measurements from surface and atmospheric properties. Orsia adjusts those properties to fit the observations. In the [two-band example](libs/orsia-inverse/README.md#retrieve-reflectance-and-depth), the fit estimates surface reflectance and atmospheric optical depth. For a group of pixels, you can [fit a separate reflectance for each pixel and a shared optical depth](libs/orsia-inverse/README.md#fit-local-and-shared-parameters).

When two image pixels share a detector read, noise in that read affects both pixels. [Propagate the measurement covariance](libs/orsia-observations/README.md#local-uncertainty-on-explicit-axes) through linear resampling and averaging to account for these correlations.

If selected pixels are linearly dependent combinations of the same reads, their covariance is singular. [Check whether the fit can whiten the covariance](libs/orsia-inverse/README.md#check-the-measurement-covariance). If `fit_state` reports `singular_covariance`, check for redundant measurements. Apply any revised selection to the observations, predictions and both covariance axes. Once the check passes, use the covariance to weight the observations in the fit and estimate how much measurement noise contributes to retrieval uncertainty.

## Validate end-to-end instrument performance

Before construction begins, use end-to-end simulations to check whether the proposed instrument and its processing pipeline can meet the mission’s requirements for accuracy and coverage.

Choose scenes with known [surface and atmospheric properties](libs/orsia-scene/README.md) that represent the observing conditions expected during the mission. For each scene, calculate the radiance reaching the instrument and [simulate raw pixel values with noise](libs/orsia-instrument/README.md#variation-in-raw-pixel-values). Process the simulated measurements through the operational pipeline, from calibration to retrieval.

Subtract each known scene value from its estimate to get the retrieval error. Repeat the simulation and retrieval with independent noise to estimate the bias and spread of the errors. Compare both with the mission’s accuracy requirements.

Use the [planned scan](libs/orsia-instrument/README.md#plan-a-scan) to find the fraction of the target area that the instrument covers in all required bands. Some measurements within that area may be unusable. To check the coverage requirement for the final product, measure the fraction of the target area where the pipeline returns valid estimates.

If the predicted performance falls short, repeat the test on the same scenes with different spectral bands, viewing directions or exposure times. To compare processing methods for a given instrument, run each method on the same simulated reads. This keeps the detector noise identical across methods.

To assess a choice of bands, vary one scene property at a time and predict how the signal changes in each band. Check whether you can distinguish the effects of different properties at the expected noise level. In the two-band example, a bright surface under strong absorption can give the same signal in the absorption band as a darker surface under weaker absorption. In this model, a [second band outside the absorption feature](libs/orsia-inverse/README.md#can-two-bands-separate-reflection-from-absorption) gives the surface reflectance. With reflectance known, the absorption band determines optical depth.

## Libraries

Each library is a separate Python 3.14 package. You can use one library on its own or combine several in your application. After [setting up the Python environment](DEVELOPMENT.md#environment), run the [two-band example](libs/orsia-inverse/README.md#can-two-bands-separate-reflection-from-absorption) to see how the choice of bands affects what you can retrieve.

| Library guide | Instrument simulation and data processing |
| --- | --- |
| [Instrument](libs/orsia-instrument/README.md) | [Model the spectral response](libs/orsia-instrument/README.md#choose-a-spectral-model), simulate detector reads and [produce geolocated radiance bands](libs/orsia-instrument/README.md#produce-level-1b-frames). |
| [Geometry](libs/orsia-geometry/README.md) | Propagate orbits, [locate measurements on the ground](libs/orsia-geometry/README.md#geolocation-at-a-known-exposure-time) and [regrid geolocated images](libs/orsia-geometry/README.md#regrid-a-geolocated-image). |
| [Registration](libs/orsia-registration/README.md) | Estimate the [shift between images](libs/orsia-registration/README.md#refine-a-coarse-translation-to-subpixel-precision) or fit a pixel map to matching points. |
| [Observations](libs/orsia-observations/README.md) | [Check ground coverage](libs/orsia-observations/README.md#check-coverage-of-a-ground-line), align and combine band images, and [select measurements for retrieval](libs/orsia-observations/README.md#band-placement-resampling-and-selection). |
| [Inverse](libs/orsia-inverse/README.md) | Check which parameters the measurements constrain, [fit local and shared parameters](libs/orsia-inverse/README.md#fit-local-and-shared-parameters) and [combine correlated estimates](libs/orsia-inverse/README.md#consolidate-correlated-estimates). |

| Library guide | Scene modelling |
| --- | --- |
| [Data](libs/orsia-data/README.md) | Read [atmospheric profiles](libs/orsia-data/README.md#atmospheric-profiles), [surface reflectance](libs/orsia-data/README.md#surface-reflectance) and other physical quantities from local products. |
| [Atmosphere](libs/orsia-atmosphere/README.md) | Calculate gas amounts in each atmospheric layer and in the full column from pressure or altitude profiles. |
| [Dispersion](libs/orsia-dispersion/README.md) | Simulate Gaussian puffs and integrate puffs or stationary plumes over cells and layers. |
| [Spectroscopy](libs/orsia-spectroscopy/README.md) | Calculate molecular cross sections from HITRAN lines and evaluate water continuum coefficients. |
| [Radiative](libs/orsia-radiative/README.md) | Compute reflected and scattered solar radiance or absorption-only thermal radiance in a plane-parallel atmosphere. |
| [Scene](libs/orsia-scene/README.md) | Model [surface reflectance](libs/orsia-scene/README.md#surface-reflectance) and combine contributions to the [radiance spectrum reaching the instrument](libs/orsia-scene/README.md#what-does-the-instrument-see-above-a-uniform-surface). |

[Foundations](libs/orsia-foundations/README.md) provides numerical tools for both groups. Use it to convert spectral coordinates, integrate spectra, compute derivatives and propagate covariance and signed bias.

## License

Orsia is distributed under the [Apache License, Version 2.0](LICENSE).
