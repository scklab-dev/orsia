# Orsia

Orsia is a Python framework for remote sensing. You can evaluate a proposed instrument with the same processing pipeline you develop for real observations.

## Develop an operational processing pipeline

Apply the instrument calibration to [convert decoded detector counts to radiance](libs/orsia-instrument/README.md#compute-radiance-by-read). The instrument’s position and pointing at each exposure let you [locate each measurement on the ground](libs/orsia-geometry/README.md#geolocation-at-a-known-exposure-time). You can then assemble a geolocated radiance image for each spectral band.

If you already have Level 1 radiance images, start by [aligning the bands and selecting pixels](libs/orsia-observations/README.md#band-placement-resampling-and-selection) that cover the same ground.

Fit a physical model to the selected pixels or directly to calibrated detector reads. In the [two-band example](libs/orsia-inverse/README.md#retrieve-reflectance-and-depth), the fit gives estimates of surface reflectance and atmospheric optical depth. The model also lets you quantify how measurement noise affects both estimates.

## Evaluate a proposed instrument

In this example, the absorption band alone cannot distinguish a bright surface under strong absorption from a darker surface under weaker absorption. A [second band outside the absorption feature](libs/orsia-inverse/README.md#can-two-bands-separate-reflection-from-absorption) measures reflectance independently, so you can use the absorption band to estimate optical depth.

To test the design, set the reflectance and optical depth in a scene and [simulate the detector counts](libs/orsia-instrument/README.md#simulate-an-l0-acquisition-by-read). The simulator returns `DetectorReads`, the same type you use for decoded counts. Run the pipeline and subtract each known value from its estimate to get the retrieval error.

![The pipeline calibrates simulated or decoded counts, selects valid reads and fits the model. For simulated counts, the test scene supplies the reference values for both estimates.](docs/diagrams/pipeline-test.svg)

To compare **instrument designs**, keep the scene fixed and vary the spectral bands or the timing of exposures. Apply each design’s calibration and compare the bias and spread of the retrieval errors across repeated simulations with independent noise.

To compare **processing methods**, reuse the same simulated counts so that differences in detector noise cannot affect the comparison.

## Run the examples

After [setting up the Python environment](DEVELOPMENT.md#environment), you can run the [two-band retrieval](libs/orsia-inverse/README.md) and the [filter mosaic notebook](notebooks/filter_mosaic_response.ipynb) without external data. The notebook compares the spectral responses of two pixels with different filters on the same detector.

The [instrument response notebook](notebooks/era5_hitran_instrument_responses.ipynb) uses [local atmospheric data](notebooks/README.md#atmospheric-inputs) to compare how much absorption contrast a wide filter and an eight-band mosaic preserve. A simulated scan over Toulouse shows how [coverage in all eight bands](libs/orsia-observations/README.md#check-coverage-of-a-ground-line) changes with each frame.

## Libraries

Each library is a separate Python 3.14 package. You can use one library on its own or combine several in your application.

| Library guide | Instrument simulation and data processing |
| --- | --- |
| [Instrument](libs/orsia-instrument/README.md) | [Model the spectral response](libs/orsia-instrument/README.md#choose-a-spectral-model), simulate detector reads and calibrate counts to radiance. |
| [Geometry](libs/orsia-geometry/README.md) | Propagate orbits, locate measurements on the ground and [regrid geolocated images](libs/orsia-geometry/README.md#regrid-a-geolocated-image). |
| [Registration](libs/orsia-registration/README.md) | Estimate the [shift between images](libs/orsia-registration/README.md#refine-a-coarse-translation-to-subpixel-precision) or fit a pixel map to matching points. |
| [Observations](libs/orsia-observations/README.md) | [Plan scans](libs/orsia-observations/README.md#plan-a-scan), assemble, resample and coadd band images, and [track error correlations when pixels share detector reads](libs/orsia-observations/README.md#local-uncertainty-on-explicit-axes). |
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
