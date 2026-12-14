# Orsia

Orsia provides scientific Python libraries for building remote-sensing processing chains and evaluating instrument designs. Start with the [development environment](#development) and the [notebooks](notebooks/README.md). The two-band filter mosaic runs without external data.

## Upgrading from the nine-library workspace

This revision, called Orsia Next in the notebooks, replaces the [previous workspace](https://github.com/scklab-dev/orsia/tree/2e343b8c30d8cb8ecdadfa05f4d7703af0a86e5b). The APIs have changed. Several distributions still use version `0.1.0`, so use a fresh checkout and environment to avoid mixing revisions.

- Replace `orsia-instruments` with `orsia-instrument` and review imports under `orsia_instrument` (singular). For scan planning, resampling and coaddition, see [Observations](libs/orsia-observations/README.md).
- The workspace no longer ships `orsia-numerics` or `orsia-uncertainty`. See [Foundations](libs/orsia-foundations/README.md) for numerical execution, differentiation, covariance and signed bias. Check signatures and units before adapting callers.
- For atmospheric profiles and molecular references, see [Atmosphere](libs/orsia-atmosphere/README.md) and [Spectroscopy](libs/orsia-spectroscopy/README.md). The [notebook guide](notebooks/README.md#atmospheric-inputs) explains how to reuse or prepare the five-band inputs.

## Libraries

The workspace contains twelve installable libraries:

- [Orsia Foundations](libs/orsia-foundations/README.md) provides spectral grids, physical coverage, coordinate conversion, integration, band means, covariance and signed-bias algebra, shared gas identities and physical constants, native ForwardDiff, and [application-owned CPU execution](libs/orsia-foundations/README.md#cpu-execution).
- [Orsia Atmosphere](libs/orsia-atmosphere/README.md) constructs molecular layer amounts from altitude profiles or meteorological pressure knots, remaps layers in altitude and sums columns.
- [Orsia Data](libs/orsia-data/README.md) selects physical quantities from memory or local products, including [atmospheric profiles](libs/orsia-data/README.md#atmospheric-profiles) and [surface reflectance](libs/orsia-data/README.md#surface-reflectance). It provides separate tools to discover and transfer native products.
- [Orsia Dispersion](libs/orsia-dispersion/README.md) integrates stationary Gaussian plumes and supplied Gaussian puff populations over local cells and vertical layers.
- [Orsia Geometry](libs/orsia-geometry/README.md) propagates orbits, locates dated optical support on terrain, regrids geolocated images, and aggregates scalar fields by footprint overlap.
- [Orsia Instrument](libs/orsia-instrument/README.md) predicts signal photoelectrons from spectral radiance and simulates and calibrates [acquisitions by detector read](libs/orsia-instrument/README.md#simulate-an-l0-acquisition-by-read). It supports [mid-exposure sampling](libs/orsia-instrument/README.md#sample-the-scene-at-mid-exposure) and [optical background simulation and correction](libs/orsia-instrument/README.md#optical-background). It separates optical openings from detector charge collection and supports full images, partial readout and nondestructive sampling through the same API. Optical models include filter imagers, Fabry-Perot etalons, a two-beam interferometer, slit spectrometers, a spatial heterodyne spectrometer and user-defined instruments.
- [Orsia Inverse](libs/orsia-inverse/README.md) fits local and shared states with fixed measurement covariance, computes local information and [consolidates correlated estimates](libs/orsia-inverse/README.md#consolidate-correlated-estimates).
- [Orsia Observations](libs/orsia-observations/README.md) [plans scans from nominal ground sampling](libs/orsia-observations/README.md#plan-a-scan) and places, resamples and coadds measurements. For linear processing of calibrated reads, it retains the [coefficients and source reads](libs/orsia-observations/README.md#local-uncertainty-on-explicit-axes).
- [Orsia Radiative](libs/orsia-radiative/README.md) composes atmospheric optical depths and computes direct solar, fixed-order scattered solar and absorption-only thermal radiance from vertical profiles under the plane-parallel approximation.
- [Orsia Registration](libs/orsia-registration/README.md) estimates relative pixel maps for masked images or point correspondences and reports uncertainty when supported by the estimator.
- [Orsia Scene](libs/orsia-scene/README.md) models [surface reflectance](libs/orsia-scene/README.md#surface-reflectance), prepares [solar scenes](libs/orsia-scene/README.md#prepared-solar-scenes) and combines spectral contributions at the pupil.
- [Orsia Spectroscopy](libs/orsia-spectroscopy/README.md) evaluates isolated HITRAN line cross sections, evaluates water continuum coefficients and represents molecular references in memory.

Import the required quantity interface from its module in `orsia_data.sources`. Configure a source in memory or open a local file with `orsia_data.products`. Use `orsia_data.acquisition` for explicit searches and transfers. The application manages [provenance](libs/orsia-data/README.md#record-provenance-in-the-application), including acquisition records, selections, calibration history and modelling assumptions.

The [Geometry diagram](docs/diagrams/README.md) shows the lower-level ray tracing and remapping contracts.

## Public imports

Use the import paths documented in each library's README and its linked guides. Where a package defines `__all__` in its `__init__.py`, that list identifies the names it re-exports. You can import implementation modules explicitly. Undocumented paths and symbols may change.

## Development

From the workspace root, use Devbox with Nix configured:

```bash
devbox run -- just setup
devbox run -- just check
```

`setup` installs the pinned free-threaded CPython interpreter and synchronises the locked UV workspace. `check` verifies formatting, lint, function complexity, types, tests, coverage and the runtime's GIL state after importing each library. See [DEVELOPMENT.md](DEVELOPMENT.md) for focused commands and the coverage policy.

Geometry's orbital reference checks require [local SatKit data](libs/orsia-geometry/README.md#earth-orientation-data), including DE440. The numerical propagator's parameter-count allowance keeps its force and integration controls explicit.

The [ERA5/HITRAN instrument notebook](notebooks/era5_hitran_instrument_responses.ipynb) shows how a wide filter and an eight-band mosaic convert the same incident spectrum into photoelectrons and equivalent band radiances. It compares the contrast that remains after spectral averaging for a synthetic absorption at 1649 nm. See [the run instructions](DEVELOPMENT.md#swir-spectral-response-and-band-radiance).

The appendix maps [where all eight bands cover the same ground](libs/orsia-observations/README.md#check-coverage-of-a-ground-line). In the full Toulouse simulation, the first eight frames cover nearly all of line A in every band, but only 50.78% of line B. The ninth frame brings both lines to 100.00% at the precision shown.

The [Partially Sampled Interferometer (PSI)](libs/orsia-instrument/README.md#model-a-partially-sampled-interferometer) composes optical channels for time-stepped or simultaneous sampling on one detector.

## License

Orsia is distributed under the [Apache License, Version 2.0](LICENSE). See the [source manifest](CANDIDATE-MANIFEST.md) for the scope of this revision and the [notebook attributions](notebooks/README.md#provenance-and-attribution) for third-party inputs.
