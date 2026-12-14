# Orsia Data

Read physical quantities from local products or supply them in memory. For a profile, pass the time and a `GeographicPoint` to `source.pressure_profile`. The same call works with a synthetic profile, a local ERA5 file or a forecast. The source returns a `PressureProfile` at the requested time and location. For an image, open the product and [read a band](#surface-reflectance) by name. The band carries its own grid and metadata.

| What do you need to do? | Where to start |
| --- | --- |
| Write processing code that accepts different sources | Import the protocol or data type for the quantity from [`orsia_data.sources`](src/orsia_data/sources/). This package also provides in-memory sources. |
| Read a file you already have | Configure a reader from [`orsia_data.products`](src/orsia_data/products/). The reader works offline. |
| Find or download a file | Use [`orsia_data.acquisition`](#acquire-a-product) separately. Keep the [acquisition record in your application](#record-provenance-in-the-application). |

## Choose a quantity

Use Python 3.14 and install the [extra](pyproject.toml) for your quantity, for example `orsia-data[weather]`. The base package uses only the standard library. In the Orsia Next workspace, follow the [development setup](../../DEVELOPMENT.md#environment) and use `devbox run -- just python` from the workspace root.

| Example | Protocol or data type in `orsia_data.sources` | Extra |
| --- | --- | --- |
| [Use the same code for a synthetic profile and ERA5](#atmospheric-profiles) | `atmosphere.PressureProfileSource` | `weather` |
| [Read a Sentinel-2 band and check its mask](#surface-reflectance) | `reflectance.SurfaceReflectanceBand` | `imagery` |
| [Check the wavelengths returned from a solar spectrum](#solar-irradiance) | `solar.SolarSource` | `solar` |
| [Read point heights from a Copernicus tile](#terrain-heights) | `terrain.ElevationSource` | `terrain` |
| [Select HITRAN lines by isotopologue](#spectral-lines-and-water-continuum) | `spectroscopy.LineSource`, `spectroscopy.WaterContinuumSource` | `spectroscopy` |
| [Find one element set by object and epoch](#orbital-elements) | `orbits.OrbitalElementSource` | `orbits` |

The first profile example and the solar example run without input files. For the other examples, replace the paths and selection criteria with ones that match your local products.

## Atmospheric profiles

### Use a profile in memory

**Example: report the temperature at the largest pressure in the profile.** `PressureProfileSource` is a Python protocol: any object with a compatible `pressure_profile` method can supply the data. Wrap a `PressureProfile` in `FixedPressureSource` to test the function with two synthetic levels.

```python
from datetime import UTC, datetime

import numpy as np

from orsia_atmosphere import PressureProfile
from orsia_data.sources.atmosphere import FixedPressureSource, PressureProfileSource
from orsia_foundations import GeographicPoint


def report_temperature(
    source: PressureProfileSource, valid_time: datetime, location: GeographicPoint
) -> None:
    profile = source.pressure_profile(valid_time=valid_time, location=location)
    print(profile.pressure_pa[0], "Pa", profile.temperature_k[0], "K")


time = datetime(2024, 1, 1, 0, 15, tzinfo=UTC)
site = GeographicPoint(latitude_deg=57, longitude_deg=-7)
profile = PressureProfile(
    pressure_pa=np.array([100000, 80000], dtype=np.float64),
    temperature_k=np.array([290, 275], dtype=np.float64),
    specific_humidity_kg_kg=np.array([0.010, 0.004], dtype=np.float64),
    valid_time=time,
    location=site,
)
source = FixedPressureSource(profile)
report_temperature(source, time, site)  # 100000.0 Pa 290.0 K
```

The source requires a timezone-aware `valid_time` and a [GeographicPoint](../orsia-foundations/README.md#geographic-points) as `location`. It compares times in UTC and longitudes modulo 360°.

`PressureProfile` stores three read-only vectors of the same length and precision (`float32` or `float64`). Pressure decreases from bottom to top, so index 0 gives the highest pressure in the profile. That level can differ from the ground pressure. Specific humidity is the mass of water vapour per unit mass of moist air, in kg/kg.

### Change the source

In the class diagrams, a dashed line with a hollow triangle points to the protocol that a class satisfies. A solid arrow names a field that holds a reference. The diagrams show selected members and omit type parameters.

![ERA5PressureSource, FixedPressureSource and ForecastSource all satisfy PressureProfileSource. Each returns a PressureProfile.](diagrams/pressure-profiles.svg)

**Example: run the same function on ERA5.** Continue in the same session with an ERA5 pressure-level NetCDF4 file that covers 57° N, 7° W at the specified time and contains temperature (`t`) and specific humidity (`q`).

```python
from orsia_data.products.atmosphere import ERA5PressureSource

era5 = ERA5PressureSource("era5.nc")
inventory = era5.inspect()
print(inventory.available, inventory.missing)
report_temperature(era5, time, site)
```

`ERA5PressureSource` interpolates in time, latitude and longitude and keeps the native pressure levels. ERA5 and CAMS EGG4 preserve the requested longitude in `profile.location`, even when the file uses a different longitude convention.

`FixedPressureSource(profile)` requires a profile with a known time and location. It returns the same profile for a matching request without reopening the file. A different point requires a source that covers it.

For local GFS or IFS GRIB2 files, use `ForecastSource` with `product="noaa-gfs"` or `product="ecmwf-ifs-open-data"`. The forecast must match the requested valid time exactly. If several cycles cover that time, specify `cycle_time` to select one.

### Other atmospheric quantities

Import the protocols and request types from [`orsia_data.sources.atmosphere`](src/orsia_data/sources/atmosphere.py) and the readers from [`orsia_data.products.atmosphere`](src/orsia_data/products/atmosphere/). To repeat a selection in memory, wrap the sample in the corresponding fixed source from `orsia_data.sources.atmosphere`. The source raises `MissingCapability` if the request falls outside the sample’s support.

| Protocol | Reader | Request |
| --- | --- | --- |
| `SurfaceFieldSource` | `ERA5SurfaceSource` or `FixedSurfaceSource` | `surface_field(valid_time=..., location=..., quantity=...)` for `SurfaceQuantity.PRESSURE` (Pa) or `SurfaceQuantity.GEOPOTENTIAL` (m²/s²) |
| `CompositionSource` | `EGG4Source` or `FixedCompositionSource` | `composition_profile(valid_time=..., location=..., species=...)` returns a `PressureGasProfile` for the requested gas on pressure levels |
| `ColumnOpticsSource` | `CAMSOpticsSource` or `FixedColumnOpticsSource` | `column_optics(quantity=..., valid_time=..., wavelength_nm=...)` for a masked grid at one UTC instant and wavelength |
| `AltitudeReferenceSource` | `RFMSource` or `FixedAltitudeSource` | `altitude_reference(species=...)` returns an `AltitudeReference` with all altitude levels and the required gases |

For the next step, see [Build a column from ERA5](../orsia-atmosphere/README.md#build-a-column-from-era5).

## Surface reflectance

**Example: read the first two rows and three columns of the red band.** Use an extracted Sentinel-2 L2A compact SAFE directory with processing baseline `05.11` and one local `B04` image at native resolution. If you still need to find a product by area and date, [search the catalogue](#acquire-a-product) first.

```python
from orsia_data.products.sentinel2 import open_sentinel2_l2a

product = open_sentinel2_l2a("scene.SAFE")
for band in product.bands:
    print(band.band, band.tile, band.acquired_at, band.centre_nm, band.grid.shape)

red = product.read_band("B04", rows=slice(0, 2), cols=slice(0, 3))
if red.valid.any():
    print("Mean over valid cells:", red.reflectance[red.valid].mean())
```

`open_sentinel2_l2a` returns a `Sentinel2L2A` inventory without decoding the images. `product.bands` contains one `BandMetadata` entry per local native image. The acquisition time (UTC) and central wavelength (nm) can be `None`. If several tiles contain the band, pass `tile=` with the granule directory name shown in the inventory. Keep the files unchanged between inspection and reading.

`read_band` returns a `SurfaceReflectanceBand`. Its `metadata` field refers to the selected entry in `product.bands`, even when you read only a window.

![Sentinel2L2A.read_band returns a SurfaceReflectanceBand with a grid for the returned pixels. Its BandMetadata retains the full native grid and an optional BandResponse.](diagrams/surface-reflectance-classes.svg)

Use `product.read_band("B04")` for the whole band. For a window, specify zero-based slices with an exclusive stop and step 1. The reader rejects empty windows, negative indices and windows that extend outside the band. The JPEG 2000 decoder can load the entire selected image even for a small window.

![The upper-left six cells of the native grid red.metadata.grid form the two-row, three-column window red.grid.](diagrams/surface-reflectance.svg)

`red.grid` locates the returned pixels. `red.metadata.grid` describes the whole band. To cover a geographic area, convert its bounds to pixel indices on each band's native grid and check coverage before reading. Bands can have different pixel sizes.

`red.reflectance` contains dimensionless `float32` values in `(row, column)` order. Missing and saturated pixels have `NaN` values and `False` in `red.valid`. The mask does not exclude clouds. Valid values can fall outside [0, 1].

Use `SurfaceReflectanceBand` from `orsia_data.sources.reflectance` for both local and simulated bands. If [Orsia Scene](../orsia-scene/README.md#surface-reflectance) needs a spectral response, supply a `BandResponse` from `orsia_foundations.bands` for each band in the `responses` mapping when opening the product. The reader keeps a read-only copy of each response on its vacuum wavelength grid in nm. The application checks which calibration applies. A central wavelength alone does not specify the response shape.

## Solar irradiance

**Example: distinguish the requested interval from the returned samples.** This example writes a synthetic LISIRD-format CSV in a temporary directory. The CSV omits the reference distance, so the example declares a distance of 1 astronomical unit (au). For a real product, confirm the distance from its documentation.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from orsia_data.products.lisird import open_lisird

with TemporaryDirectory() as directory:
    path = Path(directory) / "solar.csv"
    path.write_text(
        "wavelength (nm),irradiance (W/m^2/nm),uncertainty (W/m^2/nm)\n"
        "500,1.8,0.02\n501,1.9,0.03\n502,1.7,0.02\n",
        encoding="utf-8",
    )
    source = open_lisird(path, reference_distance_au=1.0)
    selection = source.solar_irradiance((501, 505), require_uncertainty=True)
    assert source.spectrum.wavelengths_nm.tolist() == [500, 501, 502]
    assert selection.spectrum.wavelengths_nm.tolist() == [501, 502]
    assert selection.reference_distance_au == 1.0
    assert selection.spectrum.irradiance_per_nm.tolist() == [1.9, 1.7]
```

`open_lisird` returns `SolarSamples`. You can also construct `SolarSamples` from a [spectrum in memory](../orsia-radiative/README.md). The source holds the full spectrum. `SolarSelection` holds independent copies of the samples in the closed interval, without interpolation or distance scaling.

![SolarSamples holds the full spectrum. SolarSelection holds a copy of the selected samples and their reference distance in au.](diagrams/solar-irradiance.svg)

The request extends to 505 nm, but the file ends at 502 nm. The selected spectrum can therefore cover only part of the interval. If the calculation needs samples through 505 nm, check the last wavelength in `selection.spectrum.wavelengths_nm` before using the result. Irradiance and its uncertainty are in W m⁻² nm⁻¹. A missing reference distance, a missing required uncertainty column or an interval with no samples raises `MissingCapability`.

## Terrain heights

**Example: select point heights from one Copernicus GeoTIFF.** Supply closed WGS84 bounds in degrees, in west, south, east, north order. This example assumes the file declares EGM2008. If the vertical reference is absent, pass `vertical_reference="EGM2008"` only after independent confirmation.

```python
from orsia_data.products.copernicus_dem import open_copernicus_dem

source = open_copernicus_dem("tile.tif")
bbox = (-104.9995, 60.999, -104.99, 61.0)
window = source.elevations(bbox)
print(window.tile.grid, window.tile.vertical_reference)
print(window.tile.height_m[window.tile.valid])
```

The `float32` heights describe the surface in metres relative to EGM2008. They can include elevated features. `window.tile.grid` locates the returned points. To reuse the window without reading the file again, call `window.elevations` with the original bounds in `window.bbox`. See [Geometry](../orsia-geometry/README.md#read-a-local-copernicus-dem-tile) for the tile format and vertical reference.

## Spectral lines and water continuum

**Example: select a narrower interval from a local HITRAN table.** Assume the application has verified complete coverage from 900 to 1000 cm⁻¹ for molecule 2, local isotopologue 1. The first and last line centres alone cannot establish complete coverage.

```python
from pathlib import Path

from orsia_data.products.spectroscopy import open_hitran
from orsia_data.sources.spectroscopy import LineRequest

catalogue = open_hitran(Path("lines.data"), declared=LineRequest(2, 1, (900, 1000)))
lines = catalogue.spectral_lines(LineRequest(2, 1, (945, 955)))
print(lines.centre_cm1.size, lines.centre_cm1)
```

`LineCatalogue.spectral_lines` returns a `SpectralLineTable` with all centres in the closed interval. An interval within the declared coverage can contain zero lines. An interval outside that coverage raises `MissingCapability`.

For the water continuum, use `open_mt_ckd` from the same product module with the valid temperature range in `temperature_range_k`. Its `water_continuum(interval_cm1)` method returns a `WaterContinuumReference` with the knots required for interpolation. The application verifies and records the HITRAN and MT_CKD editions. For local HAPI partition tables, install the `tips` extra. See [Orsia Spectroscopy](../orsia-spectroscopy/README.md) for use of these references.

## Orbital elements

**Example: select a single set of SGP4 mean elements from a local GP OMM JSON file.** The example selects NORAD ID 25544. The closed UTC window applies to the element epoch. The reader does not propagate the orbit.

```python
from datetime import UTC, datetime
from pathlib import Path

from orsia_data.products.orbits import open_orbits

catalogue = open_orbits(Path("elements.json"), format="omm")
start = datetime(2026, 1, 1, tzinfo=UTC)
stop = datetime(2026, 1, 1, 6, tzinfo=UTC)
orbit = catalogue.orbital_elements(25544, (start, stop))
print(orbit.norad_id, orbit.epoch)
```

`OrbitCatalogue.orbital_elements` returns `SGP4MeanElements` for a unique match. Repeated records count as separate matches. Use `format="tle"` for two-line element sets. See [Geometry](../orsia-geometry/README.md#local-orbital-elements) for the TEME frame and propagation conventions.

## Handle selection errors

Import these `ValueError` subclasses from `orsia_data.errors`. The application decides whether to change the request, use another source or stop. Readers never switch sources automatically.

| Exception | Meaning | Example action |
| --- | --- | --- |
| `MissingCapability` | Required data, metadata or coverage is absent. | Check the inventory or choose another product. |
| `AmbiguousSelection` | Several candidates match. | Narrow the epoch window or specify the forecast cycle. |
| `InconsistentProduct` | Data or metadata violate the reader's contract. | Check the file format, units and metadata before reuse. |

Invalid arguments and low-level decoders can also raise `ValueError` directly. File access can raise `OSError`.

## Acquire a product

A download request determines what goes into a local file. A source request selects values from that file. For example, `download_era5` returns a path that you can pass to `ERA5PressureSource`. Changing `site` in the [profile example](#change-the-source) makes no network request.

![Acquire a product or reuse a local file. Keep any acquisition receipt with the native file and use a local reader to select values.](diagrams/acquisition-flow.svg)

### Resolve a STAC asset offline

**Example: inspect a saved SpatioTemporal Asset Catalog (STAC) Item.** Install `orsia-data[stac]`. This example assumes `item.json` advertises a `B04_10m` asset with an `https` alternate. It selects an access address without fetching the image or printing a potentially signed URL.

```python
from pathlib import Path

from orsia_data.acquisition.stac import read_item, resolve_asset, select_assets

item = read_item(Path("item.json"))
print(sorted(select_assets(item)))
access = resolve_asset(item, "B04_10m", alternate="https")
print(access.item_id, access.key, access.alternate)
```

For the [Sentinel-2 example](#surface-reflectance), a standalone JP2 lacks the SAFE metadata. If the catalogue offers the product ZIP, use `resolve_asset(item, "Product")` for its primary access and extract the archive after transfer. `CdseClient.download_asset` requires a trusted HTTPS host, `CdseAuth`, a new destination and a byte limit. S3 requires a separate transfer client. The adapter never substitutes a different asset or access.

`read_item` and `StacClient.items` return a `LocatedItem` containing a `stac_pydantic.Item`. `select_assets` returns copies of matching assets. For relative addresses, use the local Item path, a unique online `self` link or an explicit `document_url` if the base is unknown. Resolution does not fetch extension schemas.

For online searches, `StacClient.search` passes extension parameters such as `filter` and `filter-lang` to the catalogue. PySTAC Client follows pagination links over Orsia HTTPS. The page limit excludes the landing request. Each response has a byte limit, with no retries or HTTP redirects. Use `pages` for native JSON, including partial responses from `fields`, or `read_document` for local JSON.

### Acquisition entry points

The module names below are relative to `orsia_data.acquisition`.

| Module | Selection and transfer |
| --- | --- |
| `atmosphere` | `download_era5` and `download_cams` take retrieval methods from caller-configured CDS and ADS clients. The `cds` extra installs the SDK. |
| `atmosphere` | `download_gfs` and `download_ifs` take explicit forecast selections. `gfs_valid_time` combines a GFS cycle and lead hour. Supply the ECMWF Open Data retrieval method for IFS. |
| `atmosphere` | `download_mipas_profile` selects one of five Oxford MIPAS 2001 files. |
| `imagery` | `CdseClient.stac` and `CdseClient.download_asset` use Copernicus Data Space STAC. For the separate OData UUID workflow, use `search_sentinel2_l2a` and `download_cdse`. |
| `imagery` | `search_earthdata`, `earthdata_links` and `download_earthdata` select and transfer ECOSTRESS or ASTER granules. `EarthdataClient` accepts `EarthdataAuth`. Orsia Data has no local reader for these granules. |
| `terrain` | `download_copernicus_dem` transfers GLO-30 or GLO-90 tiles. |
| `solar` | `download_lisird_solar_irradiance` transfers a TSIS-1 HSRS CSV. |
| `spectroscopy` | `download_hitran_lines` takes one **global** isotopologue ID and a line-centre interval per call. `LineRequest` uses a **molecule-local** ID. `download_mt_ckd_water_continuum` transfers the native AER file. |
| `orbits` | `SpaceTrackClient.download` transfers GP OMM JSON or TLE text. |

### Transfer limits and credentials

Choose a new destination and a byte limit. In `orsia_data.acquisition.transfer`, use `download_file` for an explicit HTTP(S) URL, `download_bearer_file` for authenticated HTTPS or `retrieve_file` for a caller-supplied HTTPS retrieval. Direct transfers limit the bytes read and apply a per-operation socket timeout. SDK wrappers check the completed file size before publication. The SDK controls transfer deadlines.

Transfers publish complete files without replacing existing paths. If a multi-tile DEM transfer fails, earlier tiles can remain. Configure credentials explicitly. Orsia Data does not load `.env` or discover accounts. Restrict bearer credentials to the approved HTTPS hosts and keep credentials and signed URLs out of records.

### Record provenance in the application

- **Acquisition:** retain the provider, dataset, edition or cycle, exact selection and SHA-256 with the native file. A matching digest verifies byte identity against a reference. It cannot establish authenticity, edition, coverage or scientific accuracy.
- **Selection:** record the request and associate it with the input file in the application. Use the returned axes, grids and masks to check the actual coverage. Record subsequent modelling choices separately.

`CdseClient.download_asset`, HITRAN and Space-Track transfers return the path to the native file without writing a receipt. The application can use `orsia_data.acquisition.transfer.file_sha256(path)` to calculate the digest.

HITRAN requests gzip from the fixed-width endpoint used by HAPI and verifies the stream before publishing the decoded `lines.data`, even for a successful empty selection. HAPI generates its header locally. For HITRAN and LISIRD, `current` does not identify a fixed release.

See the [offline receipt examples](../../notebooks/support/README.md). Local fixtures and simulated transfers do not verify live credentials, catalogue availability, provider behaviour or the current LISIRD CSV schema.
