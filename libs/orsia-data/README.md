# Orsia Data

Read an atmospheric profile at a site, extract a band from a satellite image or select samples from a spectrum. Readers work offline. If you already have the product, go straight to the [quantity you need](#choose-a-quantity). Otherwise, [find or download a product](#acquire-a-product) first.

To try the library without external data, [query an in-memory profile](#use-a-profile-in-memory) or [select wavelengths from a small CSV](#solar-irradiance). To adapt a file example, change both the path and the selection to match your product.

## Choose a quantity

Use Python 3.14 and install the [extra](pyproject.toml) for your data, such as `orsia-data[weather]`. To run from a source checkout, follow the [setup instructions](../../DEVELOPMENT.md#environment).

| Task | Local input | Extra |
| --- | --- | --- |
| [Sample temperature and humidity](#atmospheric-profiles) | ERA5 NetCDF4, GFS GRIB2 or IFS GRIB2 | `weather` |
| [Read reflectance and check the mask](#surface-reflectance) | Sentinel-2 L2A SAFE directory | `imagery` |
| [Select a wavelength interval](#solar-irradiance) | LISIRD CSV | `solar` |
| [Read point heights](#terrain-heights) | Copernicus GeoTIFF | `terrain` |
| [Select lines or water continuum data](#spectral-lines-and-water-continuum) | HITRAN line list or MT_CKD reference | `spectroscopy` |
| [Read fixed layer cross sections](#fixed-layer-cross-sections) | Normalized NPZ and layer interface heights | `spectroscopy` |
| [Find orbital elements by object and epoch](#orbital-elements) | GP OMM JSON or TLE | `orbits` |

Check the returned grid, mask or sample coordinates before using the values. A successful request can cover only part of the desired interval. If a reader rejects the request, [check the reason](#handle-selection-errors) before changing the selection.

## Atmospheric profiles

### Use a profile in memory

**Example: report the temperature at the largest pressure in the profile.** Start with two synthetic levels. The same `report_temperature` function can then read a local file.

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
report_temperature(source, time, site)
```

The example prints `100000.0 Pa 290.0 K`. The source requires a timezone-aware `valid_time` and a [GeographicPoint](../orsia-foundations/README.md#geographic-points) as `location`. It compares times in UTC and longitudes modulo 360°.

`PressureProfile` stores three read-only vectors of the same length and precision (`float32` or `float64`). Pressure decreases from bottom to top, so index 0 gives the highest pressure in the profile. That level can differ from the ground pressure. Specific humidity is the mass of water vapour per unit mass of moist air, in kg/kg.

### Change the source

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

Import readers from `orsia_data.products.atmosphere`. To reuse a sample in memory, choose the corresponding fixed source from `orsia_data.sources.atmosphere`. Requests outside the fixed sample’s coverage raise `MissingCapability`.

| Quantity | Reader | Request |
| --- | --- | --- |
| Surface pressure or geopotential | `ERA5SurfaceSource` or `FixedSurfaceSource` | `surface_field(valid_time=..., location=..., quantity=...)` for `SurfaceQuantity.PRESSURE` (Pa) or `SurfaceQuantity.GEOPOTENTIAL` (m²/s²) |
| Gas profile | `EGG4Source` or `FixedCompositionSource` | `composition_profile(valid_time=..., location=..., species=...)` returns a `PressureGasProfile` for the requested gas on pressure levels |
| Column optics | `CAMSOpticsSource` or `FixedColumnOpticsSource` | `column_optics(quantity=..., valid_time=..., wavelength_nm=...)` for a masked grid at one UTC instant and wavelength |
| Gases by altitude | `RFMSource` or `FixedAltitudeSource` | `altitude_reference(species=...)` returns an `AltitudeReference` with all altitude levels and the required gases |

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

Use `product.read_band("B04")` for the whole band. For a window, specify zero-based slices with an exclusive stop and step 1. The reader rejects empty windows, negative indices and windows that extend outside the band. The JPEG 2000 decoder can load the entire selected image even for a small window.

![The upper-left six cells of the native grid red.metadata.grid form the two-row, three-column window red.grid.](diagrams/surface-reflectance.svg)

`red.grid` locates the returned pixels. `red.metadata.grid` describes the whole band. To cover a geographic area, convert its bounds to pixel indices on each band's native grid and check coverage before reading. Bands can have different pixel sizes.

`red.reflectance` contains dimensionless `float32` values in `(row, column)` order. Missing and saturated pixels have `NaN` values and `False` in `red.valid`. The mask does not exclude clouds. Valid values can fall outside [0, 1].

For simulated bands, construct `SurfaceReflectanceBand` from `orsia_data.sources.reflectance` with `reflectance`, `valid` and `grid`. The band retains the supplied arrays. Product `metadata` is optional. Without it, `band.band` returns `None`.

[Orsia Scene](../orsia-scene/README.md#surface-reflectance) requires `band.spectral_response` for reconstruction. For a simulated band, pass a `BandResponse` from `orsia_foundations.bands` as `spectral_response`. For Sentinel-2, supply the `responses` mapping by band identifier when opening the product. The reader copies the responses at that point. Each band holds a read-only copy on its vacuum wavelength grid in nm, or `None` if no response was supplied. The application checks which calibration applies. A central wavelength alone does not specify the response shape.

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

![The file contains 500, 501 and 502 nm. Of the samples in the file, only 501 and 502 nm fall in the requested interval from 501 to 505 nm.](diagrams/solar-irradiance.svg)

`open_lisird` returns `SolarSamples` with the full spectrum. `SolarSelection` contains only the samples in the closed interval. Selection does not interpolate or scale the irradiance for distance.

Check `selection.spectrum.wavelengths_nm` before using the result. If your calculation needs data through 505 nm, this file stops 3 nm too early. Irradiance and its uncertainty are in W m⁻² nm⁻¹. A missing reference distance, a missing required uncertainty column or an interval with no samples raises `MissingCapability`.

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

By default, `open_hitran` selects records matching the declared molecule, local isotopologue and closed interval from a larger file. To check a file that should contain only those records, pass `require_matching_records=True`. A different molecule or isotopologue, or a centre outside the declared interval, then raises `InconsistentProduct`. This check cannot detect missing lines.

`LineCatalogue.spectral_lines` returns a `SpectralLineTable` with all centres in the requested closed interval. An interval within the declared coverage can contain zero lines. An interval outside that coverage raises `MissingCapability`.

For the water continuum, use `open_mt_ckd` from the same product module with the valid temperature range in `temperature_range_k`. Its `water_continuum(interval_cm1)` method returns a `WaterContinuumReference` with the knots required for interpolation. The application verifies and records the HITRAN and MT_CKD editions. For local HAPI partition tables, install the `tips` extra. See [Orsia Spectroscopy](../orsia-spectroscopy/README.md) for use of these references.

## Fixed layer cross sections

Use `read_cross_section_table` from `orsia_data.products.spectroscopy` to read a normalized NPZ file without pickle. Supply `species`, `isotopologue` (`None` for the whole gas) and `kind` (`"cross_section"` or `"continuum_excluding_lines"`). The file must contain these arrays:

| NPZ key | Shape | Unit |
| --- | --- | --- |
| `wavenumbers_cm1` | `(point,)` | cm⁻¹ |
| `temperature_k` | `(layer,)` | K |
| `pressure_pa` | `(layer,)` | Pa |
| `cross_sections_m2_per_molecule` | `(layer, point)` | m² per molecule |

The file does not specify the layer geometry. Pass `height_edges_m` separately as an increasing vector of `layer + 1` interface heights in metres, bottom first, in the file's layer order. Its dtype (`float32` or `float64`) sets the precision of the returned `LayerCrossSections`. The reader retains the tabulated temperatures and pressures without interpolation. Check that the layers and conditions match before [using a fixed table in Radiative](../orsia-radiative/README.md#prepare-optical-depths-and-irradiance).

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

For online searches, `StacClient.search` accepts catalogue filters. Set page and response size limits. Use `pages` for native JSON, including partial responses. Resolve relative asset paths against the local Item path or its unique online `self` link. Supply `document_url` if the base is unknown.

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

Keep the product edition, selection and any conversions with your analysis. Use `orsia_data.acquisition.transfer.file_sha256(path)` to check whether two runs used the same file. A file digest cannot establish coverage or identify the release behind a provider’s `current` label.

[Orsia libraries](../../README.md#libraries)
