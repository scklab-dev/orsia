# Orsia Geometry

Locate a detector measurement on Earth or transfer measurements to a map. Choose the operation from the spatial information that comes with the data.

| Starting information | What to do |
| --- | --- |
| Exposure time, position and pointing | [Trace a viewing direction](#trace-dated-optical-rays) or [locate a detector coordinate](#geolocation-at-a-known-exposure-time). |
| Latitude and longitude at each pixel centre | [Interpolate at the centres of a new grid](#regrid-a-geolocated-image). |
| Matching pixel coordinates in two images | [Sample one image on the other](#sample-using-a-reference-to-source-pixel-map). |
| Ground polygons for individual reads | [Average values by overlap](#aggregate-by-footprint-overlap) and measure area coverage. |
| Orbital elements or a sampled trajectory | [Predict the position at exposure time](#trajectories-and-dated-frames). You also need the instrument attitude and mounting geometry to predict pointing. |

## Trace dated optical rays

**Example: locate a nadir view.** The instrument is 500 km above the WGS84 equator at zero longitude. In the International Terrestrial Reference Frame (ITRF), the direction towards the ground is negative x. Reversing the direction gives a miss.

```python
import numpy as np
from orsia_foundations.radiometry import PupilRay
from orsia_geometry.geolocation.rays import pupil_ground_contact
from orsia_geometry.geolocation.status import GeolocationStatus

origin = np.array([6878137, 0, 0], dtype=np.float64)
for sign in (-1, 1):
    ray = PupilRay(origin, np.array([sign, 0, 0], dtype=np.float64), "ITRF")
    hit = pupil_ground_contact(ray, surface="ellipsoid")
    print(GeolocationStatus(hit.status.item()).name, hit.ground_llh)
# OK [0. 0. 0.]
# MISS [nan nan nan]
```

The result gives latitude and longitude in radians and ellipsoidal height in metres. Check `status` before reading the coordinates. `MISS` means the ray does not meet the surface. `INDETERMINATE` means the intersection could not be resolved. Missing terrain never triggers a fallback to the ellipsoid.

For directions in the optical frame, import `rays_to_ground` from `orsia_geometry.geolocation.rays`. Supply `directions_i` as `float64` unit vectors of shape `(..., 3)` pointing towards the scene. Set `pose_model` and `surface` for the whole batch. For `times_s`, supply one time or an array broadcastable to the leading axes. Times are elapsed SI seconds from the UTC pose epoch and must lie in its closed validity interval. Geometry places the origin and direction in ITRF at each time and traces the nearest nonnegative contact.

For native read placement, use `sights.locate_centers` with physical pixel addresses, a viewing provider, the camera’s `PoseTrack`, and `terrain.Terrain`. Its ground positions have explicit x/y units and vertical datum; a known horizontal hit may lack altitude. `sights.locate_footprints` traces angular rings over the supplied half-open optical windows. It preserves disjoint contours, distinguishes no opening from an unresolved contour, and rejects a union with holes rather than filling it. Compare the sampled contours after refining the angular and temporal steps when area accuracy matters.

## Geolocation at a known exposure time

Use the same `OpticalPoseModel` from `orsia_geometry.geolocation.pose` and a `DetectorProjection` from [your camera](../orsia-instrument/README.md#geolocate-detector-coordinates) for both mappings. The instrument supplies the exposure times and a nominal or calibrated mapping between continuous `(row, column)` coordinates and optical unit directions. `(0, 0)` is the centre of the first pixel. Supply exposure times in elapsed SI seconds from the pose model's UTC epoch. Finding the acquisition line or exposure time of a pushbroom ground point is a separate operation.

Construct `OpticalPoseModel(validity, pose_at)` when the origin and rotation are already known in ITRF. The callback receives float64 elapsed times `(N,)` and returns origins `(N, 3)` in metres and proper optical-to-ITRF rotations `(N, 3, 3)`. To compose from a trajectory instead, use `OpticalPoseModel.from_platform` with a dated Cartesian trajectory, platform attitude and a fixed `OpticalMount`.

Use `at(t_s)` for one pose or `evaluate(times_s)` for a batch. Both include the endpoints of `validity`. The model satisfies `orsia_foundations.pose.PoseTrack`, so the same instance can supply rays to a radiance field and poses to Geometry. Express directions in the [common optical axes](../orsia-foundations/README.md#optical-axes-and-pupil-pose) and use the pose for the corresponding camera mount.

Import `detector_to_ground` and `ground_to_detector` from `orsia_geometry.geolocation.detector`. Use the same `surface` for both directions. Straight rays exclude atmospheric refraction.

`detector_to_ground(pixels_rc, times_s, *, pose_model, detector, surface)` accepts detector coordinates with shape `(..., 2)`. Supply one time or an array broadcastable to the leading axes. It returns the same `GroundLocations` class as `rays_to_ground`, tracing only supported detector coordinates. Unsupported pixels give `OUT_OF_FIELD`.

`ground_to_detector(latitude_rad, longitude_rad, times_s, *, pose_model, detector, surface)` broadcasts angles and times to a common shape. It finds target heights on the selected surface, converts the targets to ITRF, and projects their optical directions to continuous `(row, column)` coordinates while testing visibility. It returns `DetectorLocations` with `status` on the broadcast axes and `pixels_rc` on the same axes plus a final coordinate axis of length two. `OUT_OF_FIELD` marks an unsupported direction, `OCCLUDED` marks a blocked view, and `INDETERMINATE` marks an unresolved target height, direction or visibility.

Both functions preserve sample order and return `float64` coordinates. Coordinates are NaN wherever the status is not `OK`. A single pixel with shape `(2,)`, or a single ground point given by scalar angles and time, uses the same functions. The returned status is a zero-dimensional array, and the coordinate array has shape `(3,)` or `(2,)`, respectively.

## Invert the physical pushbroom model

`solve_scan_plane_crossing` from `orsia_geometry.geolocation.pushbroom` takes broadcastable WGS84 ground angles in radians, the pose, detector and surface, a fixed physical detector row and its optical-frame unit plane normal, and `scan_interval: TimeInterval`. It must have positive duration and lie within the closed pose validity at the same epoch. Select a single sweep in which the signed projection of the unit target look direction onto the plane normal is continuous and strictly monotone for each target. Multiple crossings and nonplanar rows are outside this model.

The search checks the scan endpoints and refines a bracketed crossing. It verifies visibility and the projected row at the candidate time. If the crossing is nearly tangent, the time can be poorly constrained even for a small projection error.

For broadcast shape `S`, the solver returns `ScanPlaneCrossings` with `status` and float64 `times_s` of shape `S`, and continuous float64 `pixels_rc` of shape `S + (2,)`. `OUT_OF_FIELD` covers no crossing or a detector rejection; `OCCLUDED` covers a blocked view. `INDETERMINATE` also covers missing height, unresolved visibility or row disagreement. The solver uses no native line timing table or crop. Use it for physical prediction and comparison with independently geolocated data. `resample_geolocated_image` uses only the supplied coordinate table.

Use `solve_scan_plane_crossing_at_column` with a wavelength-bound slit projection and a fixed detector column. It applies the same crossing, visibility and detector tolerances to the column and returns the continuous detector row.

## Regrid a geolocated image

**Example: estimate reflectance midway between four centres.** The source product gives geographic coordinates for each centre. The target is a one-cell raster in degrees, centred at 2° E, 45° N. Convert the source angles to radians for `GeolocatedImage2D`.

![Four source centres with reflectances 0.1, 0.2, 0.3 and 0.4 surround the target centre. Each contributes one quarter of the interpolated result, 0.25.](centre-sampling.svg)

```python
import numpy as np
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_geometry.remap.image.geolocated import GeolocatedImage2D
from orsia_geometry.remap.image.resampling import resample_geolocated_image
from orsia_geometry.remap.status import RemapStatus

values = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
lat = np.array([[45.01, 45.01], [44.99, 44.99]], dtype=np.float64)
lon = np.array([[1.99, 2.01], [1.99, 2.01]], dtype=np.float64)
image = GeolocatedImage2D(
    values=values, valid=np.isfinite(values), quantity="reflectance", unit="1",
    latitude_rad=np.deg2rad(lat), longitude_rad=np.deg2rad(lon),
    geolocation_valid=np.isfinite(lat) & np.isfinite(lon),
)
target = RasterGrid("EPSG:4326", (0.02, 0, 1.99, 0, -0.02, 45.01), (1, 1))
result = resample_geolocated_image(image, target, method="bilinear")
assert result.status[0, 0] == RemapStatus.OK
np.testing.assert_allclose(result.values, [[0.25]])
```

Keep `valid` for measured values separate from `geolocation_valid` for positions. A pixel with a known location can still have an unusable measurement. A `GeolocatedImage3D` also requires a vertical reference and finite altitudes at valid locations. Regridding uses only the horizontal coordinates.

`RasterGrid` takes a horizontal coordinate reference system (CRS), a corner transform `(a, b, c, d, e, f)` and a shape `(rows, columns)`. For centre coordinates, add 0.5 to both indices before applying `x = a * column + b * row + c` and `y = d * column + e * row + f`. Use x/y order in the CRS units.

Bilinear interpolation requires all neighbours with nonzero weights to be valid. Nearest sampling selects one native centre, rounding ties towards the larger row or column. Neither method extrapolates across a geolocation gap or averages over area. Use `with_stencils=True` to get the coefficients alongside the raster.

`resample_geolocated_image` and `grid_by_footprint_overlap` return read-only `values` and `status` arrays with `grid.shape` in `(row, column)` order. The raster stores each final value in the source dtype, float32 or float64. To obtain a float64 raster from float32 values, convert the source values to float64 before remapping. `RemapStatus.OK` marks a finite value; all other codes have `NaN`. `RemapStatus` and `GeolocationStatus` are separate enums.

For built-in image methods, `OUT_OF_FIELD` marks no matching source position, including a geolocation gap; `AMBIGUOUS` marks several matching native positions; `INDETERMINATE` marks a coordinate-local CRS transformation failure or an exact polar target; `INVALID_SAMPLE` marks an invalid required neighbour. When the best CRS transformation requires an unavailable PROJ grid, resampling raises `ValueError` with the PROJ diagnostic. With `with_stencils=True`, both built-in methods also return `ImageStencils`. Use `contributors(row, column)` to read the nonzero coefficients actually applied, indexed in native C order. Failed targets have no terms. Image terms have no overlap area.

### Interpret resampling status codes

Choose the enum that belongs to the function that produced the status. The same integer can mean different things in the two modules.

| Module | Operations | Status enum | Array dtype | Code `2` |
| --- | --- | --- | --- | --- |
| `orsia_geometry.remap` | `resample_geolocated_image`, `sample_on_reference`, `grid_by_footprint_overlap` | `remap.status.RemapStatus` | `int8` | `INVALID_SAMPLE` |
| `orsia_geometry.sampling` | `positions_between_grids`, `resample` with `Bilinear`, `Nearest` or `AreaOverlap` | `sampling.SamplingStatus` | `uint8` | `SOURCE_GAP` |

For a `BandImage`, [Observations](../orsia-observations/README.md#change-grids) supplies the values, masks and grids. For an array, call `interpolator.prepare(values, admit=mask)` with the source values and a Boolean mask of the same shape. For `AreaOverlap`, also pass a `RasterGrid` as `target_grid` to `prepare` unless you configured explicit `target_cells`.

Pass the prepared interpolator to `sampling.resample` to get a matrix of values and a flat status vector in C order. Reshape the vector to the matrix shape before indexing it by row and column.

## Sample using a reference-to-source pixel map

After [registration](../orsia-registration/README.md), import `sample_on_reference` from `orsia_geometry.remap.image.resampling`. Call `sample_on_reference(values, valid, source_rc)` with a map from reference pixels to fractional native `(row, column)` positions. Supply `source_rc` of shape `(R, C, 2)` in reference order, with integers addressing native centres. No CRS transformation or inverse map is needed. The function accepts `method="bilinear"` or `method="nearest"` with the same value rules as above, and can retain the exact terms with `with_stencils=True`. `ImageSamples` holds the reference-shaped values and statuses, with `INDETERMINATE` for nonfinite positions and `OUT_OF_FIELD` for finite positions outside the native centre rectangle.

For an explicit target frame, pass an `orsia_geometry.sampling.TargetToSourceMap` to `Bilinear(mapping)` or `Nearest(mapping)`. After preparation, `evaluate` samples target row slices and `coefficients` returns the corresponding nonzero weights as float64 CSR rows. An unadmitted pixel required by a stencil makes the target unavailable; the operation does not substitute neighbours or renormalize the remaining weights.

`orsia_geometry.grids.CenterGrid` stores WGS84 latitude and longitude in degrees. `CenterGrid.from_raster` transforms affine half-pixel centres. `positions_between_grids` inverts the native mesh in a caller-selected horizontal CRS and returns the map and the source geometry mask. Geometry and radiometric admission remain separate. With incomplete source geometry, an unmatched target gives `SOURCE_GAP` because the known mesh cannot establish that the target is outside the full source domain.

## Aggregate by footprint overlap

**Example: average two reads over one 10 m by 10 m cell.** The first footprint covers 25 m² and the second covers the remaining 75 m². Both polygons use east and north in metres relative to the same WGS84 origin.

```python
import numpy as np
from shapely.geometry import box
from orsia_geometry.earth.footprints import FootprintSupport
from orsia_geometry.remap.footprints.gridding import ValuesWithFootprints, grid_by_footprint_overlap
from orsia_geometry.remap.grids.rectilinear import LocalRectilinearGrid

edges = np.array([0, 10], dtype=np.float64)
grid = LocalRectilinearGrid((0.0, 0.0), edges, edges)
footprints = (box(0, 0, 2.5, 10), box(2.5, 0, 10, 10))
radiances = np.array([0.02, 0.04], dtype=np.float64)
valid = np.isfinite(radiances)
source = ValuesWithFootprints(
    quantity="spectral radiance",
    unit="W m^-2 sr^-1 nm^-1",
    values=radiances,
    valid=valid,
    support=FootprintSupport(grid.origin_rad, footprints),
)
field = grid_by_footprint_overlap(source, grid)
np.testing.assert_allclose(field.values, [[0.035]])
```

The mean is `0.25 * 0.02 + 0.75 * 0.04`. If footprints overlap each other, each intersection still contributes to the mean. For coverage, count the shared area only once.

By default, the raw weight of a valid source value is the positive area where its footprint intersects the target cell. Pass `weight=` to replace each raw weight. The callback receives `(row, column, source_index, overlap_m2)` in increasing source index order within each cell. It must return a finite nonnegative number. Zero excludes that source value. Geometry divides each retained weight by the sum of retained weights and computes the resulting weighted mean. This mean does not guarantee conservation of a spatial integral.

| Code | `RemapStatus` | Meaning for footprint overlap |
| --- | --- | --- |
| 0 | `OK` | A value was calculated; the cell can be partially covered. |
| 1 | `NO_COVERAGE` | No source footprint overlaps the cell with positive area. |
| 2 | `INVALID_SAMPLE` | All source values with positive overlap are invalid. |
| 3 | `ZERO_WEIGHT` | Every valid source value with positive overlap has zero weight. |

`grid_by_footprint_overlap` skips footprint unions by default. With `with_stencils=True`, it returns `CellStencils` on the same grid. `covered_area_m2` is the area of the union of the retained intersections inside the cell. It is zero when no source value contributes. `contributors(row, column)` returns `IndexedContribution` records with the applied coefficients, individual overlap areas and flat `source_index` values in increasing C order. Use `np.unravel_index(source_index, stencils.source_shape)` to recover native image coordinates.

`sampling.AreaOverlap` remaps intensive values between nominal `RasterGrid` cells or explicit `footprints.PixelFootprints` in C-order image placement. Pairwise intersection areas set the weights; the union of those intersections measures coverage. A missing admitted footprint can leave a calculable mean with unknown total coverage. Use `compare_footprints` to compare two unions without constructing a raster. Both operations measure planar areas in a caller-selected projected metre CRS. Supply contours within a continuous projection chart.

For two bands with known, positive union areas, `fractions_a_b` gives the common area divided by each band's union area in input order. Different pairs can overlap on different parts of a ground line. To measure [coverage in all eight bands](../orsia-observations/README.md#check-coverage-of-a-ground-line), the Toulouse example intersects the eight band unions with a fixed target in the local east–north plane. The denominator is the area of that target.

## Read a local Copernicus DEM tile

For a local digital elevation model (DEM), [select a window with Orsia Data](../orsia-data/README.md#terrain-heights). Use `orsia-data[terrain]` with a single-band `float32` GLO-30 or GLO-90 GeoTIFF, WGS84 point samples and heights in metres.

`open_copernicus_dem` reports the grid, no-data code and any missing vertical reference. Reading requires EGM2008 height (EPSG:3855). If the tile omits the vertical CRS, verify the [product's vertical reference](https://docs.sentinel-hub.com/api/latest/data/dem/) and metre units before passing `vertical_reference="EGM2008"`. Missing confirmation, conflicting codes or unsupported georeferencing raise `ValueError`. `TerrainTile.vertical_reference` records the geoid. Before using these heights in ray intersection, apply a documented conversion to the required ellipsoidal heights. The reader does not apply a geoid correction.

### Elevation grid and visibility

Import `ElevationGrid` and `TerrainSurface` from `orsia_geometry.earth.terrain`. `ElevationGrid(latitudes_rad, longitudes_rad, heights_m, *, height_ceiling_m)` takes WGS84 geodetic sample axes and ellipsoidal heights in metres, in `(latitude, longitude)` order. Both axes increase; latitude excludes the poles and longitude may use an unwrapped chart across the antimeridian. The grid snapshots its inputs in `float64`. Convert projected coordinates, orthometric heights and nodata sentinels before constructing the grid.

Choose bilinear interpolation when each required cell has four valid corners. Quadratic and cubic interpolation require complete grids with at least three or four points per axis respectively. Splines can overshoot the sampled heights. Check that the chosen model resolves features that could block a view.

Supply an independently justified `height_ceiling_m` for all terrain the sight line could meet, including grid gaps and terrain outside the grid. The ceiling lets the search exclude high portions of the ray without DEM coverage; the maximum of observed samples alone does not bound missing terrain. For bilinear interpolation, the surface uses the grid ceiling. For either spline, the surface ceiling is the larger of the grid ceiling and the largest spline coefficient. This bound can exceed the crest of the fitted surface. The optical origin must lie above the applicable ceiling and at a geocentric radius from 6 million to 1 billion metres. Supported elevations and ceilings are within ±100 km.

`TerrainSurface` reports an unresolved contact if it cannot establish the first hit. A resolved position uses a bracket at most 1 cm wide along the ray. Actual geolocation accuracy also depends on terrain, timing, trajectory, attitude and calibration.

## Trace solar reflection paths in a local scene

In `orsia_geometry.geolocation.paths`, `flat_reflection_paths` uses a plane at the first atmospheric interface. For a varying surface, construct `LocalTerrain` from increasing Cartesian node axes and heights in metres on the `(y, x)` grid. Each rectangle is split on the low-x/low-y to high-x/high-y diagonal. A triangle with a missing vertex does not specify terrain. Supply a ceiling that bounds terrain even in gaps and outside the grid. The atmospheric interfaces enclose the known elevations and extend above this ceiling. `LocalSceneFrame` transforms the ITRF pupil ray into the same Cartesian axes; it does not convert an elevation datum.

`terrain_reflection_paths` determines the first view contact and surface incidence, then tests solar visibility up to the terrain ceiling. Contact on a facet edge has no assigned normal. Unknown terrain in a relevant part of a ray produces an unknown status. The result distinguishes those outcomes from an established shadow or miss. Paths for an illuminated point are split at the supplied atmospheric and horizontal boundaries; an in-atmosphere pupil truncates the view path. Use the [Scene direct field](../orsia-scene/README.md#direct-solar-reflection-on-two-paths) to integrate extinction over the result.

## Local orbital elements

[Select one set of orbital elements](../orsia-data/README.md#orbital-elements) by object and epoch. Use `orsia-data[orbits]` for local OMM JSON or TLE files. The selection returns `SGP4MeanElements` in the True Equator, Mean Equinox (TEME) frame. SGP4-XP is unsupported. Check whether the element epoch is close enough to your exposure for the intended accuracy.

## Trajectories and dated frames

For propagation, import `SGP4Propagator` from `orsia_geometry.orbit.propagation.sgp4` or `NumericalPropagator` from `orsia_geometry.orbit.propagation.numerical`. For a known trajectory use `Ephemeris` from `orsia_geometry.orbit.ephemeris`. Numerical propagation and interpolation use the Geocentric Celestial Reference System (GCRS).

Use `orsia_foundations.time.TimeInterval` for a closed validity interval in SI seconds elapsed from a UTC epoch. `CartesianStates` records an epoch, one geocentric frame, and read-only float64 snapshots: times `(N,)` and positions in metres and coordinate velocities in metres per second `(N, 3)`. A batch does not imply interpolation support.

`SGP4Propagator(elements, validity)` produces native TEME states with WGS72 and AFSPC conventions. It does not use Earth orientation parameters (EOP). It preserves request order and repetitions and rejects requests outside `validity`.

`NumericalPropagator(initial_state, validity)` integrates one GCRS state at `validity.start_s` with the same UTC epoch as `validity`. `OsculatingElements.to_state(epoch, time_s)` can prepare the initial state. The interval must have a finite positive duration and its endpoints must be distinct at the engine's microsecond resolution. Calling the propagator with a float64 time vector interpolates the retained arc in GCRS. It accepts both endpoints, preserves order and repetitions, and returns an empty state batch for an empty request. It does not extrapolate or consult EOPs again.

The force model uses EGM96 with `gravity_degree=4` by default and `gravity_order` equal to the degree if omitted. The supported range is `0 <= order <= degree <= 70`. `use_sun_gravity` and `use_moon_gravity` are independently enabled by default. The model excludes drag, radiation pressure, tides and relativity. `abs_error=1e-6` applies to each component in metres or metres per second, and `rel_error=1e-12` is dimensionless. These are local integrator tolerances, not physical accuracy guarantees. Invalid inputs raise `ValueError`; unavailable required data and engine failures raise `RuntimeError`.

`Ephemeris(samples)` interpolates a single GCRS arc with at least two strictly increasing samples. Cubic Hermite interpolation uses sampled positions and velocities and returns velocity as the derivative of position. It reproduces the nodes, including both endpoints, and does not extrapolate. The caller chooses node spacing for the intended accuracy and keeps distinct arcs separate.

`frame_rotations` and `transform_rays` use SatKit rotations between GCRS, TEME and ITRF at the requested dates. Geometry's `GCRS` maps to SatKit's `GCRF` axes. `transform_states` delegates velocity to SatKit, which includes the Earth-spin term when converting to or from ITRF. The state transform does not use the full time derivative of the rotation. Identity transforms and direct terrestrial poses do not need EOP or load SatKit.

### Earth orientation data

SatKit loads IERS Bulletin A data from `finals2000A.all` on first use and shares the loaded table across the process. Of the readable copies in `satkit.utils.data_search_dirs()`, it selects the one with the most recent observed row. If there is no local copy, it attempts a download unless `SATKIT_OFFLINE=1` is set. `satkit.utils.update_datafiles()` refreshes the auxiliary files and reloads the EOP table after a successful EOP refresh. `SATKIT_DATA` sets the download directory and adds it to the search path.

**Before constructing `NumericalPropagator`**, call `NumericalPropagator.required_eop_interval(validity)` and compare the result with the active table's coverage and the application's acceptance policy. This method reads no data and returns `[start_s - 240, stop_s + 7560]` in seconds from the same UTC epoch. The conservative margin covers SatKit's frame precomputations for RKV98. For example, an observed-only study must have observed coverage through the end of the expanded interval, not just the end of `validity`.

If the policy accepts the interval, construct the propagator with the **original** `validity`. Geometry checks availability through the final table row before integrating, but does not choose the table or decide whether to accept predicted EOPs. Provision SatKit's auxiliary files as well, including JPL DE440 even when both third-body forces are off. For a reproducible batch, select and verify one immutable EOP copy before the first call that can load it, keep that copy visible throughout the batch and do not refresh it in the calculation process. `SATKIT_DATA` does not hide copies in other search directories.

Check dated frame transformations separately, at the dates they actually evaluate. SatKit uses zero EOP before the table or when no table is loaded and holds the last row constant after the table ends. Use `satkit.frametransform.eop_coverage()` or `satkit.frametransform.eop_status(instant)` to enforce the application's coverage policy instead of relying on these fallbacks. Geometry has no per-call EOP table or prediction policy.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
