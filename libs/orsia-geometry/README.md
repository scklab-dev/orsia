# Orsia Geometry

Orsia Geometry propagates Earth orbits, traces dated optical rays and maps between ground and detector coordinates. It also resolves physical pushbroom crossings and remaps geolocated images and footprint polygons without an Instrument or Observations dependency. A standard installation includes [Orsia Foundations](../orsia-foundations/README.md), NumPy, PyProj, SciPy, Shapely and SatKit 0.24.1. Use `orsia-geometry` in dependency declarations; the `orbital` extra has been removed.

For ray tracing and remapping, see the [Geometry class diagram](../../docs/diagrams/geometry-classes.svg).

## Read a local Copernicus DEM tile

Install `orsia-data[terrain]` and import `open_copernicus_dem` and `read_copernicus_dem` from `orsia_data.products.copernicus_dem` for a [GLO-30 Public or GLO-90 digital surface model](https://copernicus-dem-30m.s3.amazonaws.com/readme.html). Supply a local, single-band `float32` GeoTIFF with WGS84 `PixelIsPoint` coordinates, a tie point, pixel scales and elevations in metres. The reader uses Pillow with libtiff. It reads the full-resolution image without downloading or resampling. It supports no additional GDAL scale or offset metadata.

`open_copernicus_dem` reports the grid, no-data code and any missing vertical reference. Reading requires EGM2008 height (EPSG:3855). If the tile omits the vertical CRS, verify the [product's vertical reference](https://docs.sentinel-hub.com/api/latest/data/dem/) and metre units before passing `vertical_reference="EGM2008"`. Missing confirmation, conflicting codes or unsupported georeferencing raise `ValueError`. `TerrainTile.vertical_reference` records the geoid. Before using these heights in ray intersection, apply a documented conversion to the required ellipsoidal heights. The reader does not apply a geoid correction.

`read_copernicus_dem` returns a full `TerrainTile` from `orsia_geometry.terrain`. To request an area, use the opened source’s `elevations` method with closed west, south, east and north bounds in WGS84 degrees. It selects available points within those bounds. The returned `ElevationWindow` stores the requested bounds in `bbox`. Its `tile` contains the cropped grid, heights, vertical reference and validity mask. A request without any point raises `MissingCapability`.

`TerrainTile.grid` is a `RasterGrid` in degrees. Its centres locate the [GeoTIFF point samples](https://docs.ogc.org/is/19-008r4/19-008r4.html), including those on tile edges. `height_m` and `valid` are independent writable `(row, column)` arrays. Nonfinite samples and the `GDAL_NODATA` value have `valid=False` and `height_m=NaN`. The reader retains finite unmasked `float32` heights, including zero and negative elevations.

## Public imports

Import from the public modules below. The package root has no domain re-exports. Importing the root, remapping modules or orbital elements does not load SatKit.

| Module under `orsia_geometry` | Public names |
| --- | --- |
| `earth.ellipsoid` | `WGS84_*`, `intersect_ellipsoid` |
| `earth.geodetic` | `to_geocentric`, `from_geocentric` |
| `earth.projection` | `project_orthographic` |
| `earth.terrain` | `ElevationGrid`, `TerrainSurface` |
| `earth.footprints` | `FootprintSupport`, `ProjectedFootprints` |
| `orbit.elements` | `SGP4MeanElements`, `OsculatingElements` |
| `frames` | `CartesianStates`, `frame_rotations`, `transform_states`, `transform_rays` |
| `orbit.ephemeris` | `Ephemeris` |
| `orbit.propagation.numerical` | `NumericalPropagator` |
| `orbit.propagation.sgp4` | `SGP4Propagator` |
| `geolocation.pose` | `OpticalPoseModel`, `OpticalMount`, `nadir_motion` |
| `geolocation.paths` | `LocalSceneFrame`, `LocalTerrain`, `flat_reflection_paths`, `terrain_reflection_paths` |
| `geolocation.rays` | `GroundLocations`, `pupil_ground_contact`, `rays_to_ground` |
| `geolocation.detector` | `DetectorLocations`, `DetectorProjection`, `detector_to_ground`, `ground_to_detector` |
| `geolocation.pushbroom` | `ScanPlaneCrossings`, `solve_scan_plane_crossing`, `solve_scan_plane_crossing_at_column` |
| `geolocation.status` | `GeolocationStatus` |
| `terrain` | `TerrainTile`, `Terrain`, `GroundHitStatus`, `Wgs84Terrain` |
| `sights` | `LinesOfSight`, `InstrumentViewingGeometry`, `GroundLocations`, `FootprintDiscretization`, `locate_centers`, `locate_footprints` |
| `footprints` | `PixelFootprints`, `PixelFootprintStatus`, `AreaCoverage`, `CoverageStatus`, `compare_footprints` |
| `sampling` | `TargetToSourceMap`, `Bilinear`, `Nearest`, `AreaOverlap`, `resample` |
| `remap.grids.affine` | `RasterGrid`, `raster_cell_indexer` |
| `remap.grids.rectilinear` | `LocalRectilinearGrid`, `GridCell` |
| `remap.raster` | `Raster` |
| `remap.status` | `RemapStatus` |
| `remap.contributions` | `IndexedContribution`, `IdentifiedContribution` |
| `remap.image.geolocated` | `GeolocatedImage2D`, `GeolocatedImage3D` |
| `remap.image.resampling` | `ImageSamples`, `ImageStencils`, `ProjectedInterpolator`, `resample_geolocated_image`, `sample_on_reference` |
| `remap.footprints.gridding` | `ValuesWithFootprints`, `CellStencils`, `grid_by_footprint_overlap` |
| `remap.footprints.overlap` | `OverlapStencil`, `footprint_overlap_stencil` |

## Trace dated optical rays

`rays_to_ground(directions_i, times_s, *, pose_model, surface)` accepts float64 unit directions with shape `(..., 3)`, pointing towards the scene in optical `(x, y, z)` axes. Supply one time or an array broadcastable to the leading axes. Times are elapsed SI seconds from the UTC pose epoch and must lie in its closed validity interval. Geometry places the origin and direction in ITRF at each time and traces the nearest nonnegative contact. Within a batch, rays at the same time share one pose evaluation.

`GroundLocations` preserves ray order and shape: `status` has shape `(...)` and `ground_llh` contains float64 WGS84 coordinates `(..., 3)` in `(latitude rad, longitude rad, ellipsoidal height m)` order. For `"ellipsoid"`, the height is zero. For a `TerrainSurface`, Geometry returns the midpoint of the first-contact bracket, at most 1 cm wide along the ray. `MISS` means that the ray does not meet the selected surface; `INDETERMINATE` means the contact could not be resolved. Both leave coordinates NaN. Missing terrain does not trigger an ellipsoid fallback. For measurements with ground footprints, see [footprint overlap](#aggregate-by-footprint-overlap) and [band placement](../orsia-observations/README.md#band-placement-resampling-and-selection).

Use `pupil_ground_contact(ray, surface=...)` for a single `PupilRay` already in ITRF. It uses the same contact rules and returns a scalar status array and one coordinate triple.

All three geolocation records store `status` as an `int8` array. Use `GeolocationStatus` to interpret a code or compare an array with `GeolocationStatus.OK` to select valid samples. The codes are `OK` (0), `OUT_OF_FIELD` (1), `MISS` (2), `OCCLUDED` (3) and `INDETERMINATE` (4). Only `OK` samples have finite coordinates or crossing times.

For native read placement, use `sights.locate_centers` with physical pixel addresses, a viewing provider, a shared optical-frame `PoseTrack`, and `terrain.Terrain`. Its ground positions have explicit x/y units and vertical datum; a known horizontal hit may lack altitude. `sights.locate_footprints` traces angular rings over the supplied half-open optical windows. It preserves disjoint contours, distinguishes no opening from an unresolved contour, and rejects a union with holes rather than filling it. Compare the sampled contours after refining the angular and temporal steps when area accuracy matters.

## Regrid a geolocated image

`resample_geolocated_image(image, grid)` returns a `Raster[RasterGrid, P]`, where `P` is the dtype of the source values. Use `GeolocatedImage2D[P]` when the product supplies WGS84 latitude and longitude in radians at the native pixel centres. Supply the quantity name, its unit, and aligned `(row, column)` arrays for the values, coordinates and two Boolean masks. `valid` marks valid values and `geolocation_valid` marks usable horizontal positions. The image copies its arrays, preserves their float32 or float64 precision, and marks them read-only.

`GeolocatedImage3D[P]` extends `GeolocatedImage2D[P]` with `altitude_m` and a required `vertical_reference`. Its `geolocation_valid` mask marks valid 3D positions, so altitude must be finite wherever this mask is true. The suffixes describe the coordinates at each pixel centre; both types use `(row, column)` arrays. `resample_geolocated_image` accepts either type and uses the supplied geolocation mask and horizontal coordinates. It does not evaluate terrain or convert a vertical reference.

The target grid validates a two-dimensional horizontal CRS, an affine transform and `(row, column)` dimensions. The affine `(a, b, c, d, e, f)` maps pixel corners to `x = a·column + b·row + c` and `y = d·column + e·row + f`. `resample_geolocated_image` prepares the WGS84 transformation once per call and adds `0.5` to both indices before transforming each target centre. Use x/y order in the CRS's own units.

For a map defined on constant cells, `raster_cell_indexer(grid)` prepares the reverse query. The returned function takes WGS84 latitude and longitude in radians, projects them to the grid CRS and inverts the corner affine. It returns the containing integer `(row, column)` using half-open bounds, or `None` outside the raster or transform domain. For a geographic CRS it keeps a transformed longitude already inside the affine grid. Otherwise it tries equivalent longitudes separated by full turns in the CRS's native units. If several fit, it takes the one closest to the midpoint of the grid's horizontal slice at that latitude, preferring the smaller x on a tie. This selects a coordinate representation; it does not interpolate across raster edges.

For `method="bilinear"` (the default) and `method="nearest"`, Geometry transforms target centres to WGS84 and inverts the bilinear interpolation of latitude and locally unwrapped longitude in each candidate cell with four valid centres. Geolocated edges and individual centres still provide support where a full cell is unavailable. The algorithm does not span a geolocation gap or extrapolate beyond that support. Adjacent valid centres in a cell or edge must span less than half a longitude turn. Exact polar centres have no support in the angular coordinate table.

When the inverse gives one native position, Geometry snaps coordinates within `1e-8` native pixels of integer centres. Bilinear interpolation uses the surrounding native centres. Nearest selects one centre in native pixel coordinates, with ties rounded toward the larger row or column. Both require valid values at all nonzero terms and retain their original weights. These methods estimate values at target centres without area averaging or anti-aliasing.

Both raster remapping operations return read-only `values` and int8 `status` arrays with `grid.shape` in `(row, column)` order. Built-in methods compute weighted values in double precision. The raster stores each final value in the source dtype, float32 or float64. To obtain a float64 raster from float32 values, convert the source values to float64 before remapping. `RemapStatus.OK` marks a finite value; all other codes have `NaN`. `RemapStatus` and `GeolocationStatus` are separate enums.

For built-in image methods, `OUT_OF_FIELD` marks no matching source position, including a geolocation gap; `AMBIGUOUS` marks several matching native positions; `INDETERMINATE` marks a coordinate-local CRS transformation failure or an exact polar target; `INVALID_SAMPLE` marks an invalid required neighbour. When the best CRS transformation requires an unavailable PROJ grid, resampling raises `ValueError` with the PROJ diagnostic. With `with_stencils=True`, both built-in methods also return `ImageStencils`. Use `contributors(row, column)` to read the nonzero coefficients actually applied, indexed in native C order. Failed targets have no terms. Image terms have no overlap area.

To interpolate in the destination CRS, pass a `ProjectedInterpolator` as `method`. Geometry projects the source centres once, preserves their native lattice, and calls the factory with read-only `source_xy` of shape `(R, C, 2)`, `values` and `valid` of shape `(R, C)`. The last coordinate axis is x/y in destination CRS units. Geographic grids use the same longitude branch rule as cell lookup. When no equivalent longitude fits, the factory still receives the representation nearest the horizontal slice midpoint (or the grid centre longitude if there is no slice). Unusable geolocations, including exact poles and coordinate-local projection failures, have NaN positions. The mask is true only at finite projected positions with valid source values. When no such source value exists, Geometry skips construction and marks finite targets `OUT_OF_FIELD`.

The factory returns an evaluator that maps `(N, 2)` finite target x/y coordinates to `(N,)` float32 or float64 values in the source unit. The evaluator defines support across gaps, duplicate positions and CRS seams, and returns NaN for targets it does not support. NaN gives `OUT_OF_FIELD`; a nonfinite target coordinate gives `INDETERMINATE` before evaluation. Geometry rejects `with_stencils=True` for a projected interpolator. Use a built-in method when you need the exact contributors for instrument response or uncertainty calculations.

`target_batch_size` sets the maximum number of target pixels processed per batch. It defaults to 4096 and must be a positive Python integer. A smaller batch reduces temporary work per batch. The output raster and any retained stencils still cover the full target grid.

## Sample using a reference-to-source pixel map

`sample_on_reference(values, valid, source_rc)` takes an existing map from reference pixels to fractional native `(row, column)` positions. Supply `source_rc` of shape `(R, C, 2)` in reference order, with integers addressing native centres. No CRS transformation or inverse map is needed. The function accepts `method="bilinear"` or `method="nearest"` with the same value rules as above, and can retain the exact terms with `with_stencils=True`. `ImageSamples` holds the reference-shaped values and statuses, with `INDETERMINATE` for nonfinite positions and `OUT_OF_FIELD` for finite positions outside the native centre rectangle.

For band processing on an explicit target frame, use `orsia_geometry.sampling.TargetToSourceMap`. A prepared `Bilinear` or `Nearest` interpolator evaluates target row slices and exposes the same nonzero coefficients as float64 CSR rows. An unadmitted pixel required by a stencil makes the target unavailable; the operation does not substitute neighbours or renormalize the remaining weights.

`orsia_geometry.grids.CenterGrid` stores WGS84 latitude and longitude in degrees. `CenterGrid.from_raster` transforms affine half-pixel centres. `positions_between_grids` inverts the native mesh in a caller-selected horizontal CRS and returns the map and the source geometry mask. Geometry and radiometric admission remain separate. With incomplete source geometry, an unmatched target gives `SOURCE_GAP` because the known mesh cannot establish that the target is outside the full source domain.

## Invert the physical pushbroom model

`solve_scan_plane_crossing` takes broadcastable WGS84 ground angles in radians, the pose, detector and surface, a fixed physical detector row and its optical-frame unit plane normal, and `scan_interval: TimeInterval`. It must have positive duration and lie within the closed pose validity at the same epoch. The caller must select a single sweep in which the signed projection of the unit target look direction onto the plane normal is continuous and strictly monotone for each target. Multiple crossings and nonplanar rows are outside this model.

Geometry samples the target height once and evaluates the signed projection at both time bounds. If exactly one endpoint has an absolute residual at most 32 float64 machine epsilons, that endpoint is the candidate. Otherwise a strict sign change between endpoints outside that tolerance starts bisection. The solver accepts an exact zero, or a midpoint with an absolute residual at most `1e-10` in a bracket at most `1e-10 s` wide, with a limit of 128 iterations. An unresolved bracket or two candidate endpoints give `indeterminate`. A candidate passes through the same detector projection and visibility check as `ground_to_detector`. For an otherwise valid projection, the projected row must agree within `1e-7` detector pixels. These thresholds control numerical acceptance; they do not establish timing or geolocation accuracy. A shallow residual near an endpoint can make the time poorly constrained.

For broadcast shape `S`, the solver returns `ScanPlaneCrossings` with `status` and float64 `times_s` of shape `S`, and continuous float64 `pixels_rc` of shape `S + (2,)`. `OUT_OF_FIELD` covers no crossing or a detector rejection; `OCCLUDED` covers a blocked view. `INDETERMINATE` also covers missing height, unresolved visibility or row disagreement. The solver uses no native line timing table or crop. Use it for physical prediction and comparison with independently geolocated data. `resample_geolocated_image` uses only the supplied coordinate table.

Use `solve_scan_plane_crossing_at_column` with a wavelength-bound slit projection and a fixed detector column. It applies the same crossing, visibility and detector tolerances to the column and returns the continuous detector row.

## Aggregate by footprint overlap

`sampling.AreaOverlap` remaps intensive values between nominal `RasterGrid` cells or explicit `footprints.PixelFootprints` in C-order image placement. Pairwise intersection areas set the weights; the union of those intersections measures coverage. A missing admitted footprint can leave a calculable mean with unknown total coverage. Use `compare_footprints` to compare two unions without constructing a raster. Both operations measure planar areas in a caller-selected projected metre CRS. Supply contours within a continuous projection chart.

For two bands with known, positive union areas, `fractions_a_b` gives the common area divided by each band's union area in input order. Different pairs can overlap on different parts of a ground line. To measure [coverage in all eight bands](../orsia-observations/README.md#check-coverage-of-a-ground-line), the Toulouse notebook intersects the eight band unions with a fixed target in the local east–north plane. The denominator is the area of that target.

Independent target-row requests can share a prepared `AreaOverlap`; each request owns its weights, clips and output arrays. Use a provider that is safe to call concurrently before sharing a pose, viewing geometry or terrain provider among independent location requests.

`LocalRectilinearGrid` defines increasing east and north cell edges in metres at an explicit `origin_rad=(latitude_rad, longitude_rad)` on WGS84. The origin must be nonpolar and longitude must be in `[-π, π)`. For planar distances and areas, `project_orthographic(ground, origin_rad=…)` projects finite geodetic points on the origin-facing hemisphere, using the zero-height ellipsoid.

`ProjectedFootprints` stores polygons by source ID and records their common `frame`. The frame is either the `project_orthographic` origin tuple or an identifier for a projected coordinate system supplied by the caller. Coordinates are `(x, y)` in metres. Geometry compares identifiers exactly; it does not resolve them, convert coordinates or check that the caller used the declared system.

`footprint_overlap_stencil(source, footprint=…, frame=…, valid_source_ids=…)` returns an `OverlapStencil` for one target polygon in the source frame. The stencil requires only footprints and valid source IDs. It reports `RemapStatus.OK`, `NO_COVERAGE` or `INVALID_SAMPLE`. Each `IdentifiedContribution` records a `source_id`, a normalized coefficient and an individual overlap area. The contributions follow source polygon order. `covered_area_m2` is the union area of the retained intersections, or zero when no source contributes.

`grid_by_footprint_overlap(source, grid, *, weight=None, with_stencils=False, target_batch_size=1024)` takes one `ValuesWithFootprints[P]` and returns one `Raster[LocalRectilinearGrid, P]` with the same value dtype. For one image band, pass values, validity and footprints with their native `(row, column)` shape. For a series of independent reads, pass one-dimensional inputs in read order. The footprint polygons specify the ground area of each pixel or read.

`ValuesWithFootprints` holds a scalar quantity, its unit, a float32 or float64 value array, a boolean validity mask, and `FootprintSupport` in the frame at `grid.origin_rad`. All three arrays must have the same shape. `FootprintSupport` accepts an object array, a tuple of read slots or a tuple of image rows, and stores a read-only object array. Use `None` for a missing footprint without changing radiometric validity. Valid values must be finite even when their footprint is missing. `ValuesWithFootprints` copies the mask and borrows the values. Keep the shape and dtype of the values fixed and keep the values unchanged during regridding.

```python
source = ValuesWithFootprints(
    quantity="spectral radiance",
    unit="W m^-2 sr^-1 nm^-1",
    values=radiances,
    valid=valid,
    support=FootprintSupport(grid.origin_rad, footprints),
)
field = grid_by_footprint_overlap(source, grid)
```

By default, the raw weight of a valid source value is the positive area where its footprint intersects the target cell. Pass `weight=` to replace each raw weight. The callback receives `(row, column, source_index, overlap_m2)` in increasing source index order within each cell. It must return a finite nonnegative number. Zero excludes that source value. Geometry divides each retained weight by the sum of retained weights and computes the resulting weighted mean. This mean does not guarantee conservation of a spatial integral.

| Code | `RemapStatus` | Meaning for footprint overlap |
| --- | --- | --- |
| 0 | `OK` | A value was calculated; the cell can be partially covered. |
| 1 | `NO_COVERAGE` | No source footprint overlaps the cell with positive area. |
| 2 | `INVALID_SAMPLE` | All source values with positive overlap are invalid. |
| 3 | `ZERO_WEIGHT` | Every valid source value with positive overlap has zero weight. |

`grid_by_footprint_overlap` skips footprint unions by default. With `with_stencils=True`, it returns `CellStencils` on the same grid. `covered_area_m2` is the area of the union of the retained intersections inside the cell. It is zero when no source value contributes. `contributors(row, column)` returns `IndexedContribution` records with the applied coefficients, individual overlap areas and flat `source_index` values in increasing C order. Use `np.unravel_index(source_index, stencils.source_shape)` to recover native image coordinates.

`target_batch_size` is a positive Python integer that limits the number of target cells processed per batch. Changing it does not change the result. It does not bound the number of candidate overlaps for an individual cell.

## Local orbital elements

Install `orsia-data[orbits]` and use `orsia_data.products.orbits`. Its `read_orbital_elements` function decodes an existing general perturbations (GP) file in Orbit Mean-Elements Message (OMM) JSON or numeric-catalogue two-line element set (TLE) format. Use `parse_orbital_elements` to decode bytes directly. To inspect and select local records, use `open_orbits`. Its `orbital_elements` method selects one NORAD identity in a closed UTC epoch window. It raises `MissingCapability` on no match and `AmbiguousSelection` on multiple matches. The method returns the matching `SGP4MeanElements` directly. The application owns the acquisition receipt and verifies the requested IDs and history interval. See the [offline Space-Track import example](../../notebooks/support/README.md).

The reader and parser return SGP4 mean elements in the Earth-centred True Equator, Mean Equinox (TEME) frame. Both reject SGP4-XP, including OMM `EPHEMERIS_TYPE` values numerically equivalent to `4`. Reading local elements uses no provider access or native evaluation. The caller selects the applicable elements and decides their acceptable prediction age.

## Trajectories and dated frames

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

## Geolocation at a known exposure time

Use the same `OpticalPoseModel` from `geolocation.pose` and `DetectorProjection` for both mappings. The instrument supplies the exposure times and a nominal or calibrated mapping between continuous `(row, column)` coordinates and optical unit directions. `(0, 0)` is the centre of the first pixel. Supply exposure times in elapsed SI seconds from the pose model's UTC epoch. Finding the acquisition line or exposure time of a pushbroom ground point is a separate operation.

Construct `OpticalPoseModel(validity, pose_at, optical_frame=frame)` when the origin and rotation are already known in ITRF. The callback receives float64 elapsed times `(N,)` and returns origins `(N, 3)` in metres and proper optical-to-ITRF rotations `(N, 3, 3)`. To compose from a trajectory instead, use `OpticalPoseModel.from_platform` with a dated Cartesian trajectory, platform attitude, fixed `OpticalMount` and the input optical frame of the mount. If `P` is platform-to-trajectory rotation, `I` is optical-to-platform rotation and `T` is trajectory-to-ITRF rotation, the optical origin is `T @ (r + P @ d)` and the rotation is `T @ P @ I`. The sources must agree on epoch, times and frame. Geometry does not apply datum-realization, geoid or displacement corrections.

Use `at(t_s)` for one pose or `evaluate(times_s)` for a batch. Both include the endpoints of `validity`. The model satisfies `orsia_foundations.pose.PoseTrack`, so the same instance can supply rays to a radiance field and poses to Geometry. Reuse the `OpticalFrame` instance when declaring directions in the pose's optical frame.

`geolocation.pose.nadir_motion(pose_track, interval)` returns the WGS84 ellipsoidal height of the pupil in metres and the estimated speed of its nadir point in m/s at the interval midpoint. Supply a positive-duration `TimeInterval` within the ITRF track validity at the same epoch. The function samples the pupil positions 0.05 s before and after the midpoint, using the interval endpoints for shorter passages. It projects each position to zero ellipsoidal height at the same geodetic latitude and longitude. The speed estimate divides the chord length between these points by the elapsed time. Use this estimate for smooth motion with negligible curvature and speed change over the sampling interval. Optical rotations do not affect the result.

`detector_to_ground(pixels_rc, times_s, *, pose_model, detector, surface)` accepts detector coordinates with shape `(..., 2)`. Supply one time or an array broadcastable to the leading axes. It returns the same `GroundLocations` class as `rays_to_ground`, tracing only supported detector coordinates. Unsupported pixels give `OUT_OF_FIELD`.

`ground_to_detector(latitude_rad, longitude_rad, times_s, *, pose_model, detector, surface)` broadcasts angles and times to a common shape. It finds target heights on the selected surface, converts the targets to ITRF, and projects their optical directions to continuous `(row, column)` coordinates while testing visibility. It returns `DetectorLocations` with `status` on the broadcast axes and `pixels_rc` on the same axes plus a final coordinate axis of length two. `OUT_OF_FIELD` marks an unsupported direction, `OCCLUDED` marks a blocked view, and `INDETERMINATE` marks an unresolved target height, direction or visibility.

Both functions preserve sample order and return `float64` coordinates. Coordinates are NaN wherever the status is not `OK`. A single pixel with shape `(2,)`, or a single ground point given by scalar angles and time, uses the same functions. The returned status is a zero-dimensional array, and the coordinate array has shape `(3,)` or `(2,)`, respectively.

The forward and inverse mappings accept the same surface choices as `rays_to_ground`. Use the same surface for both directions to compute target heights and visibility consistently. For already constructed ITRF rays, `intersect_ellipsoid` returns the nearest nonnegative hit on WGS84. A miss has a false mask and NaN coordinates. These calculations use straight rays and exclude atmospheric refraction.

Implement `DetectorProjection.pixels_to_directions` and `DetectorProjection.directions_to_pixels` with flat `float64` sample arrays and one time per sample. Return `OpticalDirections` and `DetectorCoordinates`, respectively. Import both types from [`orsia_foundations.detector_mapping`](../orsia-foundations/README.md#detector-mapping-samples). Result row `k` corresponds to input row `k` and `times_s[k]`. Geometry uses the Boolean `valid` mask of shape `(N,)` and ignores the values in rows where it is false. A false entry gives `out_of_field`; ground visibility is evaluated separately.

Each detector mapping calls the corresponding detector method at most once and shares the pose evaluation among samples with identical times. Terrain calculations run in batches, with a separate near-to-far search for each ray.

For standalone coordinate conversion, use `earth.geodetic.to_geocentric(latitude, longitude, height)` on broadcastable NumPy coordinates and `earth.geodetic.from_geocentric(xyz)` on Cartesian arrays with shape `(..., 3)`. Both return `float64` arrays with coordinate components on the final axis. The conversions use the WGS84 ellipsoid and do not transform between terrestrial datum realizations.

### Elevation grid and visibility

`ElevationGrid(latitudes_rad, longitudes_rad, heights_m, *, height_ceiling_m)` takes loaded WGS84 geodetic sample axes and ellipsoidal heights in metres, in `(latitude, longitude)` order. Both axes increase; latitude excludes the poles and longitude may use an unwrapped chart across the antimeridian. The grid snapshots its inputs in `float64`. Convert projected coordinates, orthometric heights and nodata sentinels before constructing the grid.

Use `heights_at(latitudes_rad, longitudes_rad, *, method="linear")` to sample heights at broadcastable angles in radians. The method returns `float64` heights with the broadcast shape, including a zero-dimensional array for scalar angles. After mapping longitude to the grid chart, an exact node returns its stored height, including NaN at a nodata node. A coordinate outside the grid returns NaN. The method does not extrapolate or snap coordinates to nodes.

- `method="linear"` is the default. For a query between nodes, it uses the four corners of the selected cell. An internal grid line selects the higher-index cell; a final grid line selects the final cell. A nodata corner yields NaN.
- `method="quadratic"` selects a biquadratic spline and requires at least three nodes on each axis. `method="cubic"` selects a bicubic spline and requires at least four. For in-grid queries other than exact nodes, SciPy's `RectBivariateSpline` fits the full grid with degree two or three on each axis. Any nodata in the grid makes this fit raise `ValueError`, even when the query lies in a complete cell. Calls that request only exact nodes or points outside the grid do not fit a spline. Either spline can take values outside the range of the samples. Batch off-node queries together to reuse one spline fit within the call.

For geolocation, choose `"bilinear"`, `"quadratic"`, or `"cubic"` with the `interpolation` keyword of `TerrainSurface`. The surface shares the immutable `ElevationGrid` and can be reused across ray operations. All methods leave terrain outside the grid unsupported. An unknown `interpolation` value raises `ValueError`.

- `interpolation="bilinear"` is the default. Each evaluated cell, including the selected target cell in the inverse mapping, requires four valid corners.
- `interpolation="quadratic"` and `interpolation="cubic"` fit the corresponding point-sampling spline once at construction. Construction raises `ValueError` if either axis has too few nodes for the selected degree, the grid contains nodata, the coefficients are nonfinite or outside ±100 km, or the angular derivatives have nonfinite coefficients.

The caller supplies an independently justified `height_ceiling_m` for all terrain the sight line could meet, including grid gaps and terrain outside the grid. The ceiling lets the search exclude high portions of the ray without DEM coverage; the maximum of observed samples alone does not bound missing terrain. For bilinear interpolation, the surface uses the grid ceiling. For either spline, the surface ceiling is the larger of the grid ceiling and the largest spline coefficient. This bound can exceed the crest of the fitted surface. The optical origin must lie above the applicable ceiling and at a geocentric radius from 6 million to 1 billion metres. Supported elevations and ceilings are within ±100 km.

The search considers nearer ray intervals first. For each interval it bounds the ray's ellipsoidal height and angular footprint. Bilinear height bounds come from the corners of each cell rectangle clipped to the footprint. For either spline, the search starts from the spline value at the midpoint of each clipped knot rectangle. It bounds the height change along each axis by multiplying the rectangle's half-width in that axis by the largest absolute coefficient of the corresponding derivative spline active on that rectangle. The search excludes an interval only when the ray's lower height bound exceeds the terrain's upper bound. It subdivides intervals that it cannot exclude and returns a first-contact bracket at most 1 cm wide when it establishes contact. The forward operation returns the ray midpoint of that bracket. The inverse operation reports occlusion when the entire bracket precedes the target by more than 1 cm and visibility when the bracket lies within 1 cm of the target. Unresolved grazing contacts, insufficient terrain support (including a footprint that reaches an unsupported edge) and exhausted subdivision return `indeterminate`.

The bracket width is a numerical range tolerance for the supplied grid. Detector coordinates can be fractional; their physical accuracy also depends on the terrain, timing, trajectory, attitudes and instrument calibration. The test suite checks both mappings against independent synthetic references and includes a narrow ridge that blocks a detector-supported target.

### Trace solar reflection paths in a local scene

`flat_reflection_paths` uses a plane at the first atmospheric interface. For a varying surface, construct `LocalTerrain` from increasing Cartesian node axes and heights in metres on the `(y, x)` grid. Each rectangle is split on the low-x/low-y to high-x/high-y diagonal. A triangle with a missing vertex does not specify terrain. Supply a ceiling that bounds terrain even in gaps and outside the grid. The atmospheric interfaces enclose the known elevations and extend above this ceiling. `LocalSceneFrame` transforms the ITRF pupil ray into the same Cartesian axes; it does not convert an elevation datum.

`terrain_reflection_paths` determines the first view contact and surface incidence, then tests solar visibility up to the terrain ceiling. Contact on a facet edge has no assigned normal. Unknown terrain in a relevant part of a ray produces an unknown status. The result distinguishes those outcomes from an established shadow or miss. Paths for an illuminated point are split at the supplied atmospheric and horizontal boundaries; an in-atmosphere pupil truncates the view path. Use the [Scene direct field](../orsia-scene/README.md#direct-solar-reflection-on-two-paths) to integrate extinction over the result.

### Removed imports

The top-level `los`, `rays` and `attitude` modules are retired, along with `frames.LocalCartesianFrame`, the local surface projection, sphere and standalone visibility helpers, and the old local terrain and layer-path operations. Use the paired geolocation operations for dated calibrated rays and terrain visibility. The local reflection path API above has its own explicit Cartesian frame and boundaries.
