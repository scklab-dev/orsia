# Orsia Geometry

To follow a line of sight on Earth, choose a `Platform` trajectory and pointing law. The `OpticalMount` fixes the pupil position and optical axes relative to that platform. With the resulting pose you can locate a ray at a given time or find when its ground contact has travelled a given distance.

![The platform and mount supply one optical pose model. Both rays_to_ground and ground_travel_clock use that model.](diagrams/optical-pose.svg)

| Result | Operation |
| --- | --- |
| Platform position and velocity at exposure time | [Propagate a TLE with SGP4](#local-orbital-elements) or [integrate an orbit from an initial state](#numerical-propagation). |
| Camera position and orientation at exposure time | [Choose the platform pointing](#choose-platform-pointing) and apply the camera mount. |
| Ground contact of an optical direction | [Trace a ray](#geolocation-at-a-known-exposure-time) with `rays_to_ground`. |
| Time to travel a given distance on WGS84 | [Follow the ground contact](#measure-ground-travel) with `ground_travel_clock`. |
| Ground point seen by a detector coordinate | [Supply a detector projection](reference.md#geolocation-at-a-known-exposure-time) to `detector_to_ground`. |
| Detector coordinate or time of passage over a site | [Project the site or solve for a scan crossing](#find-a-detector-coordinate-or-crossing-time). |
| Physical pixel centres or areas observed during exposure | [Locate centres or footprints](#compare-ground-coverage) with `sights`. |
| Area observed by both bands | [Compare footprint unions](#compare-ground-coverage) with `compare_footprints`. |
| Measurements on a map or another image | [Choose a resampling method](#transfer-measurements-to-a-grid). |

## Build a platform trajectory

For geolocation, supply a function that returns the platform position and velocity at the requested times. Both propagators below provide this function. Run the Python blocks in order in the [workspace environment](../../DEVELOPMENT.md#environment). The first block needs no external files. The later blocks use Earth orientation data to locate the ray on Earth.

### Local orbital elements

**Example: propagate a two-line element set (TLE) with SGP4.** This synthetic TLE defines the orbit at 2026-01-01 00:00:00 UTC. Use that epoch as the origin of a 10 s acquisition. The three sample times are elapsed SI seconds from the epoch.

```python
import numpy as np
from orsia_data.products.orbits import parse_orbital_elements
from orsia_foundations.time import TimeInterval
from orsia_geometry.orbit.propagation.sgp4 import SGP4Propagator

tle = b"""1 25544U 98067A   26001.00000000  .00000000  00000-0  00000-0 0  9999
2 25544  51.6000  10.0000 0001000  20.0000  30.0000 15.50000000123457"""
(elements,) = parse_orbital_elements(tle, format="tle")
validity = TimeInterval(elements.epoch, 0, 10)
trajectory = SGP4Propagator(elements, validity)

times_s = np.array([4, 5, 6], dtype=np.float64)
states = trajectory(times_s)
print(states.frame, states.positions_m[1].round(), states.velocities_m_s[1].round(1))
```

At 5 s, the position is approximately `(3710206, 3948947, 4090871)` m and the velocity is `(-6336.8, 1968.5, 3836.9)` m/s in the True Equator, Mean Equinox (TEME) frame. Each array has one `(x, y, z)` row per requested time. Pass **`trajectory`** to `Platform`. The three rows in `states` alone cannot supply the intermediate times a scan can request.

For a file containing one TLE, use `(elements,) = read_orbital_elements(path, format="tle")` from `orsia_data.products.orbits`. Preserve the fixed columns and checksums. For a catalogue, [select one record by object and epoch](../orsia-data/README.md#orbital-elements). The `validity` interval sets the times you can request. Assess separately whether the [element epoch](reference.md#local-orbital-elements) is close enough to the acquisition for your accuracy needs.

## Choose platform pointing

[`Platform`](reference.md#optical-pose) combines a trajectory and **one** source of orientation. Express times in elapsed SI seconds from the same UTC epoch, within the closed validity interval of the pose.

- **Recorded attitude:** pass `attitude=` with a function that returns a rotation from platform axes to the trajectory frame at each requested time. Interpolate the attitude to the exposure times if necessary.
- **Simulated pointing:** pass `pointing=` with one of the following laws from `orsia_geometry.geolocation.pointing`.

| Objective | Law | Target of the platform +Z axis |
| --- | --- | --- |
| Follow the ground track | `Nadir()` | The foot of the WGS84 ellipsoid normal through the current platform position. |
| Track a fixed site | `StareAt(site_itrf_m)` | A fixed position in the International Terrestrial Reference Frame (ITRF), in metres. |
| Slow the motion of the target along the track | `AlongTrackScan(speed_ratio, reference_time_s)` | The nadir point at a rescaled time. |

At exposure time `t`, the scan targets the nadir point at `r + speed_ratio * (t - r)`, where `r` is the reference time within `validity`. The platform stays at its position at `t`. Choose `speed_ratio` between `0` (hold the reference point fixed) and `1` (follow the current nadir), inclusive.

![For an exposure after the reference time, all three choices of platform +Z start at the same position. An intermediate speed ratio aims between the reference and current nadir points along the track.](diagrams/along-track-scan.svg)

SGP4 needs no Earth orientation parameters (EOP) to produce TEME states. The platform needs them to convert those states to ITRF for pointing. This example requires observations over the whole acquisition. Geometry can download missing data on first use. For an offline run, [prepare the files and disable downloads](reference.md#earth-orientation-data) before querying coverage.

```python
from orsia_geometry.geolocation.pointing import Nadir
from orsia_geometry.geolocation.pose import OpticalMount, Platform
from orsia_geometry.orbital_data import eop_coverage

observed = eop_coverage(validity.epoch, allow_predictions=False)
if not observed.contains(validity):
    raise RuntimeError("Observed EOP required throughout the acquisition")

platform = Platform(trajectory, pointing=Nadir())
mount = OpticalMount(
    offset_p_m=np.zeros(3, dtype=np.float64),
    optical_to_platform=np.eye(3, dtype=np.float64),
)
pose = platform.optical_pose(mount)
```

## Verify platform motion

For [observation planning](../orsia-instrument/README.md#predict-an-observation), supply `Platform.agility` and an initial `PlatformState`. Import the limits, states, profiles and `check_platform` from `orsia_geometry.geolocation.agility`. The checker uses the nominal law without jitter. A missing model or state leaves the check `unverified` unless a violation is established. An empty command has no final state.

`PlatformAgility` limits roll, pitch and yaw relative to simultaneous nadir in radians, using intrinsic ZYX rotations. Rate and acceleration limits apply to absolute components relative to GCRS on platform XYZ axes, in rad/s and rad/s². Use the same UTC epoch for availability, the optional `Slew` and the integration interval. A supplied slew starts at availability. At both joins the attitude matrices and body rates must match within an absolute tolerance of `1e-12` per entry. The tracking time before the first integration must reach `settling_time_s`, unless the initial state already follows the law and is settled.

The `profile` callback receives the platform law and each closed phase interval. Supply `MotionProfile.derivatives` for that law, including the endpoints. `times_s` adds regime boundaries and interior extrema. Set `exhaustive` only when the model guarantees continuous joins and complete extrema. Alternatively, supply guaranteed `MotionBounds`. The checker tests endpoints and supplied times against inclusive limits. A violation gives `failed`. Conforming samples without a guarantee, or an enclosure extending beyond the limits, leave the interval `unverified`. Only `passed` provides a chainable final state at the last integration end.

For ground speed, `geolocation.travel.ground_speeds` uses the angular velocity relative to **ITRF**. At the first ray contact it computes the rigid velocity due to platform translation and rotation. It then adjusts the range rate so the contact velocity lies in the WGS84 tangent plane. The simultaneous nadir velocity follows from the east and north velocities of the platform origin and the two local curvature radii. A missed or grazing ray provides no speed guarantee.

## Geolocation at a known exposure time

The pupil coincides with the platform origin and the optical axes align with the platform axes. The optical +Z ray therefore points at nadir. Trace this ray at the three times defined above. Each row of `directions_i` is a unit vector in optical axes.

```python
from orsia_geometry.geolocation.rays import rays_to_ground
from orsia_geometry.geolocation.status import GeolocationStatus

direction_i = np.array([0, 0, 1], dtype=np.float64)
directions_i = np.broadcast_to(direction_i, (times_s.size, 3))
hit = rays_to_ground(directions_i, times_s, pose_model=pose, surface="ellipsoid")
assert np.all(hit.status == GeolocationStatus.OK)
print(hit.ground_llh[1])  # Latitude and longitude in radians, height in metres at 5 s
```

Check the status before using `ground_llh`. `MISS` means the ray misses the surface and `INDETERMINATE` means Geometry could not resolve the contact. An `OK` result gives the first contact, which can lie in front of the intended site. For a detector coordinate, `detector_to_ground` first requests a direction from the supplied projection. It marks unsupported coordinates `OUT_OF_FIELD`. See [the mounted camera example](../orsia-instrument/README.md#point-a-pixel-at-a-site) to trace an off-centre pixel.

## Measure ground travel

Use `ground_travel_clock` and `projected_separation_m` from [`orsia_geometry.geolocation.travel`](src/orsia_geometry/geolocation/travel.py) with an ITRF `PoseTrack`. Each direction is a `float64` unit vector of shape `(3,)` in optical axes. Both operations use the WGS84 ellipsoid without relief. They raise `ValueError` for unsupported times, invalid directions, a pupil on or below the ellipsoid or a required ray that misses it.

![When one ground contact reverses direction, the clock counts both legs of the trip. For two simultaneous contacts, separation is the length of the straight chord between them.](diagrams/ground-distances.svg)

**One direction over time.** Prepare the trace once for a closed interval of finite positive duration within the pose validity at the same UTC epoch. The clock copies the direction. Keep the pose track stable because the clock evaluates it again between samples.

```python
from orsia_geometry.geolocation.travel import ground_travel_clock

arrival = ground_travel_clock(pose, direction_i, validity)
print(arrival(50.0), arrival(100.0))
```

`arrival(distance_m)` returns the first time in elapsed SI seconds from the epoch when cumulative travel reaches the requested distance. Both distances count from the start, including travel after a reversal. Zero returns the start. An unreachable distance returns positive infinity. Negative or nonfinite distances raise `ValueError`, as does preparing a trace with total travel of 10 nm or less.

**Two directions at one time.** `projected_separation_m(pose, left_i, right_i, time_s)` returns the straight-line distance in metres between the two contacts in ITRF. The [scan planner](../orsia-instrument/README.md#plan-a-scan) can use this distance as the next step and ask the same clock for the new cumulative distance.

**Numerical limits.** The clock starts with zero travel. For each segment it measures the ITRF chord between the contacts at both ends. The excess is the sum of the two half chords through the midpoint minus the full chord. While a distinct midpoint exists, the clock bisects the segment if its duration exceeds the smaller of 50 ms and one sixteenth of the interval, or if the excess exceeds the larger of 10 nm and `1e-10` times the chord length. Each accepted segment adds `chord + 4 * excess / 3` to the cumulative distance.

The clock finds the first sample at or above the target minus 10 nm. If there is no such sample, the target is unreachable. If the sample is within 10 nm of the target, the clock returns its time. Otherwise Brent’s method searches the preceding segment with an absolute time tolerance of `1e-13` s. The distance at a trial time is the cumulative distance at the left endpoint plus the partial chord from that endpoint and the segment correction scaled by `(partial chord / full chord) ** 3`. The pose must vary smoothly enough for the samples to resolve changes of direction. These numerical tolerances do not specify physical pointing accuracy.

## Numerical propagation

**Example: simulate a different orbit with an inclination of 98°.** Reuse the acquisition interval and mount above. Start from osculating elements in the Geocentric Celestial Reference System (GCRS). The TLE contains mean elements specific to SGP4, so copying its fields into `OsculatingElements` would change their meaning.

Numerical propagation also needs the [JPL DE440 ephemeris](reference.md#earth-orientation-data). The integrator evaluates Earth orientation beyond the acquisition interval. Check the expanded interval against the same observations, then integrate over the original `validity`.

```python
from orsia_geometry.orbit.elements import OsculatingElements
from orsia_geometry.orbit.propagation.numerical import NumericalPropagator

orbit = OsculatingElements(
    semimajor_axis_m=7_000_000, eccentricity=0.001, inclination_rad=np.deg2rad(98),
    raan_rad=0.0, argument_of_periapsis_rad=0.0, true_anomaly_rad=0.0,
)
initial = orbit.to_state(validity.epoch, validity.start_s)
required = NumericalPropagator.required_eop_interval(validity)
if not observed.contains(required):
    raise RuntimeError("Observed EOP required throughout the expanded interval")
numerical = NumericalPropagator(initial, validity)
print(numerical(times_s).positions_m[1])  # GCRS position at 5 s

numerical_platform = Platform(numerical, pointing=Nadir())
numerical_pose = numerical_platform.optical_pose(mount)
```

`NumericalPropagator` integrates the orbit once. Each call then interpolates the position and velocity on that arc. If you already have a GCRS position and velocity at the start of the interval, pass them as a single `CartesianStates` row in `initial`. For a series of GCRS samples, use [an interpolated ephemeris](reference.md#trajectories-and-dated-frames).

## Read a local Copernicus DEM tile

Use `surface="ellipsoid"` for zero ellipsoidal height or a `TerrainSurface` for relief. For a Copernicus digital elevation model (DEM), [read the tile and verify its vertical reference](reference.md#read-a-local-copernicus-dem-tile). **Convert heights from the EGM2008 geoid to ellipsoidal heights** before building the surface. The reader does not apply this correction. Missing terrain never triggers a fallback to the ellipsoid.

## Find a detector coordinate or crossing time

Supply the pose, surface and WGS84 site latitude and longitude in radians. To obtain detector coordinates, also provide a [detector projection](../orsia-instrument/README.md#geolocate-detector-coordinates).

- **Angular fields:** `orsia_geometry.geolocation.detector.field_visibility` tests one WGS84 point in radians at a float64 vector of elapsed seconds. Supply the optical pose, terrain or `"ellipsoid"`, and `fields` as half-open `(x0, x1, y0, y1)` bounds on optical slopes `(x/z, y/z)` for positive `z`. Each returned `GeolocationStatus` code is `OK` only for an unobstructed direction inside at least one rectangle. Gaps between rectangles stay outside the field.
- **Known time:** `ground_to_detector` returns continuous `(row, column)` coordinates at that instant. Check the status for a blocked view (`OCCLUDED`) or a direction outside the field (`OUT_OF_FIELD`). See [detector mappings](reference.md#geolocation-at-a-known-exposure-time).
- **Unknown time:** for a pushbroom detector, `solve_scan_plane_crossing` finds when the site crosses a fixed physical row and returns the time and detector coordinates. Choose a single sweep with a continuous, strictly monotone crossing function. For a fixed slit column, use [the column solver](reference.md#invert-the-physical-pushbroom-model) with a wavelength-specific projection.

## Compare ground coverage

Even when the nominal ray stays on the site, the pixel accepts a range of directions. Its footprint is the area those directions cover during the exposure. To include the effect of platform jitter on the footprint, use the [realized pose of the mounted camera](../orsia-instrument/README.md#share-platform-jitter-between-instruments) at each sampling time.

Use `orsia_geometry.sights` with physical pixel addresses, a viewing provider, the camera pose and a terrain model. `terrain.Wgs84Terrain("ellipsoid")` adapts the example surface to this interface.

- `locate_centers` traces the central direction at one supplied time per pixel. With `Wgs84Terrain`, the horizontal coordinates are **longitude, latitude in degrees**.
- `locate_footprints` samples the pixel boundary while the shutter is open and takes the union of the resulting patches for each read. Refine the time and angular steps to check how the areas change. See [physical pixel inputs and footprint status](reference.md#physical-pixels-and-footprints).

For two bands, pass their `PixelFootprints` directly to `orsia_geometry.footprints.compare_footprints(a, b, area_crs=...)`. Choose a projected coordinate reference system (CRS) in metres that covers both sets of contours. The function takes the union of each band's footprints, then intersects the two unions. `common_m2` gives the shared area. `fractions_a_b` divides it by each band's area in turn. An unknown area is `None`.

![Each band counts overlapping footprints once. The dark region shows the ground that belongs to both unions.](diagrams/band-coverage.svg)

For more than two bands, different pairs can overlap in different places. The [eight-band example](../orsia-instrument/selection.md#check-coverage-of-a-ground-line) intersects all eight unions with the same target to measure the fraction of that target visible in every band.

### Continuous scenes

`orsia_geometry.footprints.CellIntersections.common_region` returns the metric geometry before area normalization. Each group contains source indices. The method intersects the cell with each group union, preserving disconnected components and holes. Check the per-source `status` before treating an empty intersection as a known gap.

`orsia_geometry.scenes.continuous_scenes` uses a straight orthogonal scan grid. Its origin is the first grid corner. It clips the union of admitted cell regions to each trial interval. For a fixed length, it tests the centred start within the permitted range, the range endpoints, starts where either cut meets a contour vertex and midpoints between these events. For a square in samples, it tests consecutive whole rows. Only an interior component whose closure covers the site and meets both cuts over positive widths qualifies. Point contacts do not connect components. The maximal unbroken segment containing the site sets the local width and transverse centre. Both margin comparisons include equality. The result describes the supplied polygons at their sampling precision.

## Transfer measurements to a grid

Choose the quantity you want at each target. Interpolation estimates a value at a point. Footprint overlap averages values over the observed parts of a cell.

| Target | Calculation | Worked result |
| --- | --- | --- |
| Cell centre midway between four source centres | Equal bilinear weights on reflectances 0.1, 0.2, 0.3 and 0.4 | [Reflectance 0.25](reference.md#regrid-a-geolocated-image) |
| 10 m by 10 m cell covered by two reads | Weight radiances 0.02 and 0.04 by their respective overlaps of 25 and 75 m² | [Spectral radiance 0.035 W m⁻² sr⁻¹ nm⁻¹](reference.md#aggregate-by-footprint-overlap) |

Use the functions in `orsia_geometry.remap` for a direct calculation. Use `orsia_geometry.sampling` to prepare an interpolator for a specific source and validity mask, then evaluate selected rows or inspect their weights.

### Regrid a geolocated image

If each source pixel has a latitude and longitude, use `resample_geolocated_image` with a target `RasterGrid`. Choose `nearest` to retain one source value or `bilinear` to interpolate between centres. Keep measurement validity separate from geolocation validity. Neither method fills gaps in the geolocation.

![At the midpoint between four source centres, bilinear interpolation gives each reflectance equal weight. The target reflectance is 0.25.](centre-sampling.svg)

### Sample using a reference-to-source pixel map

After [registration](../orsia-registration/README.md), use `sample_on_reference` with the fractional source `(row, column)` for each reference pixel. For repeated sampling by row, prepare `sampling.Bilinear` or `sampling.Nearest` with a [target-to-source map](reference.md#sample-using-a-reference-to-source-pixel-map).

### Aggregate by footprint overlap

For local east and north polygons in metres, use `grid_by_footprint_overlap` with `FootprintSupport`. For `PixelFootprints` from `locate_footprints`, [place the reads in image order and set `shape_rc`](reference.md#physical-pixels-and-footprints) before preparing `sampling.AreaOverlap`.

Each valid read contributes to the default mean in proportion to its overlap with the cell. Coverage counts the same ground area only once, even if several reads cover it. A cell can have a mean with only partial coverage. Check [coverage and weights](reference.md#aggregate-by-footprint-overlap) and use the [status enum for the selected method](reference.md#interpret-resampling-status-codes).

![Two reads cover 25 and 75 square metres of a 100 square metre cell. The second read has three times the weight of the first, giving a mean spectral radiance of 0.035 W m⁻² sr⁻¹ nm⁻¹.](diagrams/area-sampling.svg)

[Geometry reference](reference.md) · [Solar reflection paths for Scene](reference.md#trace-solar-reflection-paths-in-a-local-scene) · [Orsia libraries](../../README.md#libraries)
