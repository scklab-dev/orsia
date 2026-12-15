"""Exercise a native reference-to-moving map and predicted remapping coefficients."""

from dataclasses import replace

import numpy as np
import pytest
from observation_read_support import reads
from scipy.sparse import vstack

from orsia_foundations.covariance import empirical_covariance
from orsia_geometry.footprints import CoverageStatus, PixelFootprints, PixelFootprintStatus
from orsia_geometry.grids import CenterGrid, RasterGrid
from orsia_geometry.sampling import (
    AreaOverlap,
    Bilinear,
    SamplingStatus,
    TargetToSourceMap,
    point_coefficients,
    positions_between_grids,
    resample,
)
from orsia_geometry.sights import GroundLocations
from orsia_geometry.terrain import GroundHitStatus
from orsia_instrument.acquisition.reads import MeasurementStatus
from orsia_instrument.imaging.bands import _assemble_band, place_centers, place_regions
from orsia_instrument.imaging.placement import ImagePlacement
from orsia_instrument.measure import stack_read_projections
from orsia_registration.direct import NormalizedCrossCorrelation
from orsia_registration.estimation import ImageView
from orsia_registration.transforms import FitRejection, PixelBounds, TransformEstimate
from orsia_registration.views import native_estimate, prepare_view


def f64(x):
    return np.array(x, dtype=np.float64)


def test_native_remapping_separates_working_view_domain_and_contributors():
    shape = (7, 9)
    values = np.arange(63, dtype=np.float64).reshape(shape)
    native_valid = np.ones(shape, dtype=np.bool_)
    native_valid[5, 6] = False
    work_valid = native_valid.copy()
    work_valid[3, 5] = False
    ref, ref_origin, ref_stride = prepare_view(
        values, native_valid, crop_rc=(slice(1, 6), slice(-7, 8)), stride_rc=(2, 1)
    )
    mob, mob_origin, mob_stride = prepare_view(
        values, work_valid, crop_rc=(slice(1, 7), slice(3, None)), stride_rc=(2, 2)
    )
    assert ref.values.shape == (3, 6)
    assert (ref_origin, mob_origin) == ((1, 2), (1, 3))
    assert not mob.valid[1, 1] and native_valid[3, 5] and not ref.values.flags.writeable

    def to_native(estimate):
        return native_estimate(
            estimate,
            reference_origin_rc=ref_origin,
            reference_stride_rc=ref_stride,
            moving_origin_rc=mob_origin,
            moving_stride_rc=mob_stride,
        )

    failed = FitRejection("ambiguous", "synthetic rejected trial")
    assert to_native(failed) is failed
    estimate = TransformEstimate.from_translation(
        f64([0, 0]), PixelBounds((0, 0), (2, 2)), f64([[4, 1], [1, 3]])
    )
    native = to_native(estimate)
    assert isinstance(native, TransformEstimate)
    assert native.linearization is not None
    np.testing.assert_array_equal(native.covariance, estimate.covariance)
    np.testing.assert_array_equal(
        native.linearization.coordinate_jacobian(f64([[3, 3]])), [[[2, 0], [0, 2]]]
    )
    assert native.linearization.parameter_names == ("delta_row", "delta_column")
    target_rc = f64([[[np.nan, np.nan], [3, 6]], [[3, 3], [5, 3.5]]])
    finite = np.isfinite(target_rc).all(axis=-1)
    allowed = np.zeros_like(finite)
    allowed[finite] = native.support.contains(target_rc[finite])
    mapped = np.full_like(target_rc, np.nan)
    mapped[allowed] = native.transform(target_rc[allowed])
    codes = np.full((2, 2), SamplingStatus.INVALID_TARGET, dtype=np.uint8)
    codes[finite & ~allowed] = SamplingStatus.OUTSIDE_DOMAIN
    codes[allowed] = SamplingStatus.OK
    mapping = TargetToSourceMap(mapped, codes, shape)
    planned, status = point_coefficients(mapping, native_valid, slice(0, 2), method="bilinear")
    blocks = [
        point_coefficients(mapping, native_valid, slice(i, i + 1), method="bilinear")[0]
        for i in range(2)
    ]
    np.testing.assert_array_equal(planned.toarray(), vstack(blocks).toarray())
    np.testing.assert_array_equal(
        status,
        [
            SamplingStatus.INVALID_TARGET,
            SamplingStatus.OUTSIDE_DOMAIN,
            SamplingStatus.OK,
            SamplingStatus.MASKED_SOURCE,
        ],
    )
    assert planned.nnz == 1 and planned[2, 3 * 9 + 5] == 1.0

    result, status = resample(Bilinear(mapping).prepare(values, admit=native_valid))
    np.testing.assert_array_equal(result, [[np.nan, np.nan], [values[3, 5], np.nan]])
    assert status[3] == SamplingStatus.MASKED_SOURCE


def test_view_geometry_must_be_a_nonempty_unit_step_crop_with_positive_stride():
    values = np.zeros((2, 3), dtype=np.float32)
    valid = np.ones((2, 3), dtype=np.bool_)
    with pytest.raises(ValueError, match="same 2D"):
        prepare_view(values, valid[:, :2])
    with pytest.raises(ValueError, match="unit steps"):
        prepare_view(values, valid, crop_rc=(slice(None, None, 2), slice(None)))
    with pytest.raises(ValueError, match="positive integers"):
        prepare_view(values, valid, stride_rc=(0, 1))
    with pytest.raises(ValueError, match="nonempty"):
        prepare_view(values, valid, crop_rc=(slice(2, 2), slice(None)))
    translation = TransformEstimate(lambda reference_rc: reference_rc, PixelBounds((0, 0), (1, 1)))
    converted = native_estimate(
        translation,
        reference_origin_rc=(0, 0),
        reference_stride_rc=(1, 1),
        moving_origin_rc=(0, 0),
        moving_stride_rc=(1, 1),
    )
    assert isinstance(converted, TransformEstimate) and converted.linearization is None
    with pytest.raises(ValueError, match="origins"):
        native_estimate(
            translation,
            reference_origin_rc=(-1, 0),
            reference_stride_rc=(1, 1),
            moving_origin_rc=(0, 0),
            moving_stride_rc=(1, 1),
        )


def test_imported_native_centres_to_map_without_schedule_or_response():
    row, col = np.indices((3, 3), dtype=np.float64)
    source_grid = CenterGrid(row, col + 0.125 * row * col)
    values = (10 + 3 * source_grid.lat + 2 * source_grid.lon).astype(np.float32)
    valid = np.ones(values.shape, dtype=np.bool_)
    valid[0, 0] = False
    raster = RasterGrid("EPSG:4326", (1, 0, 0, 0, 1, 0), (2, 2))
    mapping, support = positions_between_grids(
        source_grid, CenterGrid.from_raster(raster), working_crs="EPSG:4326"
    )
    assert support.all() and np.all(mapping.status == SamplingStatus.OK)
    result, status = resample(Bilinear(mapping).prepare(values, admit=valid & support))
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [[np.nan, 14.5], [15.5, 17.5]])
    assert status[0] == SamplingStatus.MASKED_SOURCE


def test_imported_band_by_surface_uses_the_same_admission_for_means_and_coverage():
    crs = "EPSG:32631"
    source = PixelFootprints(
        f64([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0], [2, 0], [2, 1], [1, 1]]),
        np.array([0, 4, 8], dtype=np.intp),
        np.array([0, 1, 2, 2], dtype=np.intp),
        np.array([0, 0, PixelFootprintStatus.INCOMPLETE], dtype=np.uint8),
        crs,
        (1, 3),
    )
    values = np.array([[8, 20, 90]], dtype=np.float32)
    target_grid = RasterGrid(crs, (2, 0, 0, 0, 1, 0), (1, 1))
    overlap = AreaOverlap(source=source, area_crs=crs)
    prepared = overlap.prepare(
        values, admit=np.array([[True, False, True]]), target_grid=target_grid
    )
    result, status = resample(prepared)
    coverage = prepared.coverage(slice(0, 1))
    assert result.dtype == np.float32 and result.item() == 8
    assert status.item() == SamplingStatus.PARTIAL
    assert coverage.known_union_m2.item() == 1 and np.isnan(coverage.fraction_rc.item())
    assert coverage.status_rc.item() == CoverageStatus.INCOMPLETE

    restricted = overlap.prepare(
        values, admit=np.array([[True, False, False]]), target_grid=target_grid
    )
    result, status = resample(restricted)
    assert result.item() == 8 and status.item() == SamplingStatus.OK
    assert restricted.coverage(slice(0, 1)).fraction_rc.item() == 0.5


def test_native_geometry_placement_uses_band_order_without_rejecting_radiance():
    raw = reads()
    placement = ImagePlacement((2, 2))
    read_indices = np.array([3, -1, 0, 1], dtype=np.intp)
    band = _assemble_band(raw, placement, read_indices)
    rows = np.array([1, 3], dtype=np.intp)
    centers = GroundLocations(
        f64([[2, 1, 8], [5, 6, np.nan]]),
        np.full(2, GroundHitStatus.HIT, dtype=np.uint8),
        "EPSG:4326",
        "WGS84 ellipsoid",
        ("degree", "degree", "metre"),
    )
    grid = place_centers(
        centers, placement.shape_rc, read_indices, raw.timing, center_read_indices=rows
    )
    np.testing.assert_array_equal(grid.lat, [[6, np.nan], [np.nan, 1]])
    np.testing.assert_array_equal(grid.lon, [[5, np.nan], [np.nan, 2]])
    s = PixelFootprintStatus
    square = f64([[0, 0], [1, 0], [1, 1], [0, 1]])
    footprints = PixelFootprints.from_contours(
        [(), (square,)], np.array([s.EMPTY, s.COMPLETE], dtype=np.uint8), "EPSG:4326"
    )
    placed = place_regions(
        footprints, placement.shape_rc, read_indices, raw.timing, region_read_indices=rows
    )
    np.testing.assert_array_equal(placed.status, [s.COMPLETE, s.INCOMPLETE, s.INCOMPLETE, s.EMPTY])
    np.testing.assert_array_equal(placed.contours_at(0)[0], square)
    assert band.valid_rc[0, 0] and band.valid_rc[1, 0] and not band.valid_rc[1, 1]
    assert band.status_rc[1, 1] == MeasurementStatus.MISSING_READ
    with pytest.raises(ValueError, match="requires an unplaced"):
        place_regions(placed, placement.shape_rc, read_indices, raw.timing)
    with pytest.raises(ValueError, match="one native read index"):
        place_centers(centers, placement.shape_rc, read_indices, raw.timing)


def test_read_projection_keeps_distinct_calibrations_and_merges_reused_columns():
    first = reads()
    second = replace(first, values=first.values + 4)
    placement = ImagePlacement((1, 2))
    bands = tuple(
        _assemble_band(r, placement, np.array([3, 0], dtype=np.intp)) for r in (first, second)
    )
    one, two = (band.read_projection for band in bands)
    assert one is not None and two is not None
    joint = stack_read_projections((one, two, one))
    assert joint.sources == (first, second)
    np.testing.assert_allclose(
        joint.weights @ np.concatenate((first.values, second.values)),
        np.concatenate([band.values_rc.ravel() for band in (*bands, bands[0])]),
    )
    assert not joint.weights.data.flags.writeable


def _replay_registration(reference, moving, reference_valid, estimator):
    target_rc = f64([[3, 3], [3, 4]])
    estimate = estimator.estimate(
        ImageView(reference, reference_valid), ImageView(moving, np.ones_like(reference_valid))
    )
    if isinstance(estimate, FitRejection):
        return f64([reference[3, 3], np.nan]), estimate
    assert estimate.support.contains(target_rc).all()
    coords = estimate.transform(target_rc).reshape(1, 2, 2)
    mapping = TargetToSourceMap(coords, np.zeros((1, 2), dtype=np.uint8), moving.shape)
    result, _ = resample(Bilinear(mapping).prepare(moving, admit=np.ones_like(reference_valid)))
    return result.ravel(), estimate


def test_adaptive_replay_retains_rejections_and_uses_jointly_valid_realisations():
    scene = np.random.default_rng(16).uniform(3, 5, size=(7, 9))
    mask = np.ones(scene.shape, dtype=np.bool_)
    mask[3, 4] = False  # At this target only the moving band can contribute.
    estimator = NormalizedCrossCorrelation(2, 30, 0.9, 0.05)
    # Enumerated paired perturbations, including a common radiometric term and
    # one realisation in which no translation is estimable (no scene texture).
    cases = ((0, 0, 0), (-1, -0.75, 0.1), (1, 1.25, -0.2), (None, 4, 0))

    def replay(level):
        samples, valid = [], []
        for shift, shared, differential in cases:
            reference = scene + level + shared
            gain = 1 + differential
            moving = (
                np.full_like(scene, level + shared)
                if shift is None
                else gain * np.roll(scene, shift, axis=1) + level + shared
            )
            result, estimate = _replay_registration(reference, moving, mask, estimator)
            samples.append(result)
            valid.append(np.isfinite(result))
            if shift is None:
                assert isinstance(estimate, FitRejection)
                np.testing.assert_allclose(result, [reference[3, 3], np.nan])
            else:
                assert isinstance(estimate, TransformEstimate)
                np.testing.assert_array_equal(estimate.transform(f64([[3, 3]])), [[3, 3 + shift]])
        return np.stack(samples), np.stack(valid)

    values, valid = replay(0)
    base = scene[3, 3:5]
    expected = f64(
        [
            [base[0] * (1 + gain) + shared, base[1] * (1 + gain) + shared]
            for _, shared, gain in cases[:3]
        ]
    )
    np.testing.assert_array_equal((~valid).mean(axis=0), [0, 0.25])
    complete = valid.all(axis=1)
    np.testing.assert_allclose(values[complete], expected)
    assert not np.isclose(values[:, 0].mean(), expected[:, 0].mean())
    cov = empirical_covariance(values[complete]).to_dense(max_bytes=32)
    np.testing.assert_allclose(cov, np.cov(expected, rowvar=False))

    # A uniform state perturbation leaves the registration acceptance set fixed;
    # compare the derivative of the conditional mean on that same set of draws.
    lo, lo_valid = replay(-0.25)
    hi, hi_valid = replay(0.25)
    np.testing.assert_array_equal(lo_valid, valid)
    np.testing.assert_array_equal(hi_valid, valid)
    np.testing.assert_allclose(
        (hi[complete].mean(axis=0) - lo[complete].mean(axis=0)) / 0.5, [1, 1]
    )
