"""Exercise a native reference-to-moving map and predicted remapping coefficients."""

from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import pytest
from observation_read_support import reads
from scipy.sparse import vstack

from orsia_foundations.covariance import Covariance, empirical_covariance, propagate
from orsia_foundations.measurement import MeasurementSpace
from orsia_geometry.footprints import CoverageStatus, PixelFootprints, PixelFootprintStatus
from orsia_geometry.grids import CenterGrid, RasterGrid
from orsia_geometry.sampling import (
    Bilinear,
    SamplingStatus,
    TargetToSourceMap,
    point_coefficients,
    positions_between_grids,
)
from orsia_geometry.sights import GroundLocations
from orsia_geometry.terrain import GroundHitStatus
from orsia_instrument.reads import MeasurementStatus, ReadSensitivity
from orsia_inverse.fit import FitSolution, fit_state
from orsia_inverse.information import LocalInformation, local_information
from orsia_inverse.model import StateParameter
from orsia_observations.bands import BandImage, assemble_band, place_centers, place_regions
from orsia_observations.coaddition import coadd, coadd_coefficients
from orsia_observations.measure import compose_response, stack_read_projections
from orsia_observations.placement import ImagePlacement
from orsia_observations.selection import MeasurementSelection, select_measurements
from orsia_observations.spatial import resample, resample_by_overlap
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

    band = BandImage(
        "radiance",
        "unit",
        values,
        native_valid,
        np.zeros(shape, dtype=np.uint32),
        np.zeros(shape, dtype=np.uint8),
        ImagePlacement(shape),
    )
    target = ImagePlacement((2, 2))
    result = resample(
        band, target=target, method=lambda data, admit: Bilinear(data, admit=admit, mapping=mapping)
    )
    assert result.placement is target
    np.testing.assert_array_equal(result.values_rc, [[np.nan, np.nan], [values[3, 5], np.nan]])
    assert result.status_rc[1, 1] == MeasurementStatus.MASKED_SOURCE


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
    source = BandImage(
        "radiance",
        "W m^-2 sr^-1 nm^-1",
        values,
        valid,
        np.zeros(values.shape, dtype=np.uint32),
        np.zeros(values.shape, dtype=np.uint8),
        ImagePlacement(values.shape, source_grid),
    )
    raster = RasterGrid("EPSG:4326", (1, 0, 0, 0, 1, 0), (2, 2))
    target = ImagePlacement(raster.shape, raster)
    mapping, support = positions_between_grids(
        source_grid, CenterGrid.from_raster(raster), working_crs="EPSG:4326"
    )
    assert support.all() and np.all(mapping.status == SamplingStatus.OK)
    result = resample(
        source,
        target=target,
        source_admit_rc=support,
        method=lambda data, admit: Bilinear(data, admit=admit, mapping=mapping),
    )
    assert result.placement is target and result.response is None and result.errors is None
    assert result.values_rc.dtype == np.float32
    np.testing.assert_array_equal(result.values_rc, [[np.nan, 14.5], [15.5, 17.5]])
    assert result.status_rc[0, 0] == MeasurementStatus.MASKED_SOURCE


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
    band = BandImage(
        "radiance",
        "W m^-2 sr^-1 nm^-1",
        np.array([[8, 20, 90]], dtype=np.float32),
        np.array([[True, False, True]]),
        np.zeros((1, 3), dtype=np.uint32),
        np.zeros((1, 3), dtype=np.uint8),
        ImagePlacement((1, 3)),
    )
    target_grid = RasterGrid(crs, (2, 0, 0, 0, 1, 0), (1, 1))
    target = ImagePlacement(target_grid.shape, target_grid)
    result, coverage = resample_by_overlap(band, source=source, target=target, area_crs=crs)
    assert (
        result.placement is target
        and result.response is None
        and result.values_rc.dtype == np.float32
    )
    assert result.valid_rc.item() and result.values_rc.item() == 8
    assert result.status_rc.item() == MeasurementStatus.INCOMPLETE_SUPPORT
    assert coverage.known_union_m2.item() == 1 and np.isnan(coverage.fraction_rc.item())
    assert coverage.status_rc.item() == CoverageStatus.INCOMPLETE

    result, coverage = resample_by_overlap(
        band,
        source=source,
        target=target,
        area_crs=crs,
        source_admit_rc=np.array([[True, True, False]]),
    )
    assert result.values_rc.item() == 8 and result.status_rc.item() == MeasurementStatus.VALID
    assert coverage.fraction_rc.item() == 0.5


def test_native_geometry_placement_uses_band_order_without_rejecting_radiance():
    raw = reads()
    placement = ImagePlacement((2, 2))
    read_indices = np.array([3, -1, 0, 1], dtype=np.intp)
    band = assemble_band(raw, placement, read_indices)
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


@dataclass(frozen=True)
class NativeResponse:
    space: MeasurementSpace
    sensitivity: ReadSensitivity
    domain: np.ndarray
    jacobian: np.ndarray

    def predict(self, field: Any, positions=None):
        native = self.jacobian @ field
        if positions is not None:
            native = native[positions]
        return native, np.zeros(native.size, dtype=np.uint8)


def _planned_read_weights(valid, source, target, source_rows, maps):
    # Compose the planned operators before admitting any values. The rejected
    # second target of A depends on a missing read; B shares read 0 with A.
    admissions = tuple(valid[rows].reshape(source.shape_rc) for rows in source_rows)
    aligned_valid = (np.array([[True], [False]]), np.ones((2, 1), dtype=np.bool_))
    identity = np.eye(valid.size, dtype=np.float64)
    outputs = []
    for chunks in ((slice(0, 2),), (slice(0, 1), slice(1, 2))):
        aligned_operators = []
        for mapping, admission, rows in zip(maps, admissions, source_rows, strict=True):
            matrix = vstack(
                [
                    point_coefficients(mapping, admission, part, method="bilinear")[0]
                    for part in chunks
                ]
            )
            aligned_operators.append(matrix @ identity[rows])
        aligned = np.vstack(aligned_operators)
        blend = vstack(
            [
                coadd_coefficients(target, tuple((mask, 1) for mask in aligned_valid), part)
                for part in chunks
            ]
        )
        outputs.append((aligned, np.vstack(((blend @ aligned)[[1, 0]], aligned[0]))))

    aligned, w = outputs[0]
    np.testing.assert_array_equal(outputs[1][1], w)
    reference = f64([[0, 0, 1, 0, 0], [0.75, 0, 0, 0.25, 0], [0.5, 0, 0, 0.5, 0]])
    np.testing.assert_array_equal(w, reference)
    return aligned, w


def test_shared_read_through_remap_coaddition_and_derived_estimation():
    raw = reads()
    source, target = ImagePlacement((1, 3)), ImagePlacement((2, 1))
    source_rows = (np.array([3, 0, 1], dtype=np.intp), np.array([0, 2, 3], dtype=np.intp))
    maps = tuple(
        TargetToSourceMap(f64([[[0, a]], [[0, b]]]), np.zeros((2, 1), dtype=np.uint8), (1, 3))
        for a, b in ((0.5, 1.5), (0, 1))
    )
    joint = f64(
        [[4, 0, 0, 1, 0], [0, 4, 0, 0, 0], [0, 0, 5, 1, 0], [1, 0, 1, 6, 0], [0, 0, 0, 0, 4]]
    )
    bias = f64([0.3, 0, -0.25, 0.9, 0])
    truth = f64([2, 3])
    jacobian = f64([[1, 0], [0, 0], [1, 2], [1, 1], [0, 0]])
    assert raw.sensitivity is not None
    model = NativeResponse(
        raw.sensitivity.space, raw.sensitivity, np.ones(5, dtype=np.bool_), jacobian
    )
    values = np.where(raw.valid, jacobian @ truth + bias, np.nan)
    native = replace(raw, values=values, response=model, native_bias=bias)

    aligned, w = _planned_read_weights(raw.valid, source, target, source_rows, maps)
    expected_cov = w @ joint @ w.T

    aligned_bands = tuple(
        resample(
            assemble_band(native, source, rows),
            target=target,
            method=lambda data, admit, mapping=mapping: Bilinear(
                data, admit=admit, mapping=mapping
            ),
        )
        for rows, mapping in zip(source_rows, maps, strict=True)
    )
    left, right = (band.read_projection for band in aligned_bands)
    assert left is not None and right is not None
    alignment = stack_read_projections((left, right))
    np.testing.assert_array_equal(alignment.weights.toarray(), aligned)
    c_aligned = alignment.weights @ joint @ alignment.weights.T
    combined = coadd(
        tuple((band, 1) for band in aligned_bands),
        covariance_provider=lambda rows: Covariance.from_matrix(c_aligned[np.ix_(rows, rows)]),
    )
    a = select_measurements(aligned_bands[0], [1, 0])
    b = select_measurements(combined, [1, 0])
    assert isinstance(a, MeasurementSelection) and isinstance(b, MeasurementSelection)
    np.testing.assert_array_equal(a.excluded_positions, [1])
    np.testing.assert_array_equal(b.positions, [1, 0])
    assert a.response is not None and b.response is not None and b.covariance is not None
    assert a.signed_bias is not None and b.signed_bias is not None
    np.testing.assert_array_equal(b.covariance.to_dense(max_bytes=32), expected_cov[:2, :2])
    measured = np.concatenate((b.y, a.y))
    signed_bias = np.concatenate((b.signed_bias, a.signed_bias))
    np.testing.assert_allclose(measured, w @ (jacobian @ truth + bias))
    np.testing.assert_allclose(signed_bias, w @ bias)

    assert b.read_projection is not None and a.read_projection is not None
    projection = stack_read_projections((b.read_projection, a.read_projection))
    assert projection.sources == (native,)
    np.testing.assert_array_equal(projection.weights.toarray(), w)
    np.testing.assert_allclose(projection.weights @ native.values, measured)

    def forward(state):
        rows_b, status_b = b.response.predict(cast(Any, state))
        rows_a, status_a = a.response.predict(cast(Any, state))
        assert not (status_a.any() or status_b.any())
        return np.concatenate((rows_b, rows_a)), projection.weights @ jacobian

    cov = propagate(Covariance.from_matrix(joint), projection.weights)
    np.testing.assert_allclose(cov.to_dense(max_bytes=72), expected_cov)
    params = (StateParameter("level", 1), StateParameter("contrast", 2))
    result = fit_state(
        measured - signed_bias,
        forward,
        cov,
        params,
        f64([1, 1]),
        state_step_tolerance=1e-10,
        cost_change_tolerance=1e-10,
        gradient_tolerance=1e-10,
        max_evaluations=12,
        min_correlation_eigenvalue_ratio=0,
    )
    assert isinstance(result, FitSolution)
    np.testing.assert_allclose(result.state, truth)

    planned = compose_response(
        ((model.space, model),), MeasurementSpace(("product row",), (3,), "radiance", "unit"), w
    )
    assert planned is not None
    columns = [planned.predict(cast(Any, direction)) for direction in np.eye(2, dtype=np.float64)]
    assert all(not status.any() for _, status in columns)
    planned_j = np.column_stack([col for col, _ in columns])
    np.testing.assert_array_equal(planned_j, w @ jacobian)
    info = local_information(planned_j, cov, params, min_correlation_eigenvalue_ratio=0)
    assert isinstance(info, LocalInformation) and info.rank == 2
    scaled = (w @ jacobian) * f64([1, 2])
    np.testing.assert_allclose(
        info.data_precision, scaled.T @ np.linalg.solve(expected_cov, scaled)
    )


def test_read_projection_keeps_distinct_calibrations_and_merges_reused_columns():
    first = reads()
    second = replace(first, values=first.values + 4)
    placement = ImagePlacement((1, 2))
    bands = tuple(
        assemble_band(r, placement, np.array([3, 0], dtype=np.intp)) for r in (first, second)
    )
    combined = coadd(((bands[1], 3), (bands[0], 1)))
    one = select_measurements(first, [0])
    two = select_measurements(combined, [1, 0])
    assert isinstance(one, MeasurementSelection) and one.read_projection is not None
    assert isinstance(two, MeasurementSelection) and two.read_projection is not None
    joint = stack_read_projections((one.read_projection, two.read_projection))
    assert joint.sources == (first, second)
    np.testing.assert_allclose(
        joint.weights @ np.concatenate((first.values, second.values)),
        np.concatenate((one.y, two.y)),
    )
    assert not joint.weights.data.flags.writeable


def _replay_registration_and_coaddition(reference, moving, reference_valid, estimator):
    source = ImagePlacement(reference.shape)
    target = ImagePlacement((1, 2))
    target_rc = f64([[[3, 3], [3, 4]]])
    moving_valid = np.ones(reference.shape, dtype=np.bool_)

    def aligned(values, valid, coords):
        band = BandImage(
            "radiance",
            "unit",
            values,
            valid,
            np.zeros(source.shape_rc, dtype=np.uint32),
            np.zeros(source.shape_rc, dtype=np.uint8),
            source,
        )
        mapping = TargetToSourceMap(
            coords, np.zeros(target.shape_rc, dtype=np.uint8), source.shape_rc
        )
        return resample(
            band,
            target=target,
            method=lambda data, admit: Bilinear(data, admit=admit, mapping=mapping),
        )

    a = aligned(reference, reference_valid, target_rc)
    estimate = estimator.estimate(
        ImageView(reference, reference_valid), ImageView(moving, moving_valid)
    )
    if isinstance(estimate, FitRejection):
        return coadd(((a, 1),)), estimate
    assert estimate.support.contains(target_rc.reshape(-1, 2)).all()
    b = aligned(moving, moving_valid, estimate.transform(target_rc.reshape(-1, 2)).reshape(1, 2, 2))
    return coadd(((a, 1), (b, 1))), estimate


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
            result, estimate = _replay_registration_and_coaddition(
                reference, moving, mask, estimator
            )
            samples.append(result.values_rc.ravel())
            valid.append(result.valid_rc.ravel())
            if shift is None:
                assert isinstance(estimate, FitRejection)
                assert result.status_rc[0, 1] == MeasurementStatus.NO_CONTRIBUTION
                np.testing.assert_allclose(result.values_rc, [[reference[3, 3], np.nan]])
            else:
                assert isinstance(estimate, TransformEstimate)
                np.testing.assert_array_equal(estimate.transform(f64([[3, 3]])), [[3, 3 + shift]])
        return np.stack(samples), np.stack(valid)

    values, valid = replay(0)
    base = scene[3, 3:5]
    expected = f64(
        [
            [base[0] * (1 + gain / 2) + shared, base[1] * (1 + gain) + shared]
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
