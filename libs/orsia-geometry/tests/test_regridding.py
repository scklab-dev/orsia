"""Observable contracts for anchored grids and local spatial stencils."""

from dataclasses import replace

import numpy as np
import pytest
from shapely import MultiPolygon, Polygon, box

from orsia_geometry.earth.footprints import FootprintSupport, ProjectedFootprints
from orsia_geometry.remap.contributions import IdentifiedContribution, IndexedContribution
from orsia_geometry.remap.footprints import overlap
from orsia_geometry.remap.footprints.gridding import (
    ValuesWithFootprints,
    _finite_sum,
    grid_by_footprint_overlap,
)
from orsia_geometry.remap.footprints.overlap import OverlapStencil, footprint_overlap_stencil
from orsia_geometry.remap.grids.rectilinear import GridCell, LocalRectilinearGrid
from orsia_geometry.remap.raster import Raster
from orsia_geometry.remap.status import RemapStatus

ORIGIN = (0.0, 0.0)


def _area_weight(row, column, index, area):
    return area


def test_remap_status_codes():
    assert dict((status.name, status.value) for status in RemapStatus) == {
        "OK": 0,
        "NO_COVERAGE": 1,
        "INVALID_SAMPLE": 2,
        "ZERO_WEIGHT": 3,
        "OUT_OF_FIELD": 4,
        "AMBIGUOUS": 5,
        "INDETERMINATE": 6,
    }


def test_regular_grid_uses_southwest_origin_east_north_step_and_row_column_shape():
    grid = LocalRectilinearGrid.regular(ORIGIN, southwest_m=(-3, 6), step_m=(2, 4), shape=(2, 3))
    assert grid.shape == (2, 3)
    np.testing.assert_array_equal(grid.east_edges_m, [-3, -1, 1, 3])
    np.testing.assert_array_equal(grid.north_edges_m, [6, 10, 14])
    assert not grid.north_edges_m.flags.writeable
    target = GridCell(grid, 1, 0)
    assert target.center_m == (-2, 12)
    assert target.bounds_m == (-3, 10, -1, 14)
    with pytest.raises(IndexError, match="out of range"):
        GridCell(grid, 0, -1)


def test_covering_bounds_snaps_outward_on_the_same_anchored_lattice():
    first = LocalRectilinearGrid.covering_bounds(
        ORIGIN, bounds_m=(-9, -2, 7, 9), step_m=(4, 3), anchor_m=(1, 2)
    )
    second = LocalRectilinearGrid.covering_bounds(
        ORIGIN, bounds_m=(-3, 2, 12, 5), step_m=(4, 3), anchor_m=(1, 2)
    )
    np.testing.assert_array_equal(first.east_edges_m, [-11, -7, -3, 1, 5, 9])
    np.testing.assert_array_equal(first.north_edges_m, [-4, -1, 2, 5, 8, 11])
    np.testing.assert_array_equal(second.east_edges_m[:-1], first.east_edges_m[2:])
    np.testing.assert_array_equal(second.north_edges_m, [2, 5])


@pytest.mark.parametrize(
    "lo, hi, expected",
    [
        (0.30000000000000004, 0.7000000000000001, [3, 4, 5, 6, 7]),
        (0.3, 0.7000000000000002, [2, 3, 4, 5, 6, 7, 8]),
    ],
)
def test_covering_bounds_respects_represented_edges(lo, hi, expected):
    grid = LocalRectilinearGrid.covering_bounds(ORIGIN, bounds_m=(lo, -0.2, hi, 0.1), step_m=0.1)
    np.testing.assert_array_equal(grid.east_edges_m, np.array(expected, dtype=np.float64) * 0.1)
    assert grid.east_edges_m[0] <= lo < grid.east_edges_m[1]
    assert grid.east_edges_m[-2] < hi <= grid.east_edges_m[-1]


def test_grid_constructor_rejects_unusable_geometry():
    for corner, step, shape in [
        ((np.inf, 0), 1, (1, 1)),
        ((0, 0), 0, (1, 1)),
        ((0, 0), 1, (0, 1)),
        ((1e20, 0), 1, (1, 1)),
    ]:
        with pytest.raises(ValueError):
            LocalRectilinearGrid.regular(ORIGIN, southwest_m=corner, step_m=step, shape=shape)
    for bounds, anchor, match in [
        ((1, 0, 0, 1), (0, 0), "bounds"),
        ((0, 0, 1, 1), (np.nan, 0), "anchor"),
        ((1e20, 0, 2e20, 1), (0, 0), "indices"),
    ]:
        with pytest.raises(ValueError, match=match):
            LocalRectilinearGrid.covering_bounds(ORIGIN, bounds_m=bounds, step_m=1, anchor_m=anchor)


def cell_at(east, north):
    return LocalRectilinearGrid.regular(
        ORIGIN, southwest_m=(east - 0.25, north - 0.25), step_m=0.5, shape=(1, 1)
    )


def test_raster_and_contributions_validate_their_inputs():
    target = cell_at(0, 0)
    values = np.array([4.0, 99.0, 8.0], dtype=np.float64)
    polygon = box(*GridCell(target, 0, 0).bounds_m)
    source = ValuesWithFootprints(
        quantity="temperature",
        unit="K",
        values=values,
        valid=np.ones(3, dtype=np.bool_),
        support=FootprintSupport(ORIGIN, (polygon, None, polygon)),
    )
    raster = grid_by_footprint_overlap(source, target)
    assert raster.grid is target
    assert raster.quantity == "temperature" and raster.unit == "K"
    single = raster.values.astype(np.float32)
    assert Raster(target, raster.quantity, raster.unit, single, raster.status).values is single
    assert IndexedContribution(0, -0.5).coefficient == -0.5
    values[0] = np.nan
    with pytest.raises(ValueError, match="finite where valid"):
        grid_by_footprint_overlap(source=source, grid=target)
    with pytest.raises(FloatingPointError, match="not representable"):
        _finite_sum([1.7e308, 1.7e308])
    with pytest.raises(FloatingPointError, match="not representable"):
        _finite_sum([float("inf")])
    for changes, match in (
        ({"values": raster.values.ravel()}, "shape"),
        ({"status": raster.status.ravel()}, "shape"),
        ({"values": raster.values.astype(np.float16)}, "float32 or float64"),
        ({"status": raster.status.astype(np.int16)}, "int8"),
        ({"status": np.full(target.shape, 7, dtype=np.int8)}, "unknown"),
        ({"status": np.full(target.shape, -1, dtype=np.int8)}, "unknown"),
        ({"status": np.full(target.shape, RemapStatus.NO_COVERAGE, dtype=np.int8)}, "NaN"),
        ({"values": np.full(target.shape, np.nan, dtype=np.float64)}, "finite"),
    ):
        with pytest.raises(ValueError, match=match):
            replace(raster, **changes)  # type: ignore[bad-argument-type]

    for build, match in [
        (lambda: IndexedContribution(-1, 1), "nonnegative"),
        (lambda: IdentifiedContribution(9, np.nan), "coefficient"),
        (lambda: IdentifiedContribution(9, 1, -1), "overlap area"),
        (lambda: replace(source, valid=np.zeros(1, dtype=np.bool_)), "boolean array"),
    ]:
        with pytest.raises(ValueError, match=match):
            build()


def test_polygon_overlap_stencil_rejects_inconsistent_results():
    good = IdentifiedContribution(source_id=9, coefficient=1, overlap_m2=1)
    for status in (
        RemapStatus.ZERO_WEIGHT,
        RemapStatus.OUT_OF_FIELD,
        RemapStatus.AMBIGUOUS,
        RemapStatus.INDETERMINATE,
    ):
        with pytest.raises(ValueError, match="unsupported polygon overlap status"):
            OverlapStencil(status, 0)
    for status, area, terms, match in (
        (RemapStatus.OK, 1, (), "must contain contributions"),
        (RemapStatus.NO_COVERAGE, 0, (good,), "must contain contributions"),
        (RemapStatus.OK, 0, (good,), "covered area"),
        (RemapStatus.INVALID_SAMPLE, 1, (), "covered area"),
        (RemapStatus.NO_COVERAGE, np.nan, (), "covered area"),
        (RemapStatus.OK, 1, (IdentifiedContribution(9, 1),), "positive coefficients and overlap"),
        (
            RemapStatus.OK,
            1,
            (IdentifiedContribution(9, -1, 1),),
            "positive coefficients and overlap",
        ),
        (RemapStatus.OK, 1, (good, good), "unique"),
    ):
        with pytest.raises(ValueError, match=match):
            OverlapStencil(status, area, terms)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_gridding_requires_a_positive_integer_batch_size(batch_size):
    polygon = box(-1, -1, 1, 1)
    source = ValuesWithFootprints(
        quantity="temperature",
        unit="K",
        values=np.array([4.0], dtype=np.float64),
        valid=np.array([True]),
        support=FootprintSupport(ORIGIN, (polygon,)),
    )
    with pytest.raises(ValueError, match="target_batch_size must be a positive Python integer"):
        grid_by_footprint_overlap(source, cell_at(0, 0), target_batch_size=batch_size)


def test_tiled_overlap_matches_polygon_stencils_and_clips_nonrectangular_support(monkeypatch):
    # Force several tiles and a dense subdivision without thousands of scalar calls.
    monkeypatch.setattr(overlap, "_TILE_PAIRS", 3)
    grid = LocalRectilinearGrid(
        ORIGIN,
        np.array([0, 1, 2, 3, 4, 5], dtype=np.float64),
        np.array([0, 1, 2.5], dtype=np.float64),
    )
    source = ValuesWithFootprints(
        quantity="a",
        unit="1",
        values=np.array([-7.0, 3.0, 1.0, np.nan, 4.0, np.nan], dtype=np.float32),
        valid=np.array([1, 1, 1, 0, 1, 0], dtype=np.bool_),
        support=FootprintSupport(
            ORIGIN,
            (
                box(0.2, 0.1, 1.2, 2.1),
                Polygon([(0, 0), (2, 0.3), (1, 1.8), (0, 1)]),
                None,
                None,
                MultiPolygon([box(0.3, 0.2, 0.6, 2), box(0.8, 0.2, 1.1, 2)]),
                box(3, 0, 4, 1),  # Touches neighbouring cells without contributing to them.
            ),
        ),
    )
    result, stencils = grid_by_footprint_overlap(
        source, grid, with_stencils=True, target_batch_size=4
    )
    reference, reference_stencils = grid_by_footprint_overlap(source, grid, with_stencils=True)
    assert_same_fields(result, reference)
    assert_same_stencils(stencils, reference_stencils)
    assert_same_fields(grid_by_footprint_overlap(source, grid, weight=_area_weight), result)
    assert result.status[0].tolist() == [0, 0, 1, 2, 1]
    contributors = stencils.contributors(0, 0)
    assert [c.source_index for c in contributors] == [0, 1, 4]
    overlaps = [c.overlap_m2 for c in contributors if c.overlap_m2 is not None]
    assert len(overlaps) == 3
    assert stencils.covered_area_m2[0, 0] < sum(overlaps)

    projected = ProjectedFootprints(
        ORIGIN,
        {i: polygon for i, polygon in enumerate(source.support.footprints) if polygon is not None},
    )
    valid_ids = set(np.flatnonzero(source.valid).tolist())
    for row, col in np.ndindex(grid.shape):
        stencil = footprint_overlap_stencil(
            projected,
            footprint=box(*GridCell(grid, row, col).bounds_m),
            frame=ORIGIN,
            valid_source_ids=valid_ids,
        )
        assert stencil.status is RemapStatus(result.status[row, col])
        assert stencil.covered_area_m2 == stencils.covered_area_m2[row, col]
        assert stencil.contributions == tuple(
            IdentifiedContribution(c.source_index, c.coefficient, c.overlap_m2)
            for c in stencils.contributors(row, col)
        )


def test_regrid_image_keeps_pixel_alignment_for_noncontiguous_values():
    grid = LocalRectilinearGrid.regular(ORIGIN, southwest_m=(0, 0), step_m=1, shape=(1, 5))
    values = np.array([[1, 4], [2, 5], [np.nan, 6]], dtype=np.float32).T
    valid = np.array([[True, True, False], [True, True, True]])
    footprints = np.array(
        [
            [box(1, 0, 2, 1), None, box(0, 0, 1, 1)],
            [box(3, 0, 4, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)],
        ],
        dtype=np.object_,
    )
    source = ValuesWithFootprints(
        quantity="temperature",
        unit="K",
        values=values,
        valid=valid,
        support=FootprintSupport(ORIGIN, footprints),
    )
    assert source.values is values
    assert not source.values.flags.c_contiguous
    assert source.valid.shape == source.support.footprints.shape == (2, 3)
    assert source.valid[0, 1] and source.support.footprints[0, 1] is None
    assert not source.support.footprints.flags.writeable
    # Support snapshots the slots, even if the caller changes its array before first use.
    footprints[1, 2] = None
    result, stencils = grid_by_footprint_overlap(source, grid, with_stencils=True)
    reference, reference_stencils = grid_by_footprint_overlap(
        source, grid, with_stencils=True, weight=_area_weight
    )
    assert_same_fields(result, reference)
    assert_same_stencils(stencils, reference_stencils)
    assert result.values.dtype == values.dtype
    assert stencils.covered_area_m2.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(result.values, [[np.nan, 3, 6, 4, np.nan]])
    np.testing.assert_array_equal(result.status, [[2, 0, 0, 0, 1]])
    assert stencils.source_shape == (2, 3)
    assert stencils.contributors(0, 1) == (
        IndexedContribution(0, 0.5, 1),
        IndexedContribution(4, 0.5, 1),
    )
    source_index = stencils.contributors(0, 2)[0].source_index
    assert np.unravel_index(source_index, stencils.source_shape) == (1, 2)


def test_footprint_gridding_rounds_only_after_double_precision_weighting():
    polygon = box(-1, -1, 1, 1)
    values = np.array([1.0, -1.0], dtype=np.float32)
    source = ValuesWithFootprints(
        quantity="temperature",
        unit="K",
        values=values,
        valid=np.ones(2, dtype=np.bool_),
        support=FootprintSupport(ORIGIN, (polygon, polygon)),
    )
    target = cell_at(0, 0)

    def weight(row, column, index, area):
        return 1.0 if index == 0 else 1.0 + 2**-26

    narrow = grid_by_footprint_overlap(source, target, weight=weight)
    double_source = ValuesWithFootprints(
        quantity=source.quantity,
        unit=source.unit,
        values=values.astype(np.float64),
        valid=source.valid,
        support=source.support,
    )
    wide = grid_by_footprint_overlap(double_source, target, weight=weight)
    assert wide.values.dtype == np.dtype(np.float64)
    assert narrow.values.dtype == np.dtype(np.float32)
    assert wide.values.item() == pytest.approx(-(2**-27), abs=1e-15)
    np.testing.assert_array_equal(narrow.values, wide.values.astype(np.float32))


def test_image_rejects_misaligned_shapes_even_when_pixel_counts_match():
    polygon = box(0, 0, 1, 1)
    source = ValuesWithFootprints(
        quantity="temperature",
        unit="K",
        values=np.ones((2, 3), dtype=np.float64),
        valid=np.ones((2, 3), dtype=np.bool_),
        support=FootprintSupport(ORIGIN, ((polygon, None, None), (None, polygon, None))),
    )
    for build in (
        lambda: replace(source, support=FootprintSupport(ORIGIN, source.support.footprints.T)),
        lambda: replace(source, valid=source.valid.ravel()),
        lambda: replace(source, values=source.values.T),
    ):
        with pytest.raises(ValueError, match="aligned with the footprint support"):
            build()
    with pytest.raises(ValueError, match="one- or two-dimensional"):
        FootprintSupport(ORIGIN, source.support.footprints[None, ...])


@pytest.mark.parametrize(
    "valid, expected_status",
    [
        (True, [0, 2, 1]),
        (False, [2, 2, 1]),
    ],
)
def test_overlap_ignores_edge_contacts_when_selecting_coverage_status(valid, expected_status):
    grid = LocalRectilinearGrid.regular(ORIGIN, southwest_m=(0, 0), step_m=1, shape=(1, 3))
    source = ValuesWithFootprints(
        quantity="a",
        unit="1",
        values=np.array([5, np.nan, np.nan], dtype=np.float64),
        valid=np.array([valid, False, False], dtype=np.bool_),
        support=FootprintSupport(
            ORIGIN,
            (box(0.25, 0.25, 1, 0.75), box(0.5, 0.25, 2, 0.75), box(2, 1, 3, 2)),
        ),
    )
    result = grid_by_footprint_overlap(source, grid)
    reference = grid_by_footprint_overlap(source, grid, weight=_area_weight)
    assert_same_fields(result, reference)
    assert result.status[0].tolist() == expected_status


def test_polygon_overlap_uses_only_projected_footprints_and_valid_ids():
    frame = "local test projection"
    target = box(0, 0, 1, 1)
    footprints = ProjectedFootprints(frame, {8: target, 4: target, 9: target})
    stencil = footprint_overlap_stencil(
        footprints, footprint=target, frame=frame, valid_source_ids={8, 9}
    )
    assert stencil.contributions == (
        IdentifiedContribution(8, 0.5, 1),
        IdentifiedContribution(9, 0.5, 1),
    )
    assert stencil.covered_area_m2 == 1
    invalid = footprint_overlap_stencil(
        footprints, footprint=target, frame=frame, valid_source_ids=set()
    )
    assert invalid == OverlapStencil(RemapStatus.INVALID_SAMPLE, covered_area_m2=0.0)
    with pytest.raises(ValueError, match="same coordinate system"):
        footprint_overlap_stencil(footprints, footprint=target, frame=ORIGIN, valid_source_ids={8})


def test_custom_overlap_weight_visits_valid_footprints_in_value_order():
    polygon = box(-1, -1, 1, 1)
    source = ValuesWithFootprints(
        quantity="a",
        unit="1",
        values=np.array([9, np.nan, 8], dtype=np.float64),
        valid=np.array([True, False, True]),
        support=FootprintSupport(ORIGIN, (polygon, polygon, polygon)),
    )
    visited = []

    def weight(row, column, source_index, overlap_m2):
        visited.append(source_index)
        return overlap_m2

    grid = cell_at(0, 0)
    result = grid_by_footprint_overlap(source, grid, weight=weight)
    assert visited == [0, 2]
    assert result.values.item() == 8.5


def test_plain_regrid_skips_footprint_union_even_with_custom_overlap_weights(monkeypatch):
    target = cell_at(0, 0)
    source = ValuesWithFootprints(
        quantity="temperature",
        unit="K",
        values=np.array([4.0, 8.0], dtype=np.float64),
        valid=np.ones(2, dtype=np.bool_),
        support=FootprintSupport(ORIGIN, (box(-1, -1, 1, 1), box(-1, -1, 1, 1))),
    )

    def unexpected_union(*args, **kwargs):
        pytest.fail("Raster-only regridding should not compute footprint unions")

    monkeypatch.setattr(overlap, "union_all", unexpected_union)
    for weight in (None, _area_weight):
        field = grid_by_footprint_overlap(source, target, weight=weight)
        assert field.values.item() == 6.0 and field.status.item() == 0
        for attribute in ("covered_area_m2", "source_shape", "contributions", "contributors"):
            assert not hasattr(field, attribute)


def assert_same_fields(result, expected):
    for field in (result, expected):
        assert field.status.shape == field.values.shape
        assert field.status.dtype == np.dtype(np.int8)
    for name in ("values", "status"):
        actual = getattr(result, name)
        np.testing.assert_array_equal(actual, getattr(expected, name))
        assert not actual.flags.writeable


def assert_same_stencils(result, expected):
    assert result.grid is expected.grid
    assert result.source_shape == expected.source_shape
    np.testing.assert_array_equal(result.covered_area_m2, expected.covered_area_m2)
    assert not result.covered_area_m2.flags.writeable
    for row, column in np.ndindex(result.grid.shape):
        assert result.contributors(row, column) == expected.contributors(row, column)
