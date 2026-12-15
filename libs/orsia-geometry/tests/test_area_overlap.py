"""Check footprint unions, metric areas, and slice-independent area interpolation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from orsia_geometry.footprints import (
    AreaCoverage,
    CoverageStatus,
    FootprintOverlap,
    PixelFootprints,
    PixelFootprintStatus,
    compare_footprints,
)
from orsia_geometry.grids import RasterGrid
from orsia_geometry.sampling import AreaOverlap, SamplingStatus, resample

CRS = "EPSG:32631"
S = PixelFootprintStatus


def box(left, right, bottom=0, top=1):
    return [[left, bottom], [right, bottom], [right, top], [left, top]]


def regions(cells, statuses=None, *, crs=CRS, shape=None):
    vertices, contours, pixels = [], [0], [0]
    for cell in cells:
        for contour in cell:
            vertices.extend(contour)
            contours.append(len(vertices))
        pixels.append(len(contours) - 1)
    return PixelFootprints(
        np.array(vertices, dtype=np.float64).reshape(-1, 2),
        np.array(contours, dtype=np.intp),
        np.array(pixels, dtype=np.intp),
        np.array([S.COMPLETE] * len(cells) if statuses is None else statuses, dtype=np.uint8),
        crs,
        shape,
    )


def test_union_excludes_hole_and_supports_disjoint_components_without_grid():
    surrounding = regions(
        [[box(0, 3, 0, 1)], [box(0, 3, 2, 3)], [box(0, 1, 1, 2), box(2, 3, 1, 2)]]
    )
    area = compare_footprints(surrounding, regions([[box(0, 3, 0, 3)]]), area_crs=CRS)
    assert area == FootprintOverlap(8, 9, 8)
    assert area.fractions_a_b == (1, 8 / 9)
    centre = regions([[box(1, 2, 1, 2)]])
    assert compare_footprints(surrounding, centre, area_crs=CRS).common_m2 == 0
    unknown = regions([[]], [S.INVALID])
    absent = regions([[]], [S.EMPTY])
    assert compare_footprints(unknown, surrounding, area_crs=CRS) == FootprintOverlap(None, 8, None)
    empty = compare_footprints(unknown, absent, area_crs=CRS)
    assert empty == FootprintOverlap(None, 0, 0) and empty.fractions_a_b == (None, None)
    assert compare_footprints(
        unknown, surrounding, area_crs=CRS, use_a=np.array([False])
    ) == FootprintOverlap(0, 8, 0)


def test_areas_for_mean_and_union_are_distinct_and_row_slices_independent():
    src = regions([[box(0, 2, 0, 2)], [box(1, 2, 0, 2)]], shape=(1, 2))
    grid = RasterGrid(CRS, (3, 0, 0, 0, 1, 0), (3, 1))
    values = np.array([[10, 40]], dtype=np.float32)
    overlap = AreaOverlap(source=src, area_crs=CRS).prepare(
        values, admit=np.ones_like(values, dtype=np.bool_), target_grid=grid
    )
    assert overlap.source is src and overlap.target is grid
    # Ask for coverage first and examine rows in reverse order.
    coverage = overlap.coverage(slice(0, 3))
    assert_allclose(coverage.fraction_rc.ravel(), [2 / 3, 2 / 3, 0])
    assert_array_equal(coverage.known_union_m2.ravel(), [2, 2, 0])
    expected = [[2 / 3, 1 / 3], [2 / 3, 1 / 3], [0, 0]]
    values[:] = 0
    for i in [2, 0, 1]:
        s = slice(i, i + 1)
        assert_allclose(overlap.coefficients(s).toarray(), [expected[i]])
        assert_array_equal(overlap.coverage(s).known_union_m2, coverage.known_union_m2[s])
    actual, code = resample(overlap)
    assert actual.dtype == np.float32
    assert_array_equal(actual[:, 0], [20, 20, np.nan])
    assert_array_equal(code, [SamplingStatus.OK, SamplingStatus.OK, SamplingStatus.NO_CONTRIBUTION])


def test_rotated_nominal_cells_equal_explicit_cells():
    grid = RasterGrid(CRS, (2, 1, 10, 1, -3, 20), (1, 2))
    rings = [[[10, 20], [12, 21], [13, 18], [11, 17]], [[12, 21], [14, 22], [15, 19], [13, 18]]]
    explicit = regions([[rings[0]], [rings[1]]], shape=(1, 2))
    source = np.array([[1, 4]], dtype=np.float64)
    shifted = RasterGrid(CRS, (2, 1, 100, 1, -3, 20), (1, 2))
    with_grid = AreaOverlap(source=grid, target_cells=explicit, area_crs=CRS).prepare(
        source, admit=np.array([[True, True]]), target_grid=shifted
    )
    actual, status = resample(with_grid)
    assert_array_equal(actual, source)
    assert_array_equal(status, SamplingStatus.OK)
    assert_array_equal(with_grid.coverage(slice(0, 1)).cell_m2, [[7, 7]])


def test_shared_overlap_matches_serial_results_when_rows_finish_out_of_order():
    grid = RasterGrid(CRS, (1, 0, 0, 0, 1, 0), (3, 1))
    source = regions([[box(0, 0.5, 0, 2)]], shape=(1, 1))
    method = AreaOverlap(source=source, area_crs=CRS).prepare(
        np.array([[7]], dtype=np.float64), admit=np.array([[True]]), target_grid=grid
    )

    def evaluate(row):
        rows = slice(row, row + 1)
        value, code = method.evaluate(rows)
        return value, code, method.coverage(rows).fraction_rc

    reference = [evaluate(i) for i in range(3)]
    for workers in (2, 3):
        complete = Event()

        def delayed_first(gate):
            assert gate.wait(timeout=10)
            return evaluate(0)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            first = pool.submit(delayed_first, complete)
            later = [pool.submit(evaluate, i) for i in [1, 2]]
            try:
                tail = [job.result(timeout=10) for job in later]
                assert not first.done()
            finally:
                complete.set()
            results = [first.result(timeout=10), *tail]
        for actual, expected in zip(results, reference, strict=True):
            for value, baseline in zip(actual, expected, strict=True):
                assert_array_equal(value, baseline)


def test_incomplete_pieces_mean_and_projection_failure():
    src = regions(
        [[box(0, 1)], [box(1, 2)], []], [S.COMPLETE, S.INCOMPLETE, S.INVALID], shape=(1, 3)
    )
    tgt = regions(
        [[box(0, 2)], [box(4, 5)], [], [box(0, 1)]],
        [S.COMPLETE, S.COMPLETE, S.EMPTY, S.INCOMPLETE],
        shape=(1, 4),
    )
    values = np.array([[4, 8, np.nan]], dtype=np.float64)
    method = AreaOverlap(source=src, target_cells=tgt, area_crs=CRS).prepare(
        values, admit=np.array([[True, True, False]])
    )
    actual, codes = resample(method)
    assert_array_equal(actual, [[6, np.nan, np.nan, np.nan]])
    assert_array_equal(codes, [SamplingStatus.PARTIAL] * 2 + [SamplingStatus.INVALID_TARGET] * 2)
    coverage = method.coverage(slice(0, 1))
    assert_array_equal(coverage.known_union_m2, [[2, 0, 0, np.nan]])
    assert_array_equal(
        coverage.status_rc,
        [
            [CoverageStatus.INCOMPLETE] * 2
            + [CoverageStatus.NONPOSITIVE_AREA, CoverageStatus.INCOMPLETE]
        ],
    )
    assert np.isnan(coverage.fraction_rc).all()
    crossing = regions([[box(-179, 179, 5, 6)]], crs="EPSG:4326", shape=(1, 1))
    projection = AreaOverlap(source=src, target_cells=crossing, area_crs="EPSG:3857").prepare(
        values, admit=np.array([[True, False, False]])
    )
    assert projection.coverage(slice(0, 1)).status_rc.item() == CoverageStatus.UNRESOLVED_PROJECTION
    geographic = regions([[box(0, 1, 0, 1)]], crs="EPSG:4326", shape=(1, 1))
    both = compare_footprints(geographic, geographic, area_crs="EPSG:3857")
    assert both.common_m2 is not None and both.common_m2 > 1e10
    assert both.fractions_a_b == (1, 1)


@pytest.mark.parametrize(
    "issue", ["offset", "status", "shape", "crs", "empty", "few", "selfcross", "overlap", "nan"]
)
def test_footprint_contract(issue):
    valid = regions([[box(0, 2)]])
    with pytest.raises(ValueError):
        match issue:
            case "offset":
                replace(valid, polygon_offsets=np.array([1, 4], dtype=np.intp))
            case "status":
                replace(valid, status=cast(Any, np.array([1], dtype=np.intp)))
            case "shape":
                replace(valid, shape_rc=(1, 2))
            case "crs":
                replace(valid, crs="BAD_CRS")
            case "empty":
                replace(valid, status=np.array([S.EMPTY], dtype=np.uint8))
            case "few":
                regions([[box(0, 1)[:2]]])
            case "selfcross":
                regions([[[[0, 0], [1, 1], [1, 0], [0, 1]]]])
            case "overlap":
                regions([[box(0, 2), box(1, 3)]])
            case _:
                regions([[box(np.nan, 3)]])


def test_reject_inconsistent_overlap_inputs():
    unplaced = regions([[box(0, 1)]])
    grid = RasterGrid(CRS, (1, 0, 0, 0, 1, 0), (1, 1))
    values = np.array([[3]], dtype=np.float64)
    with pytest.raises(ValueError, match="requires placed"):
        AreaOverlap(source=unplaced, area_crs=CRS).prepare(
            values, admit=np.array([[True]]), target_grid=grid
        )
    method = AreaOverlap(source=grid, area_crs=CRS)
    with pytest.raises(ValueError, match="explicit target cells"):
        method.prepare(values, admit=np.array([[True]]))
    with pytest.raises(ValueError, match="source raster"):
        shifted = RasterGrid(CRS, (1, 0, 1, 0, 1, 0), (1, 1))
        method.prepare(values, admit=np.array([[True]]), source_grid=shifted, target_grid=grid)
    with pytest.raises(ValueError, match="source footprint shape"):
        method.prepare(values, admit=np.array([[1]]), target_grid=grid)
    with pytest.raises(ValueError, match="admitted source"):
        method.prepare(values * np.nan, admit=np.array([[True]]), target_grid=grid)
    with pytest.raises(ValueError, match="axes in metres"):
        compare_footprints(unplaced, unplaced, area_crs="EPSG:4326")
    with pytest.raises(ValueError, match="Boolean"):
        compare_footprints(unplaced, unplaced, area_crs=CRS, use_a=np.array([True, True]))
    with pytest.raises(ValueError, match="cannot exceed"):
        AreaCoverage(values * 2, values, np.zeros_like(values, dtype=np.uint8))
