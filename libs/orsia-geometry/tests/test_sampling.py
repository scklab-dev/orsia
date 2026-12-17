"""Verify row-sliced samples, statuses and their fixed native-coordinate operators."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from scipy.sparse import vstack

from orsia_geometry.grids import CenterGrid, RasterGrid
from orsia_geometry.sampling import (
    Bilinear,
    Nearest,
    SamplingStatus,
    TargetToSourceMap,
    positions_between_grids,
    resample,
)


def coordinates(a):
    return np.array(a, dtype=np.float64)


def status(a):
    return np.array(a, dtype=np.uint8)


def mapping():
    points = coordinates([[[0.5, 0.5], [1, 0], [1, 2]], [[0, 0.5], [0, 1], [1, 2.01]]])
    return TargetToSourceMap(points, np.zeros((2, 3), dtype=np.uint8), (2, 3))


@pytest.mark.parametrize("kind", [Bilinear, Nearest])
def test_order_and_chunks_are_invariant_and_mask_admission_is_strict(kind):
    values = np.array([[0, 4, np.nan], [8, 12, 16]], dtype=np.float32)
    admit = np.isfinite(values)
    method = kind(mapping())
    interp = method.prepare(values, admit=admit)
    second = interp.coefficients(slice(1, 2))
    first = interp.coefficients(slice(0, 1))
    all_weights = vstack((first, second), format="csr")
    full_weights = interp.coefficients(slice(0, 2))
    assert full_weights.dtype == np.float64 and full_weights.shape == (6, 6)
    np.testing.assert_array_equal(all_weights.toarray(), full_weights.toarray())
    values[:] = 99
    admit[:] = False
    output, codes = resample(interp)
    assert output.dtype == np.float32 and codes.dtype == np.uint8
    expected = [[6, 8, 16], [2, 4, np.nan]] if kind is Bilinear else [[12, 8, 16], [4, 4, np.nan]]
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(codes, [0, 0, 0, 0, 0, 1])
    masked = method.prepare(np.ones((2, 3), dtype=np.float64), admit=admit)
    output, codes = resample(masked)
    assert np.isnan(output).all()
    np.testing.assert_array_equal(codes, [3, 3, 3, 3, 3, 1])
    assert masked.coefficients(slice(0, 2)).nnz == 0
    for rows in (slice(None), slice(1, 0), slice(0, 1, 2), slice(-1, 2), slice(0, 3)):
        with pytest.raises(ValueError, match="explicit"):
            interp.evaluate(rows)


def test_map_status_has_exact_dtype_and_keeps_non_spatial_failure():
    points = coordinates([[[np.nan, np.nan], [0, 1]]])
    m = TargetToSourceMap(points, status([[2, 0]]), (1, 2))
    points[0, 0] = 0
    interp = Bilinear(m).prepare(coordinates([[2, 5]]), admit=np.ones((1, 2), dtype=np.bool_))
    y, codes = resample(interp)
    np.testing.assert_array_equal(y, [[np.nan, 5]])
    np.testing.assert_array_equal(codes, [SamplingStatus.SOURCE_GAP, SamplingStatus.OK])
    assert not m.positions_rc.flags.writeable
    for invalid in (
        dict(status=status([[5, 0]])),
        dict(status=cast(Any, np.zeros((1, 2), dtype=np.int16))),
        dict(positions_rc=points),
        dict(source_shape=(0, 2)),
    ):
        with pytest.raises(ValueError):
            replace(m, **cast(Any, invalid))
    with pytest.raises(ValueError, match="Boolean"):
        Nearest(m).prepare(coordinates([[1, 2]]), admit=np.ones((2, 1), dtype=np.bool_))
    with pytest.raises(ValueError, match="finite"):
        Nearest(m).prepare(coordinates([[1, np.nan]]), admit=np.ones((1, 2), dtype=np.bool_))


def test_projected_sheared_grid_uses_half_pixels_and_inverts_in_its_own_crs():
    crs = "EPSG:32631"
    source = RasterGrid(crs, (200, 30, 500000, 20, -100, 5500000), (3, 3))
    # Shift the target by 0.25 source rows and 0.5 source columns.
    shifted = RasterGrid(crs, (200, 30, 500107.5, 20, -100, 5499985), (2, 2))
    src, dst = CenterGrid.from_raster(source), CenterGrid.from_raster(shifted)
    mapping, support = positions_between_grids(src, dst, working_crs=crs)
    assert support.all() and not support.flags.writeable
    assert not mapping.status.any()
    np.testing.assert_allclose(
        mapping.positions_rc, [[[0.25, 0.5], [0.25, 1.5]], [[1.25, 0.5], [1.25, 1.5]]], atol=1e-10
    )
    identity, _ = positions_between_grids(src, src, working_crs=crs)
    assert not identity.status.any()
    np.testing.assert_array_equal(identity.positions_rc[0, 0], [0, 0])


def test_centres_wrap_across_antimeridian():
    raster = RasterGrid("EPSG:4326", (1, 0, 179, 0, 1, -0.5), (1, 2))
    centres = CenterGrid.from_raster(raster)
    np.testing.assert_allclose(centres.lon, [[179.5, -179.5]], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(centres.lat, [[0, 0]])


def test_wgs84_centres_convert_affine_validate_and_distinguish_gaps_from_ambiguity():
    raster = RasterGrid("EPSG:4326", (2, 0.5, 3, 0.25, -2, 10), (1, 2))
    centers = CenterGrid.from_raster(raster)
    np.testing.assert_allclose(centers.lon, [[4.25, 6.25]], atol=1e-14)
    np.testing.assert_allclose(centers.lat, [[9.125, 9.375]], atol=1e-14)
    with pytest.raises(ValueError, match="paired"):
        CenterGrid(coordinates([[np.nan]]), coordinates([[0]]))
    with pytest.raises(ValueError, match="aligned"):
        CenterGrid(coordinates([[0]]), cast(Any, np.array([[0]], dtype=np.float32)))
    source = CenterGrid(coordinates([[0, 0, 0]]), coordinates([[179, -179, 179]]))
    target = CenterGrid(coordinates([[0, 0, np.nan]]), coordinates([[180, 0, np.nan]]))
    m, _ = positions_between_grids(source, target, working_crs="EPSG:4326")
    np.testing.assert_array_equal(m.status, [[4, 1, 7]])
    gap = CenterGrid(coordinates([[0, np.nan, 0]]), coordinates([[179, np.nan, -179]]))
    m, valid = positions_between_grids(gap, target, working_crs="EPSG:4326")
    np.testing.assert_array_equal(m.status, [[2, 2, 7]])
    np.testing.assert_array_equal(valid, [[True, False, True]])
    for crs in ("invalid CRS", "EPSG:4978"):
        with pytest.raises(ValueError, match="CRS"):
            positions_between_grids(source, target, working_crs=crs)


@pytest.mark.parametrize("problem", ["shape", "code", "nonfinite", "inconsistent", "dtype"])
def test_generic_row_protocol_checks_status_values_and_slice_consistency(problem):
    class ThirdParty:
        source_shape = (1, 1)
        target_shape = (2, 8200)

        def evaluate(self, rows):
            assert rows.stop - rows.start == 1
            values = np.ones((1, 8200), dtype=np.float32)
            codes = np.zeros(8200, dtype=np.uint8)
            if rows.start == 1:
                match problem:
                    case "shape":
                        codes = codes[:-1]
                    case "code":
                        codes[0] = 255
                    case "nonfinite":
                        values[0, 0] = np.inf
                    case "inconsistent":
                        codes[0] = SamplingStatus.OUTSIDE_DOMAIN
                    case _:
                        values = values.astype(np.float64)
            return values, codes

    with pytest.raises(ValueError):
        resample(ThirdParty())
