"""Contract and analytic references for point sampling of loaded elevation grids."""

from typing import Any, cast

import numpy as np
import pytest

from orsia_geometry.earth.terrain import ElevationGrid


def _polynomial(y, x):
    return 5 + 2 * y - 3 * x + 7 * y**3 - 11 * x**3 + 13 * y**2 * x**3


def test_quadratic_reproduces_tensor_polynomial_on_nonuniform_three_by_three_grid():
    def reference(y, x):
        return 5 + 2 * y - 3 * x + 7 * y**2 - 11 * x**2 + 13 * y**2 * x**2

    y = np.array([-0.8, -0.2, 1.0], dtype=np.float64)
    x = np.array([-0.4, -0.1, 0.8], dtype=np.float64)
    grid = ElevationGrid(y / 16, np.pi + x / 16, reference(y[:, None], x), height_ceiling_m=100)
    query_y = np.array([[-0.4], [0.0], [0.9]], dtype=np.float64)
    query_x = np.array([0.6, -0.25, 0.1, 0.6], dtype=np.float64)
    expected = reference(query_y, query_x)
    heights = grid.heights_at(query_y / 16, -np.pi + query_x / 16, method="quadratic")
    assert heights.shape == expected.shape and heights.dtype == np.float64
    np.testing.assert_allclose(heights, expected, rtol=0, atol=1e-9)


def test_cubic_reproduces_tensor_polynomial_on_nonuniform_antimeridian_grid():
    y = np.array([-0.8, -0.2, 0.1, 0.7, 1.0], dtype=np.float64)
    x = np.array([-0.4, -0.1, 0.3, 0.8], dtype=np.float64)
    lat = y / 16
    lon = np.pi + x / 16
    heights = _polynomial(y[:, None], x)
    grid = ElevationGrid(lat, lon, heights, height_ceiling_m=400)
    query_y = np.array([[-0.4], [0.0], [0.9]], dtype=np.float64)
    query_x = np.array([0.6, -0.25, 0.1, 0.6], dtype=np.float64)
    query_lon = -np.pi + query_x / 16
    expected = _polynomial(query_y, query_x)
    cubic = grid.heights_at(query_y / 16, query_lon, method="cubic")
    assert cubic.shape == expected.shape and cubic.dtype == np.float64
    np.testing.assert_allclose(cubic, expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(grid.heights_at(lat[:, None], lon, method="cubic"), heights)
    linear = grid.heights_at(query_y / 16, query_lon)
    np.testing.assert_array_equal(linear, grid.heights_at(query_y / 16, query_lon, method="linear"))
    assert np.max(np.abs(linear - expected)) > 0.1


@pytest.mark.parametrize("method", ["linear", "quadratic", "cubic"])
def test_point_modes_preserve_exact_nodes_and_do_not_extrapolate(method):
    axis = np.array([0.0, 0.125, 0.25, 0.5], dtype=np.float64)
    heights = np.arange(16, dtype=np.float64).reshape(4, 4)
    heights[1, 1] = np.nan
    grid = ElevationGrid(axis, axis, heights, height_ceiling_m=50)
    # The first and penultimate values are exact nodes whose selected cells have nodata.
    lon = np.array([0.0, 0.125, 0.5, 0.0, np.nextafter(0.5, np.inf)], dtype=np.float64)
    lat = np.array([0.0, 0.125, 0.5, 0.125, 0.0], dtype=np.float64)
    np.testing.assert_array_equal(
        grid.heights_at(lat, lon, method=method), [0, np.nan, 15, 4, np.nan]
    )
    assert grid.heights_at(np.empty((0, 1), dtype=np.float64), lon, method=method).shape == (0, 5)
    assert np.isnan(grid.heights_at(np.nextafter(0.0, -np.inf), 0.125, method=method))


@pytest.mark.parametrize("method", ["quadratic", "cubic"])
def test_spline_rejects_any_nodata_if_an_in_grid_query_is_off_node(method):
    axis = np.array([0.0, 0.125, 0.25, 0.5], dtype=np.float64)
    heights = np.arange(16, dtype=np.float64).reshape(4, 4)
    heights[0, 0] = np.nan
    grid = ElevationGrid(axis, axis, heights, height_ceiling_m=50)
    # The off-node query in a complete cell would succeed for linear sampling.
    query = np.array([0.125, 0.375], dtype=np.float64)
    np.testing.assert_array_equal(grid.heights_at(query, query), [5, 12.5])
    with pytest.raises(ValueError, match="grid without nodata"):
        grid.heights_at(query, query, method=method)
    assert np.isnan(grid.heights_at(0.0625, 0.0625))


@pytest.mark.parametrize("method, size, minimum", [("quadratic", 2, "three"), ("cubic", 3, "four")])
@pytest.mark.parametrize("short_axis", [0, 1])
def test_spline_rejects_short_axes_even_for_exact_nodes(method, size, minimum, short_axis):
    shape = (size, 4) if short_axis == 0 else (4, size)
    rows, columns = shape
    grid = ElevationGrid(
        np.arange(rows, dtype=np.float64) / 8,
        np.arange(columns, dtype=np.float64) / 8,
        np.zeros(shape, dtype=np.float64),
        height_ceiling_m=50,
    )
    with pytest.raises(ValueError, match=f"at least {minimum} nodes on each axis"):
        grid.heights_at(0.0, 0.0, method=method)
    with pytest.raises(ValueError, match="height interpolation method must be"):
        grid.heights_at(0.0, 0.0, method=cast(Any, "nearest"))
