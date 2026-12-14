"""Reuse supplied footprint support without a pose or instrument model."""

from dataclasses import replace

import numpy as np
import pytest
from shapely import box

from orsia_geometry.earth.footprints import FootprintSupport
from orsia_geometry.remap.footprints.gridding import ValuesWithFootprints, grid_by_footprint_overlap
from orsia_geometry.remap.grids.rectilinear import LocalRectilinearGrid

ORIGIN = (0.0, 0.0)


def test_supplied_footprints_regrid_without_pose_or_calibration():
    valid = np.array([True, False], dtype=np.bool_)
    polygons = (box(0, 0, 2, 2), box(1, 0, 3, 2))
    values = np.array([2.4, np.nan], dtype=np.float32)
    source = ValuesWithFootprints(
        quantity="column density",
        unit="mol m^-2",
        values=values,
        valid=valid,
        support=FootprintSupport(ORIGIN, polygons),
    )
    valid[:] = False
    grid = LocalRectilinearGrid.regular(ORIGIN, southwest_m=(0, 0), step_m=(1, 2), shape=(1, 3))
    field, stencils = grid_by_footprint_overlap(source, grid, with_stencils=True)
    np.testing.assert_allclose(field.values, [[2.4, 2.4, np.nan]])
    np.testing.assert_array_equal(stencils.covered_area_m2, [[2, 2, 0]])
    np.testing.assert_array_equal(field.status, [[0, 0, 2]])
    assert stencils.contributors(0, 1)[0].source_index == 0
    with pytest.raises(ValueError, match="aligned with the footprint support"):
        replace(source, support=FootprintSupport(ORIGIN, (polygons[0],)))
    with pytest.raises(ValueError, match="nonblank"):
        replace(source, unit=" ")
