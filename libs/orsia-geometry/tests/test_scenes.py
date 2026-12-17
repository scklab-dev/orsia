"""Check continuity and centring against exact projected rectangles."""

import numpy as np
import pytest

from orsia_geometry.footprints import CellIntersections, PixelFootprints
from orsia_geometry.geolocation.target import GroundPoint
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_geometry.scenes import continuous_scenes


def rectangle(start, stop, left, right):
    return np.array([[start, left], [stop, left], [stop, right], [start, right]], dtype=np.float64)


def evaluate(contours, site_s, site_x):
    grid = RasterGrid("EPSG:3857", (0, 22000, 0, 8000, 0, -4000), (1, 1))
    source = PixelFootprints.from_contours(
        contours, np.zeros(len(contours), dtype=np.uint8), grid.crs
    )
    overlap = CellIntersections(source, grid)
    # Translate the grid and the contours together to put the site at the CRS origin.
    shifted = RasterGrid(grid.crs, (0, 22000, -site_s, 8000, 0, -4000 - site_x), grid.shape)
    moved = tuple(tuple(ring - (site_s, site_x) for ring in rings) for rings in contours)
    source = PixelFootprints.from_contours(moved, source.status, grid.crs)
    groups = [[i] for i in range(len(contours))]
    actual = CellIntersections(source, shifted)
    assert actual.common(0, groups) == overlap.common(0, groups)
    return list(
        continuous_scenes(
            shifted,
            actual,
            {0: groups},
            GroundPoint(0, 0),
            20000,
            along_margin_pct=10,
            across_margin_pct=10,
        )
    )


@pytest.mark.parametrize(
    ("along", "across", "accepted"),
    [(8000, -600, True), (12000, 600, True), (10000, 601, False), (12001, 0, False)],
)
def test_inclusive_margins(along, across, accepted):
    result = evaluate(
        [(rectangle(0, 20000, -4000, 3000),), (rectangle(0, 20000, -3000, 4000),)], along, across
    )
    assert bool(result) == accepted
    if accepted:
        scene = result[0]
        assert scene.positions == (0, 1)
        assert (scene.along_error_m, scene.across_error_m) == (along - 10000, across)


def test_gap_and_point_contact_are_not_continuous():
    assert not evaluate(
        [(rectangle(0, 12000, -3000, 3000), rectangle(14000, 22000, -3000, 3000))], 10000, 0
    )
    assert not evaluate(
        [(rectangle(0, 10000, -3000, 0), rectangle(10000, 20000, 0, 3000))], 10000, 0
    )
