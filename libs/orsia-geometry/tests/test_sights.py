"""Exercise dated contacts and footprint unions without any radiometric input."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from orsia_foundations.arrays import FloatDenseMatrix
from orsia_foundations.image import PixelAddress, PixelAddresses
from orsia_foundations.pose import EarthFrame, OpticalFrame, Rotation3, Vector3
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows
from orsia_geometry.footprints import PixelFootprintStatus, compare_footprints
from orsia_geometry.sights import (
    FootprintDiscretization,
    GroundLocations,
    LinesOfSight,
    MissingBoundary,
    locate_centers,
    locate_footprints,
)
from orsia_geometry.terrain import GroundHitStatus, Wgs84Terrain

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
FRAME = OpticalFrame(("sample", "line", "look"))
RULE = FootprintDiscretization(0.003, 0.25, 0.1)


def f64(x):
    return np.array(x, dtype=np.float64)


def pixels(size):
    return PixelAddresses(
        np.column_stack((np.zeros(size, dtype=np.intp), np.arange(size, dtype=np.intp))),
        ("chip",),
        np.zeros(size, dtype=np.intp),
        (),
        np.full(size, -1, dtype=np.intp),
    )


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def rectangle(left, right, bottom=-0.001, top=0.001):
    return unit(f64([[left, bottom, 1], [right, bottom, 1], [right, top, 1], [left, top, 1]]))


class Pose:
    optical_frame = FRAME
    earth_frame: EarthFrame = "ITRF"
    validity = TimeInterval(EPOCH, 0, 3)

    def at(self, t_s: float) -> tuple[Vector3, Rotation3]:
        return f64([6378137 + 100_000, 0, 0]), f64([[0, 0, -1], [1, 0, 0], [0, -1, 0]])


@dataclass(frozen=True)
class Viewing:
    optical_frame = FRAME
    shift: float = 0

    def center_los(self, pixel: PixelAddress, t_s: float) -> Vector3 | None:
        if pixel.col == 1:
            return f64([0, 0, -1])
        if pixel.col == 2:
            return None
        return unit(f64([self.shift, 0, 1]))

    def field_boundary(
        self, pixel: PixelAddress, t_s: float
    ) -> tuple[FloatDenseMatrix[np.float64], ...] | MissingBoundary:
        ring = rectangle(self.shift - 0.002, self.shift + 0.002)
        if pixel.col == 1:
            return ring, rectangle(self.shift - 0.001, self.shift + 0.001, -0.0003, 0.0003)[::-1]
        if pixel.col == 2 and t_s >= 0.5:
            return MissingBoundary.INCOMPLETE_CHARACTERIZATION
        if pixel.col == 3:
            return ring, rectangle(self.shift + 0.003, self.shift + 0.004)
        return (ring,)


def test_centres_and_optical_frame_identity():
    loc = locate_centers(
        pixels(4), f64([0, 1, 2, 4]), Viewing(), Pose(), Wgs84Terrain("ellipsoid"), epoch_utc=EPOCH
    )
    assert_array_equal(
        loc.status,
        [
            GroundHitStatus.HIT,
            GroundHitStatus.OFF_EARTH,
            GroundHitStatus.MISSING_OPTICS,
            GroundHitStatus.MISSING_POSE,
        ],
    )
    assert_allclose(loc.xyz[0], [0, 0, 0], atol=1e-10)
    assert np.isnan(loc.xyz[1:]).all()
    assert_array_equal(loc.wgs84_xy(), loc.xyz[:, :2])
    supplied = replace(loc, xyz=f64([[0.5, 0.3, np.nan], [np.nan] * 3, [np.nan] * 3, [np.nan] * 3]))
    assert_allclose(supplied.wgs84_xy()[0], [0.5, 0.3])
    assert not supplied.xyz.flags.writeable
    with pytest.raises(ValueError, match="same optical frame and UTC epoch"):
        locate_centers(
            pixels(4),
            f64([0, 1, 2, 3]),
            Viewing(),
            Pose(),
            Wgs84Terrain("ellipsoid"),
            epoch_utc=EPOCH + timedelta(seconds=1),
        )


def test_footprint_selection_empty_partial_disjoint_and_holes():
    bounds = OpticalWindows(f64([[[0, 0]], [[0, 1]], [[0, 1]], [[0, 1]], [[4, 5]]]))
    subsets = np.array([3, 2, 0, 4, 1], dtype=np.intp)
    result = locate_footprints(
        pixels(5),
        bounds,
        Viewing(),
        Pose(),
        Wgs84Terrain("ellipsoid"),
        RULE,
        epoch_utc=EPOCH,
        positions=subsets,
    )
    s = PixelFootprintStatus
    assert_array_equal(result.status, [s.COMPLETE, s.INCOMPLETE, s.EMPTY, s.INCOMPLETE, s.INVALID])
    assert_array_equal(np.diff(result.pixel_offsets), [2, 1, 0, 0, 0])
    assert result.contours_at(0)[0].shape[1] == 2 and not result.contours_at(0)[0].flags.writeable
    with pytest.raises(IndexError):
        result.contours_at(7)
    with pytest.raises(ValueError, match="distinct"):
        locate_footprints(
            pixels(5),
            bounds,
            Viewing(),
            Pose(),
            Wgs84Terrain("ellipsoid"),
            RULE,
            epoch_utc=EPOCH,
            positions=np.array([1, 1], dtype=np.intp),
        )


def test_empty_footprint_selection_retains_terrain_crs():
    terrain = Wgs84Terrain("ellipsoid")
    result = locate_footprints(
        pixels(1),
        OpticalWindows(f64([[[0, 1]]])),
        Viewing(),
        Pose(),
        terrain,
        RULE,
        epoch_utc=EPOCH,
        positions=np.empty(0, dtype=np.intp),
    )
    assert result.crs == terrain.horizontal_crs
    assert result.status.size == 0
    assert_array_equal(result.pixel_offsets, [0])
    assert result.vertices_xy.shape == (0, 2)


def test_compare_two_dated_field_supports_without_values_or_raster():
    bounds = OpticalWindows(f64([[[0, 1]]]))
    terrain = Wgs84Terrain("ellipsoid")
    aa = locate_footprints(pixels(1), bounds, Viewing(), Pose(), terrain, RULE, epoch_utc=EPOCH)
    bb = locate_footprints(
        pixels(1), bounds, Viewing(0.001), Pose(), terrain, RULE, epoch_utc=EPOCH
    )
    a_b = compare_footprints(aa, bb, area_crs="EPSG:32631")
    assert a_b.area_a_m2 is not None and a_b.area_b_m2 is not None
    assert_allclose([a_b.area_a_m2, a_b.area_b_m2], [80_000, 80_000], rtol=0.003)
    frac_a, frac_b = a_b.fractions_a_b
    assert frac_a is not None and frac_b is not None
    assert_allclose([frac_a, frac_b], [0.75, 0.75], rtol=1e-4)


def test_exposure_union_can_fill_a_hole_with_an_island_and_later_patches():
    outer = rectangle(-0.004, 0.004, -0.004, 0.004)

    class NestedViewing(Viewing):
        def field_boundary(self, pixel, t_s):
            if pixel.col == 1:
                return (outer,)
            if t_s < 0.5:
                hole = rectangle(-0.002, 0.002, -0.002, 0.002)[::-1]
                island = rectangle(-0.001, 0.001, -0.001, 0.001)
                return outer, hole, island
            # Cover the rest of the hole without covering the centre of the island.
            return (
                rectangle(-0.003, -0.0005, -0.003, 0.003),
                rectangle(0.0005, 0.003, -0.003, 0.003),
                rectangle(-0.001, 0.001, -0.003, -0.0005),
                rectangle(-0.001, 0.001, 0.0005, 0.003),
            )

    terrain = Wgs84Terrain("ellipsoid")
    result = locate_footprints(
        pixels(2),
        OpticalWindows(f64([[[0, 1]], [[0, 1]]])),
        NestedViewing(),
        Pose(),
        terrain,
        RULE,
        epoch_utc=EPOCH,
    )
    assert_array_equal(result.status, PixelFootprintStatus.COMPLETE)
    measured = compare_footprints(
        result,
        result,
        area_crs="EPSG:32631",
        use_a=np.array([True, False]),
        use_b=np.array([False, True]),
    )
    a, b = measured.fractions_a_b
    assert a is not None and b is not None
    assert_allclose([a, b], [1, 1], atol=1e-12, rtol=0)


def test_view_contract_errors_and_explicit_missing_sight():
    rays = f64([[0, 0, 1], [np.nan] * 3])
    index = np.array([0, -1], dtype=np.intp)
    sight = LinesOfSight(rays, (FRAME,), index)
    assert sight.at(1) is None
    known = sight.at(0)
    assert (
        known is not None
        and known.optical_frame is FRAME
        and not known.unit_direction.flags.writeable
    )
    with pytest.raises(IndexError):
        sight.at(-1)
    with pytest.raises(ValueError, match="explicit unknown"):
        replace(sight, frame_index=np.array([0, 1], dtype=np.intp))
    with pytest.raises(ValueError, match="unit vectors"):
        replace(sight, unit_directions=rays * 2)
    with pytest.raises(ValueError, match="ground x/y units"):
        GroundLocations(
            f64([[0, 0, np.nan]]),
            np.array([0], dtype=np.uint8),
            "EPSG:4326",
            "WGS84",
            ("metre", "metre", "metre"),
        )
    with pytest.raises(ValueError, match="positive finite"):
        replace(RULE, ground_tolerance_m=0)
    with pytest.raises(ValueError, match="aligned to pixels"):
        locate_centers(
            pixels(1), f64([]), Viewing(), Pose(), Wgs84Terrain("ellipsoid"), epoch_utc=EPOCH
        )
    with pytest.raises(ValueError, match="full pixel axis"):
        locate_footprints(
            pixels(1),
            OpticalWindows(f64([[[0, 1]], [[0, 1]]])),
            Viewing(),
            Pose(),
            Wgs84Terrain("ellipsoid"),
            RULE,
            epoch_utc=EPOCH,
        )
    with pytest.raises(ValueError, match="surface must be"):
        Wgs84Terrain(cast(Any, "unknown"))
