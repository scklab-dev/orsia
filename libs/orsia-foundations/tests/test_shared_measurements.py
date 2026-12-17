"""Exercise the shared contracts that preserve alignment and physical support."""

from datetime import UTC, datetime, timedelta
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.image import PixelAddress, PixelAddresses
from orsia_foundations.indexing import checked_positions
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.radiometry import (
    PupilRay,
    RadianceSegment,
    TabulatedRadianceSpectrum,
    pupil_ray,
)
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows, TemporalSupports

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
COORDINATE = SpectralCoordinate.WAVENUMBER_CM1


def test_positions_preserve_request_order_and_c_order_indices():
    samples = np.arange(6, dtype=np.intp).reshape(2, 3).T
    requested = np.array([4, 0, 3], dtype=np.intp)
    result = checked_positions(requested, samples.size)
    requested[0] = 5
    np.testing.assert_array_equal(result, [4, 0, 3])
    np.testing.assert_array_equal(samples.ravel()[result], [2, 0, 4])
    assert checked_positions((), 0).dtype == np.intp
    np.testing.assert_array_equal(checked_positions(range(3), 3), [0, 1, 2])


@pytest.mark.parametrize(
    "selection",
    [
        [0, 0],
        [1, -1],
        [1, 3],
        [0, True],
        [0.0],
        {0, 1},
        "1",
        np.array([[0]], dtype=np.intp),
        np.array([0], dtype=np.uint8),
        np.array([-1], dtype=np.intp),
    ],
)
def test_positions_reject_misalignment_or_unsupported_representation(selection):
    with pytest.raises(ValueError):
        checked_positions(selection, 3)


def test_pixels_can_repeat_and_distinguish_port_and_detector():
    rc = np.array([[4, 2], [4, 2], [4, 2], [4, 2]], dtype=np.intp)
    detectors = np.array([0, 0, 1, 0], dtype=np.intp)
    ports = np.array([1, 1, 0, -1], dtype=np.intp)
    pixels = PixelAddresses(rc, ("A", "B"), detectors, ("first", "second"), ports)
    rc[0] = 0
    detectors[0] = 1
    ports[:] = -1
    assert [pixels.at(i) for i in range(4)] == [
        PixelAddress("A", 4, 2, "second"),
        PixelAddress("A", 4, 2, "second"),
        PixelAddress("B", 4, 2, "first"),
        PixelAddress("A", 4, 2),
    ]
    for array in (pixels.rc, pixels.detector_index, pixels.port_index):
        assert not array.flags.writeable and array.flags.c_contiguous
    with pytest.raises(IndexError):
        pixels.at(-1)


@pytest.mark.parametrize(
    "changes",
    [
        {"rc": np.array([[2, 1]], dtype=np.uint8)},
        {"rc": np.array([[1]], dtype=np.intp)},
        {"rc": np.array([[-1, 0]], dtype=np.intp)},
        {"detector_index": np.array([], dtype=np.intp)},
        {"detectors": ("A", "A")},
        {"ports": ("",)},
        {"port_index": np.array([-2], dtype=np.intp)},
        {"port_index": np.array([0], dtype=np.intp)},
    ],
)
def test_pixel_addresses_reject_invalid_rows_and_label_tables(changes):
    valid = dict(
        rc=np.array([[2, 1]], dtype=np.intp),
        detectors=("A",),
        detector_index=np.array([0], dtype=np.intp),
        ports=(),
        port_index=np.array([-1], dtype=np.intp),
    )
    with pytest.raises(ValueError):
        PixelAddresses(**(valid | changes))


def test_scalar_pixel_and_measurement_space_validate_labels_and_axes():
    with pytest.raises(ValueError, match="nonnegative"):
        PixelAddress("A", 1, -1)
    assert MeasurementSpace(("row", "col"), (2, 3), "transmission", "1").shape == (2, 3)
    with pytest.raises(ValueError, match="one nonnegative"):
        MeasurementSpace(("row", "col"), (2,), "transmission", "1")
    with pytest.raises(ValueError, match="nonempty"):
        MeasurementSpace(("read",), (1,), "transmission", "")


def test_windows_snapshot_and_allow_adjacent_or_empty_half_open_slots():
    bounds = np.array([[[0, 1], [1, 2], [2, 2]]], dtype=np.float64)
    transmission = np.array([[0.5, 1, 0]], dtype=np.float64)
    windows = OpticalWindows(bounds, transmission)
    bounds[:] = 0
    transmission[:] = 0
    np.testing.assert_array_equal(windows.bounds_s, [[[0, 1], [1, 2], [2, 2]]])
    assert windows.transmittance is not None
    np.testing.assert_array_equal(windows.transmittance, [[0.5, 1, 0]])
    assert not windows.bounds_s.flags.writeable and not windows.transmittance.flags.writeable
    no_opening = OpticalWindows(np.empty((2, 0, 2), dtype=np.float64))
    assert no_opening.bounds_s.shape == (2, 0, 2) and no_opening.transmittance is None


@pytest.mark.parametrize(
    "bounds,transmission,dtype",
    [
        ([0, 1], None, np.float64),
        ([[[0, 1]]], None, np.float32),
        ([[[0, np.inf]]], None, np.float64),
        ([[[1, 0]]], None, np.float64),
        ([[[0, 2], [1, 3]]], None, np.float64),
        ([[[0, 0]]], [[0.5]], np.float64),
        ([[[0, 1]]], [[0]], np.float64),
        ([[[0, 1]]], [1], np.float64),
    ],
)
def test_windows_reject_invalid_bounds_or_transmission(bounds, transmission, dtype):
    with pytest.raises(ValueError):
        OpticalWindows(
            np.array(bounds, dtype=dtype),
            None if transmission is None else np.array(transmission, dtype=np.float64),
        )


def test_supports_distinguish_known_empty_from_unknown_and_check_intervals_per_position():
    other_epoch = EPOCH + timedelta(days=1)
    bounds = np.array([[1, 2], [4, 5], [0, 2]], dtype=np.float64)
    offsets = np.array([0, 2, 2, 2, 3], dtype=np.intp)
    index = np.array([0, 0, -1, 1], dtype=np.intp)
    supports = TemporalSupports(bounds, offsets, (EPOCH, other_epoch), index)
    index[:] = 0
    assert supports.epochs_utc == (EPOCH, other_epoch)
    np.testing.assert_array_equal(supports.epoch_index, [0, 0, -1, 1])
    for field in (supports.bounds_s, supports.offsets, supports.epoch_index):
        assert not field.flags.writeable


@pytest.mark.parametrize(
    "bounds,offsets,index,epoch",
    [
        ([0, 1], [0, 1], [0], EPOCH),
        ([[1, 1]], [0, 1], [0], EPOCH),
        ([[1, 2]], [0], [0], EPOCH),
        ([[1, 2]], [1, 1], [0], EPOCH),
        ([[1, 2]], [0, 0], [0], EPOCH),
        ([[1, 2]], [0, 2, 1], [0, 0], EPOCH),
        ([[1, 2]], [0, 1], [[0]], EPOCH),
        ([[1, 2]], [0, 1], [1], EPOCH),
        ([[1, 2]], [0, 1], [-1], EPOCH),
        ([[1, 2]], [0, 1], [0], datetime(2026, 1, 1)),
        ([[1, 3], [2, 4]], [0, 2], [0], EPOCH),
    ],
)
def test_supports_reject_invalid_sparse_representation(bounds, offsets, index, epoch):
    with pytest.raises(ValueError):
        TemporalSupports(
            np.array(bounds, dtype=np.float64),
            np.array(offsets, dtype=np.intp),
            (epoch,),
            np.array(index, dtype=np.intp),
        )


def test_table_preserves_coincident_endpoints_gaps_and_segment_precision():
    points = np.array([2000, 2100], dtype=np.float32)
    density = np.array([1, 2], dtype=np.float64)
    first = RadianceSegment(points, density)
    second = RadianceSegment(
        np.array([2100, 2200], dtype=np.float64), np.zeros(2, dtype=np.float32)
    )
    third = RadianceSegment(np.array([2400, 2500], dtype=np.float64), np.ones(2, dtype=np.float64))
    table = TabulatedRadianceSpectrum(COORDINATE, (first, second, third))
    points[1], density[1] = 0, 0
    assert table.coordinate is COORDINATE and table.segments == (first, second, third)
    assert first.points.dtype == np.float32 and first.density.dtype == np.float64
    assert first.points[-1] == second.points[0] and first.density[-1] != second.density[0]
    assert second.points[-1] < third.points[0]
    assert not first.points.flags.writeable and not first.density.flags.writeable
    for segments in ((), (second, first), (first, first)):
        with pytest.raises(ValueError):
            TabulatedRadianceSpectrum(COORDINATE, segments)
    with pytest.raises(ValueError, match="coordinate"):
        TabulatedRadianceSpectrum(cast(Any, "nm"), (first,))


@pytest.mark.parametrize(
    "points,density",
    [
        ([1], [0]),
        ([[1, 2]], [0, 1]),
        ([1, np.inf], [0, 1]),
        ([0, 2], [0, 1]),
        ([2, 1], [0, 1]),
        ([1, 2], [[0], [1]]),
        ([1, 2], [-1, 1]),
        ([1, 2], [1, np.nan]),
    ],
)
def test_invalid_radiance_segment(points, density):
    with pytest.raises(ValueError):
        RadianceSegment(np.array(points, dtype=np.float64), np.array(density, dtype=np.float32))


def test_pupil_ray_checks_frame_time_and_retains_float64_vectors():
    origin = np.zeros(3, dtype=np.float64)
    direction = np.array([0, 0, 1], dtype=np.float64)

    class StaticPose:
        validity = TimeInterval(EPOCH, 0, 1)
        earth_frame = "ITRF"

        def at(self, t_s):
            return origin, np.eye(3, dtype=np.float64)

    pose = cast(Any, StaticPose())
    ray = pupil_ray(pose, direction, 0, epoch=EPOCH)
    origin[:] = 5
    np.testing.assert_array_equal(ray.origin_m, [0, 0, 0])
    np.testing.assert_array_equal(ray.unit_direction, direction)
    assert not ray.origin_m.flags.writeable and not ray.unit_direction.flags.writeable
    pose.earth_frame = "GCRS"
    with pytest.raises(ValueError, match="ITRF"):
        pupil_ray(pose, direction, 0, epoch=EPOCH)
    pose.earth_frame = "ITRF"
    with pytest.raises(ValueError, match="epoch"):
        pupil_ray(pose, direction, 0, epoch=EPOCH + timedelta(days=1))
    repeated = datetime(2024, 10, 27, 1, 30, tzinfo=ZoneInfo("Europe/London"), fold=1)
    pose.validity = TimeInterval(repeated, 0, 1)
    with pytest.raises(ValueError, match="epoch"):
        pupil_ray(pose, direction, 0, epoch=repeated.replace(fold=0))
    pupil_ray(pose, direction, 0, epoch=datetime(2024, 10, 27, 1, 30, tzinfo=UTC))
    pose.validity = TimeInterval(EPOCH, 0, 1)
    with pytest.raises(ValueError, match="interval"):
        pupil_ray(pose, direction, np.inf, epoch=EPOCH)
    with pytest.raises(ValueError, match="float64"):
        pupil_ray(pose, cast(Any, direction.astype(np.float32)), 0, epoch=EPOCH)
    with pytest.raises(ValueError, match="float64"):
        PupilRay(np.array([0.0, np.inf, 0.0], dtype=np.float64), direction, "ITRF")
    with pytest.raises(ValueError, match="unit"):
        PupilRay(origin, 2 * direction, "ITRF")
    with pytest.raises(ValueError, match="ITRF"):
        PupilRay(origin, direction, cast(Any, "GCRS"))
