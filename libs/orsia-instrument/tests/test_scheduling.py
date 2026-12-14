"""Check the distinction between detector collection and global optical openings."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.timebase import OpticalWindows
from orsia_instrument import (
    AcquisitionPlan,
    CollectionCycle,
    Detector,
    DetectorSchedule,
    PixelAddress,
    ScheduledRead,
    ShutterSchedule,
    regular_frames,
)

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
PIXEL = PixelAddress("detector", 2, 1)
DETECTOR = Detector("chip", (2, 3), (12e-6, 12e-6), 0.9)


def test_regular_frames_share_boundaries_and_keep_only_complete_exposures():
    schedule = regular_frames(DETECTOR, start_s=0, stop_s=0.3, exposure_duration_s=0.1)
    timing = AcquisitionPlan(epoch=EPOCH, detector=schedule).resolve()
    assert timing.pixels.detectors == ("chip",)
    np.testing.assert_array_equal(timing.read_ids, np.arange(18))
    np.testing.assert_array_equal(
        timing.pixels.rc, [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]] * 3
    )
    np.testing.assert_array_equal(
        timing.accumulation_bounds_s, [[0, 0.1]] * 6 + [[0.1, 0.2]] * 6 + [[0.2, 0.3]] * 6
    )
    shorter = regular_frames(DETECTOR, 0, np.nextafter(0.3, 0), 0.1)
    assert shorter.cycles == schedule.cycles[:12]
    assert regular_frames(DETECTOR, 0, 0.09, 0.1).cycles == ()


def test_regular_frames_reuse_fixed_pixels_and_keep_read_times_when_shutter_closes():
    schedule = regular_frames(
        DETECTOR,
        start_s=-0.1,
        stop_s=0.2,
        exposure_duration_s=0.1,
        frame_period_s=0.2,
        pixels=iter([(1, 2), (0, 1)]),
    )
    shutter = ShutterSchedule(bounds_s=np.array([[-0.05, 0.15]], dtype=np.float64))
    timing = AcquisitionPlan(epoch=EPOCH, detector=schedule, shutter=shutter).resolve()
    np.testing.assert_array_equal(timing.read_ids, [1, 5, 7, 11])
    np.testing.assert_array_equal(timing.accumulation_bounds_s, [[-0.1, 0]] * 2 + [[0.1, 0.2]] * 2)
    np.testing.assert_array_equal(
        timing.windows.bounds_s[:, 0], [[-0.05, 0]] * 2 + [[0.1, 0.15]] * 2
    )


def test_frame_selection_preserves_native_ids_and_cadence_across_empty_frames():
    frames = []

    def select(frame):
        frames.append(frame)
        return ([(1, 0)], [], [(0, 2), (0, 0)])[frame]

    full = regular_frames(DETECTOR, 0, 1.2, 0.25, frame_period_s=0.4)
    sparse = regular_frames(DETECTOR, 0, 1.2, 0.25, frame_period_s=0.4, pixels=select)
    assert frames == [0, 1, 2]
    assert sparse.cycles == tuple(full.cycles[i] for i in (3, 12, 14))


@pytest.mark.parametrize(
    "start, stop, duration, period",
    [
        (1, 0, 1, None),
        (0, np.inf, 1, None),
        (0, 1, 0, None),
        (0, 1, np.nan, None),
        (0, 1, 1, 0.9),
        (0, 1, 1, np.inf),
        (1e16, 1e16 + 2, 1, None),
    ],
)
def test_regular_frames_reject_invalid_timing(start, stop, duration, period):
    with pytest.raises(ValueError):
        regular_frames(DETECTOR, start, stop, duration, frame_period_s=period)


def test_regular_frames_require_distinct_physical_pixels_within_each_frame():
    with pytest.raises(ValueError, match="outside the detector"):
        regular_frames(DETECTOR, 0, 1, 1, pixels=[(0, 3)])
    with pytest.raises(ValueError, match="distinct pixels"):
        regular_frames(DETECTOR, 0, 2, 1, pixels=lambda frame: [(0, 1), (0, frame)])


def test_collecting_state_ends_before_last_read_and_does_not_depend_on_shutter():
    cycle = CollectionCycle(
        pixel=PIXEL,
        reset_end_s=0,
        collection_stop_s=3,
        reads=(
            ScheduledRead(read_id=5, read_time_s=2),
            ScheduledRead(read_id=9, read_time_s=4),
        ),
    )
    detector = DetectorSchedule(cycles=(cycle,))
    shutter = ShutterSchedule(
        bounds_s=np.array([[0.5, 1], [2.5, 6]], dtype=np.float64),
        transmittance=np.array([0.25, 0.5], dtype=np.float64),
    )
    plan = AcquisitionPlan(epoch=EPOCH, shutter=shutter, detector=detector)
    assert detector.state_at(PIXEL, 1.5)
    assert not detector.state_at(PIXEL, 3)
    assert not detector.state_at(PixelAddress("other", 2, 1), 1.5)
    timing = plan.resolve()
    np.testing.assert_array_equal(timing.read_ids, [5, 9])
    np.testing.assert_array_equal(timing.pixels.rc, [PIXEL.rc, PIXEL.rc])
    np.testing.assert_array_equal(timing.accumulation_bounds_s, [[0, 2], [0, 4]])
    np.testing.assert_array_equal(
        timing.windows.bounds_s, [[[0.5, 1], [2, 2]], [[0.5, 1], [2.5, 3]]]
    )
    np.testing.assert_array_equal(timing.windows.transmittance, [[0.25, 0], [0.25, 0.5]])
    later = timing.select(slice(1, None))
    np.testing.assert_array_equal(later.windows.transmittance, [[0.25, 0.5]])


def test_global_openings_are_clipped_to_the_request_and_empty_intervals_omitted():
    bounds = np.array([[0, 2], [4, 6], [7, 8]], dtype=np.float64)
    shutter = ShutterSchedule(bounds_s=bounds)
    bounds[:] = 0
    np.testing.assert_array_equal(shutter.open_intervals(1, 7), [[1, 2], [4, 6]])
    assert shutter.open_intervals(2, 4).shape == (0, 2)
    np.testing.assert_array_equal(ShutterSchedule().open_intervals(-1, 1), [[-1, 1]])
    with pytest.raises(ValueError, match="finite, ordered bounds"):
        shutter.open_intervals(1, np.inf)


@pytest.mark.parametrize(
    "bounds, transmission, error",
    [
        (None, np.array([0.5], np.float64), "explicit shutter bounds"),
        (np.array([[0, 2], [1, 3]], np.float64), None, "nonoverlapping"),
        (np.array([[0, 1]], np.float64), np.array([0], np.float64), "positive transmittance"),
        (np.array([[0, 1]], np.float64), np.array([1.1], np.float64), "lie in"),
        (np.array([[0, 1]], np.float64), np.array([0.5, 0.5], np.float64), "window shape"),
    ],
)
def test_shutter_rejects_invalid_configuration(bounds, transmission, error):
    with pytest.raises(ValueError, match=error):
        ShutterSchedule(bounds_s=bounds, transmittance=transmission)


def test_detector_rejects_conflicting_cycles_or_ids():
    cycle = CollectionCycle(
        pixel=PIXEL, reset_end_s=0, reads=(ScheduledRead(read_id=5, read_time_s=4),)
    )
    with pytest.raises(ValueError, match="IDs must be unique"):
        DetectorSchedule(cycles=(cycle, replace(cycle, pixel=PixelAddress("other", 2, 1))))
    with pytest.raises(ValueError, match="must not overlap"):
        DetectorSchedule(
            cycles=(
                cycle,
                replace(cycle, reset_end_s=1, reads=(ScheduledRead(read_id=6, read_time_s=7),)),
            )
        )
    with pytest.raises(ValueError, match="distinct pixels"):
        DetectorSchedule.from_windows([("detector", range(2), range(1))] * 2, lambda _: ())
    with pytest.raises(ValueError, match="cycles for the selected pixel"):
        DetectorSchedule.from_windows([("other", range(2, 3), range(1, 2))], lambda _: (cycle,))


def test_windows_and_read_selection_keep_detector_identity_in_caller_order():
    west = PixelAddress("west", 0, 0)
    east = PixelAddress("east", 0, 0)
    ids = {west: 5, east: 2}

    def cycles(pixel):
        read = ScheduledRead(read_id=ids[pixel], read_time_s=4)
        return (CollectionCycle(pixel=pixel, reset_end_s=0, reads=(read,)),)

    schedule = DetectorSchedule.from_windows(
        [("west", range(1), range(1)), ("east", range(1), range(1))], cycles
    )
    timing = AcquisitionPlan(epoch=EPOCH, detector=schedule).resolve()
    assert timing.pixels.detectors == ("west", "east")
    np.testing.assert_array_equal(timing.read_ids, [5, 2])

    reordered = timing.select(np.array([-1, 0], dtype=np.int64))
    assert tuple(reordered.pixels.at(i).detector for i in range(2)) == ("east", "west")
    np.testing.assert_array_equal(reordered.read_ids, [2, 5])
    assert timing.select(np.array([False, True], dtype=np.bool_)).pixels.at(0).detector == "east"
    assert timing.select(slice(0, 0)).pixels.rc.shape == (0, 2)
    with pytest.raises(ValueError, match="one address per read ID"):
        replace(timing, pixels=reordered.select(slice(1)).pixels)


def test_collection_cycle_requires_ordered_reads_after_reset():
    read = ScheduledRead(read_id=5, read_time_s=4)
    cycle = CollectionCycle(pixel=PIXEL, reset_end_s=0, reads=(read,))
    with pytest.raises(ValueError, match="at least one read"):
        replace(cycle, reads=())
    with pytest.raises(ValueError, match="ordered after reset"):
        replace(cycle, reads=(read, replace(read, read_id=6, read_time_s=3)))
    with pytest.raises(ValueError, match="between reset and the final read"):
        replace(cycle, collection_stop_s=5)


def test_decoded_reads_must_agree_on_their_shared_history():
    plan = AcquisitionPlan(
        epoch=EPOCH,
        detector=DetectorSchedule(
            cycles=(
                CollectionCycle(
                    pixel=PIXEL,
                    reset_end_s=0,
                    reads=(
                        ScheduledRead(read_id=5, read_time_s=4),
                        ScheduledRead(read_id=6, read_time_s=5),
                    ),
                ),
            )
        ),
    )
    timing = plan.resolve()
    with pytest.raises(ValueError, match="common optical history"):
        replace(
            timing,
            windows=OpticalWindows(
                timing.windows.bounds_s, np.array([[0.5], [1]], dtype=np.float64)
            ),
        )
    with pytest.raises(ValueError, match="same reset"):
        replace(
            timing,
            accumulation_bounds_s=np.array([[0, 4], [1, 5]], np.float64),
            windows=OpticalWindows(np.array([[[0, 4]], [[1, 5]]], np.float64)),
        )
