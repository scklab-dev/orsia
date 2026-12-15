"""Check native scheduling independently of detector values."""

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pytest

from orsia_foundations.image import PixelAddress, PixelAddresses
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows
from orsia_instrument.acquisition.reads import (
    CalibratedReads,
    DetectorReads,
    MeasurementStatus,
    ReadFlag,
    ReadSensitivity,
)
from orsia_instrument.acquisition.scheduling import ReadSchedule
from orsia_instrument.level1.calibration import RadiometricCalibration, calibrate


def schedule():
    p = PixelAddresses(
        np.zeros((4, 2), dtype=np.intp),
        ("chip", "other chip"),
        np.array([0, 0, 1, 0], dtype=np.intp),
        ("positive", "negative"),
        np.array([0, -1, 1, 0], dtype=np.intp),
    )
    return ReadSchedule(
        epoch=datetime(2026, 1, 1, tzinfo=UTC),
        read_ids=np.array([40, 20, 21, 50], dtype=np.int64),
        pixels=p,
        accumulation_bounds_s=np.array([[0, 2], [0, 1], [0, 1], [2, 4]], dtype=np.float64),
        windows=OpticalWindows(
            np.array([[[0, 2]], [[0, 1]], [[0, 0]], [[2, 3]]], dtype=np.float64),
            np.array([[0.5], [0.5], [0], [1]], dtype=np.float64),
        ),
    )


def test_read_order_is_native_and_independent_detectors_can_share_local_indices():
    t = schedule()
    np.testing.assert_array_equal(t.read_ids, [40, 20, 21, 50])
    np.testing.assert_array_equal(t.accumulation_durations_s, [2, 1, 1, 2])
    assert not t.read_ids.flags.writeable and not t.accumulation_bounds_s.flags.writeable
    s = t.select(np.array([2, 0, 1], dtype=np.int64))
    assert s.epoch == t.epoch and s.pixels.at(0) == PixelAddress("other chip", 0, 0, "negative")
    np.testing.assert_array_equal(s.read_ids, [21, 40, 20])
    np.testing.assert_array_equal(s.windows.bounds_s, t.windows.bounds_s[[2, 0, 1]])
    np.testing.assert_array_equal(s.windows.transmittance, [[0], [0.5], [0.5]])
    np.testing.assert_array_equal(t.select(np.array([False, True, False, False])).read_ids, [20])
    assert t.select(slice(0, 0)).read_ids.size == 0


def test_shared_optical_history_checked_by_physical_address_and_reset():
    t = schedule()
    transmission = np.array([[0.5], [0.25], [0], [1]], dtype=np.float64)
    with pytest.raises(ValueError, match="common optical history"):
        replace(t, windows=OpticalWindows(t.windows.bounds_s, transmission))
    with pytest.raises(ValueError, match="distinct read times"):
        replace(t, pixels=replace(t.pixels, detector_index=np.zeros(4, dtype=np.intp)))
    with pytest.raises(ValueError, match="one address"):
        replace(t, read_ids=t.read_ids[:2])
    with pytest.raises(ValueError, match="inside accumulation"):
        replace(t, windows=OpticalWindows(t.windows.bounds_s + 2))
    with pytest.raises(ValueError, match="unique"):
        t.select(np.array([1, 1], dtype=np.int64))
    with pytest.raises(IndexError):
        t.select(np.array([4], dtype=np.int64))
    with pytest.raises(ValueError, match="mask"):
        t.select(np.array([True]))
    with pytest.raises(ValueError, match="int64"):
        t.select(cast(Any, np.array([1], dtype=np.int32)))
    with pytest.raises(ValueError, match="slice or a vector"):
        t.select(cast(Any, np.array([[1]], dtype=np.int64)))


def test_raw_reads_distinguish_zero_missing_and_keep_flags_in_native_order():
    t = schedule()
    dn = np.array([0, 0, 30, 40], dtype=np.uint32)
    received = np.array([True, False, True, True])
    flags = np.array([0, 0, ReadFlag.SUSPECT | ReadFlag.ADC_LOW_CLIP, 0], dtype=np.uint32)
    reads = DetectorReads(t, dn, received, flags)
    dn[:] = 1
    received[:] = True
    assert reads.dn[0] == reads.dn[1] == 0
    assert reads.received[0] and not reads.received[1]
    assert reads.flags[2] == ReadFlag.SUSPECT | ReadFlag.ADC_LOW_CLIP
    assert not reads.dn.flags.writeable
    with pytest.raises(ValueError, match="received"):
        replace(reads, received=received[:2])
    with pytest.raises(ValueError, match="flag bit"):
        replace(reads, flags=np.full(4, 1 << 29, dtype=np.uint32))


def test_calibrated_axis_keeps_value_support_response_and_bias_separate():
    t = schedule()
    values = np.array([0.0, np.nan, -2.0, 3.0], dtype=np.float64)
    status = np.array(
        [
            MeasurementStatus.VALID,
            MeasurementStatus.MISSING_READ,
            MeasurementStatus.VALID,
            MeasurementStatus.INCOMPLETE_SUPPORT,
        ],
        dtype=np.uint8,
    )
    valid = np.array([True, False, True, True])
    bias = np.zeros(4, dtype=np.float32)
    reads = CalibratedReads(
        t, "radiance", "unit", values, valid, np.zeros(4, dtype=np.uint32), status, native_bias=bias
    )
    values[2] = 50
    bias[:] = 7
    assert reads.valid[3] and reads.values[2] == -2 and reads.native_bias is not None
    assert reads.native_bias.dtype == np.float32 and not reads.native_bias.any()
    assert reads.response is None and reads.covariance_provider is None
    with pytest.raises(ValueError, match="finite"):
        replace(reads, valid=np.ones(4, dtype=np.bool_))
    with pytest.raises(ValueError, match="status code"):
        replace(reads, status=np.full(4, 250, dtype=np.uint8))
    with pytest.raises(ValueError, match="native bias"):
        replace(reads, native_bias=np.zeros(3, dtype=np.float32))

    normalization = ReadSensitivity(
        t,
        TimeInterval(t.epoch, 0, 4),
        "radiance",
        "unit",
        "calibrated band",
        np.ones(4, dtype=np.float64),
    )

    class Response:
        sensitivity = normalization
        space = MeasurementSpace(("read",), (4,), "radiance", "unit")
        domain = np.zeros(4, dtype=np.bool_)

        def predict(self, field, positions=None):
            raise AssertionError("constructing calibrated reads must not evaluate the response")

    response = Response()
    with pytest.raises(ValueError, match="share the sensitivity"):
        replace(reads, response=response)
    joined = replace(reads, sensitivity=normalization, response=response)
    assert joined.response is response and joined.valid[0] and not response.domain[0]
    response.space = MeasurementSpace(("read",), (4,), "radiance", "wrong unit")
    with pytest.raises(ValueError, match="response space"):
        replace(joined, response=response)


def test_calibration_accumulates_dark_through_missing_dn_and_resets_by_pixel():
    t = schedule()
    raw = DetectorReads(
        t,
        np.array([3, 0, 5, 3], dtype=np.uint32),
        np.array([True, False, True, True]),
        np.zeros(4, dtype=np.uint32),
    )
    visits = []

    def rate(schedule, i):
        assert schedule is t
        visits.append(i)
        return (3, 2, 1, 1)[i]

    def error_model(detector, values, valid, background):
        assert background.timing is t and not background.increment_e.any()
        assert detector is raw and not values.flags.writeable and not valid.flags.writeable
        return np.zeros(4, dtype=np.float32), None

    cal = RadiometricCalibration(
        ReadSensitivity.resolve(
            t,
            2,
            validity=TimeInterval(t.epoch, 0, 4),
            quantity="radiance",
            unit="unit",
            convention="calibrated band",
        ),
        2,
        1,
        rate,
        error_model,
    )
    result = calibrate(raw, cal)
    assert visits == [0, 1, 2, 3] and result.response is None and result.native_bias is not None
    np.testing.assert_array_equal(result.values, [-0.5, np.nan, np.nan, 1])
    np.testing.assert_array_equal(
        result.status,
        [
            MeasurementStatus.VALID,
            MeasurementStatus.MISSING_READ,
            MeasurementStatus.NO_OPENING,
            MeasurementStatus.VALID,
        ],
    )
    unknown = calibrate(raw, replace(cal, dark_rate_e_s=lambda _, i: None if i == 1 else 1))
    assert unknown.status[0] == MeasurementStatus.MISSING_CALIBRATION and unknown.valid[3]
    bad = calibrate(
        raw,
        replace(
            cal,
            sensitivity=replace(cal.sensitivity, electrons_per_unit=np.zeros(4, dtype=np.float64)),
        ),
    )
    assert bad.status[0] == MeasurementStatus.INVALID_SENSITIVITY
    clipped = calibrate(
        replace(raw, flags=np.array([ReadFlag.ADC_HIGH_CLIP, 0, 0, 0], dtype=np.uint32)),
        replace(cal, error_model=None),
    )
    assert clipped.status[0] == MeasurementStatus.SATURATED
    with pytest.raises(ValueError, match="nonnegative"):
        calibrate(raw, replace(cal, dark_rate_e_s=-1))
    with pytest.raises(ValueError, match="finite"):
        calibrate(raw, replace(cal, dark_rate_e_s=np.nan))
    missing = calibrate(raw, replace(cal, gain_e_per_dn=lambda *_: None))
    assert missing.status[0] == MeasurementStatus.MISSING_CALIBRATION
    later = replace(cal.sensitivity, validity=TimeInterval(t.epoch, 1, 4))
    assert calibrate(raw, replace(cal, sensitivity=later)).valid[3]


def test_shared_history_compares_physical_windows_not_slot_partition():
    t = schedule()
    bounds = np.array(
        [[[0, 0.5], [0.5, 2]], [[0, 1], [1, 1]], [[0, 0], [0, 0]], [[2, 3], [3, 3]]],
        dtype=np.float64,
    )
    t = replace(t, windows=OpticalWindows(bounds))
    np.testing.assert_array_equal(t.read_ids, [40, 20, 21, 50])
    with pytest.raises(ValueError, match="common optical history"):
        replace(
            t,
            windows=OpticalWindows(
                bounds, np.array([[0.5, 1], [1, 0], [0, 0], [1, 0]], dtype=np.float64)
            ),
        )
