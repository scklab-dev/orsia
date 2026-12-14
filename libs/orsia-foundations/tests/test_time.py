"""Check shared elapsed-SI time contracts independently of a calendar conversion backend."""

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from orsia_foundations.radiometry import PupilTimeBreaks
from orsia_foundations.time import TimeInterval, validate_times, validate_utc_epoch

EPOCH = datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC)


@pytest.mark.parametrize("tz", [None, timezone(timedelta(hours=1))])
def test_epoch_requires_explicit_zero_offset(tz):
    with pytest.raises(ValueError, match="UTC epoch"):
        validate_utc_epoch(EPOCH.replace(tzinfo=tz))


@pytest.mark.parametrize("start, stop", [(np.nan, 0), (0, np.inf), (-np.inf, 0), (2, 1)])
def test_interval_rejects_nonfinite_or_reversed_bounds(start, stop):
    with pytest.raises(ValueError, match="finite and ordered"):
        TimeInterval(EPOCH, start, stop)


@pytest.mark.parametrize("times", [(np.nan,), (0, np.inf), (2, 1), (2, 2)])
def test_pupil_time_breaks_reject_nonfinite_or_nonstrict_times(times):
    with pytest.raises(ValueError, match="finite and strictly increasing"):
        PupilTimeBreaks(EPOCH, times)


def test_closed_intervals_contain_endpoints_and_intersect_at_a_single_instant():
    left = TimeInterval(EPOCH, -1.0, 1.0)
    same_epoch = EPOCH.replace(tzinfo=timezone(timedelta(0), "Zero offset"))
    right = TimeInterval(same_epoch, 1.0, 3.0)
    instant = TimeInterval(EPOCH, 1.0, 1.0)

    assert left.contains_time(-1.0)
    assert left.contains_time(1.0)
    assert not left.contains_time(np.nan)
    assert not left.contains_time(1.1)
    assert left.contains(instant)
    assert not left.contains(right)
    assert left.intersection(right) == right.intersection(left) == instant
    assert left.intersection(TimeInterval(EPOCH, 2.0, 3.0)) is None


def test_interval_operations_disallow_mixed_epochs():
    first = TimeInterval(EPOCH, 0.0, 2.0)
    second = TimeInterval(EPOCH + timedelta(days=1), 0.0, 2.0)
    for operation in (first.contains, first.intersection):
        with pytest.raises(ValueError, match="same UTC epoch"):
            operation(second)


def test_batch_accepts_both_endpoints_in_any_order_and_repeats():
    validity = TimeInterval(EPOCH, -1.0, 1.0)
    validate_times(np.array([1.0, -1.0, 1.0], dtype=np.float64), validity)
    validate_times(np.empty(0, dtype=np.float64), validity)


@pytest.mark.parametrize(
    "times",
    [
        [0.0],
        np.array([0], dtype=np.int64),
        np.array([0.0], dtype=np.float32),
        np.array([[0.0]], dtype=np.float64),
        np.array(0.0, dtype=np.float64),
        np.array([np.nan], dtype=np.float64),
        np.array([np.inf], dtype=np.float64),
    ],
)
def test_batch_rejects_invalid_representation_or_values(times):
    with pytest.raises(ValueError, match="times must"):
        validate_times(times)


def test_batch_does_not_clip_to_validity():
    validity = TimeInterval(EPOCH, -1.0, 1.0)
    times = np.array([0.0, 1.01, -1.0], dtype=np.float64)
    validate_times(times)
    with pytest.raises(ValueError, match="closed validity interval"):
        validate_times(times, validity)
