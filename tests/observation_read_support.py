"""Provide a native read axis with admitted, absent and saturated reads for tests."""

from datetime import UTC, datetime

import numpy as np

from orsia_foundations.image import PixelAddresses
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows
from orsia_instrument.acquisition.reads import CalibratedReads, MeasurementStatus, ReadSensitivity
from orsia_instrument.acquisition.scheduling import ReadSchedule


def reads():
    n = 5
    pixels = PixelAddresses(
        np.zeros((n, 2), dtype=np.intp),
        ("chip",),
        np.zeros(n, dtype=np.intp),
        (),
        np.full(n, -1, dtype=np.intp),
    )
    starts = np.arange(n, dtype=np.float64)
    t = ReadSchedule(
        epoch=datetime(2026, 1, 1, tzinfo=UTC),
        read_ids=np.arange(n, dtype=np.int64),
        pixels=pixels,
        accumulation_bounds_s=np.column_stack((starts, starts + 1)),
        windows=OpticalWindows(np.empty((n, 0, 2), dtype=np.float64)),
    )
    return CalibratedReads(
        t,
        "radiance",
        "W m^-2 sr^-1 nm^-1",
        np.array([3, np.nan, -1, 0, np.nan], dtype=np.float64),
        np.array([True, False, True, True, False]),
        np.zeros(n, dtype=np.uint32),
        np.array(
            [
                0,
                MeasurementStatus.MISSING_READ,
                0,
                MeasurementStatus.INCOMPLETE_SUPPORT,
                MeasurementStatus.SATURATED,
            ],
            dtype=np.uint8,
        ),
        sensitivity=ReadSensitivity(
            t,
            TimeInterval(t.epoch, 0, n),
            "radiance",
            "W m^-2 sr^-1 nm^-1",
            "test normalization",
            np.ones(n, dtype=np.float64),
        ),
    )
