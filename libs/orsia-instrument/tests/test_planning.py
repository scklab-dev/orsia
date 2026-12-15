"""Check scan timing against analytic motion along the WGS84 equator."""

from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.pose import OpticalFrame
from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.ellipsoid import WGS84_SEMIMAJOR_AXIS_M
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    SlitSpectrometer,
)
from orsia_instrument.planning import plan_scan

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
VALIDITY = TimeInterval(EPOCH, -0.5, 0.9)
CAMERA = GenericCamera(
    EntranceOptics(0.5, 0.01, 1.0),
    FixedFilterImager(OpticalFilter(1.0), IdealPointImage()),
    FocalPlaneArray.single(Detector("chip", (2, 2), (30e-6, 60e-6), 0.8)),
)


def equatorial_track(speed_m_s=100.0, *, pointing_rate=0.0, acceleration=0.0):
    def poses(times_s):
        # The pupil and its nadir point have equal angular speed but different radii.
        distance = speed_m_s * times_s + 0.5 * acceleration * times_s**2
        longitude = distance / WGS84_SEMIMAJOR_AXIS_M
        zeros = np.zeros_like(times_s)
        radial = np.column_stack((np.cos(longitude), np.sin(longitude), zeros))
        angle = longitude + pointing_rate * times_s
        north = np.column_stack((zeros, zeros, np.ones_like(times_s)))
        east = np.column_stack((-np.sin(angle), np.cos(angle), zeros))
        rotation = np.stack((north, east, np.cross(north, east)), axis=-1)
        return (WGS84_SEMIMAJOR_AXIS_M + 500_000.0) * radial, rotation

    return OpticalPoseModel(VALIDITY, poses, optical_frame=OpticalFrame(("x", "y", "z")))


def test_scan_uses_nadir_speed_for_period_and_gap_independently_of_pointing():
    def scan(rate):
        return plan_scan(
            CAMERA,
            pose_track=equatorial_track(pointing_rate=rate),
            along_track_gsd_m=50.0,
            across_track_gsd_m=30.0,
            along_track_gap_m=5.0,
        ).resolve()

    timing = scan(0.0)
    assert timing.epoch == EPOCH
    # 100 m/s at nadir: 0.45 s integrating, 0.05 s idle. The third read would be late.
    expected = np.repeat(np.array([[-0.5, -0.05], [0.0, 0.45]], dtype=np.float64), 4, axis=0)
    np.testing.assert_allclose(timing.accumulation_bounds_s, expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(timing.windows.bounds_s[:, 0], timing.accumulation_bounds_s)
    np.testing.assert_array_equal(scan(-0.001).accumulation_bounds_s, timing.accumulation_bounds_s)


def test_scan_uses_selected_midpoint_and_default_continuous_integration():
    # At t=0.4 s the trace moves at 200 m/s. Keep the same cadence over the interval.
    timing = plan_scan(
        CAMERA,
        pose_track=equatorial_track(acceleration=250.0),
        scan_interval=TimeInterval(EPOCH, 0.1, 0.7),
        along_track_gsd_m=50.0,
        across_track_gsd_m=30.0,
        pixels=lambda frame: [(frame, 1)],
    ).resolve()
    np.testing.assert_array_equal(timing.read_ids, [1, 7])
    bounds = timing.accumulation_bounds_s
    np.testing.assert_allclose(bounds, [[0.1, 0.35], [0.35, 0.6]], rtol=0, atol=1e-10)
    assert bounds[0, 1] == bounds[1, 0]


def test_scan_checks_slit_row_pitch_in_the_objective_focal_plane():
    slit = SlitSpectrometer(
        slit_x_bounds_m=(-1e-5, 1e-5),
        slit_y_bounds_m=(-1e-4, 1e-4),
        reference_detector_rc=(0.5, 0.5),
        reference_wavelength_nm=500.0,
        magnification_xy=(1.0, -3.0),
        dispersion_m_per_nm=1e-5,
        optical_psf=IdealPointImage(),
    )
    plan = plan_scan(
        GenericCamera(CAMERA.entrance, slit, CAMERA.fpa),
        pose_track=equatorial_track(),
        along_track_gsd_m=50.0,
        across_track_gsd_m=20.0,
    )
    assert len(plan.detector.cycles) == 8


@pytest.mark.parametrize(
    "along, across, gap, error",
    [
        (50.0, 60.0, 0.0, "nadir pitch"),
        (50.0, np.nan, 0.0, "across_track_gsd_m"),
        (np.inf, 30.0, 0.0, "along_track_gsd_m"),
        (50.0, 30.0, -1.0, "along_track_gap_m"),
        (50.0, 30.0, 50.0, "along_track_gap_m"),
    ],
)
def test_scan_rejects_incompatible_distances(along, across, gap, error):
    with pytest.raises(ValueError, match=error):
        plan_scan(
            CAMERA,
            pose_track=equatorial_track(),
            along_track_gsd_m=along,
            across_track_gsd_m=across,
            along_track_gap_m=gap,
        )


@pytest.mark.parametrize(
    "track, interval, error",
    [
        (equatorial_track(0.0, pointing_rate=0.001), VALIDITY, "nadir speed"),
        (equatorial_track(), TimeInterval(EPOCH, 0.0, 0.0), "positive time"),
        (equatorial_track(), TimeInterval(EPOCH, -1.0, 0.0), "covering"),
    ],
)
def test_scan_requires_resolvable_nadir_motion(track, interval, error):
    with pytest.raises(ValueError, match=error):
        plan_scan(
            CAMERA,
            pose_track=track,
            along_track_gsd_m=50.0,
            across_track_gsd_m=30.0,
            scan_interval=interval,
        )
