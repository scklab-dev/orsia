"""Check scan timing against analytic motion along the WGS84 equator."""

from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.ellipsoid import WGS84_SEMIMAJOR_AXIS_M
from orsia_geometry.frames import CartesianStates
from orsia_geometry.geolocation.pose import OpticalMount, OpticalPoseModel, Platform
from orsia_geometry.geolocation.travel import ground_speeds
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FixedFilterOptics,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    SlitOptics,
)
from orsia_instrument.acquisition.forecast import AcquisitionMode
from orsia_instrument.acquisition.planning import plan_scan
from orsia_instrument.instruments import DetectorCalibration, FixedFilterImager

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
VALIDITY = TimeInterval(EPOCH, -0.5, 0.9)
CAMERA = GenericCamera(
    EntranceOptics(0.5, 0.01, 1.0),
    FixedFilterOptics(OpticalFilter(1.0), IdealPointImage()),
    FocalPlaneArray.single(Detector("chip", (2, 2), (30e-6, 60e-6), 0.8)),
)


def equatorial_track(speed_m_s=100.0, *, target_speed=None, acceleration=0.0):
    def poses(times_s):
        # The pupil and its nadir point have equal angular speed but different radii.
        distance = speed_m_s * times_s + 0.5 * acceleration * times_s**2
        longitude = distance / WGS84_SEMIMAJOR_AXIS_M
        zeros = np.zeros_like(times_s)
        radial = np.column_stack((np.cos(longitude), np.sin(longitude), zeros))
        origins = (WGS84_SEMIMAJOR_AXIS_M + 500_000.0) * radial
        angle = longitude
        if target_speed is not None:
            target = target_speed * times_s / WGS84_SEMIMAJOR_AXIS_M
            offset = origins - WGS84_SEMIMAJOR_AXIS_M * np.column_stack(
                (np.cos(target), np.sin(target), zeros)
            )
            angle = np.arctan2(offset[:, 1], offset[:, 0])
        north = np.column_stack((zeros, zeros, np.ones_like(times_s)))
        east = np.column_stack((-np.sin(angle), np.cos(angle), zeros))
        rotation = np.stack((north, east, np.cross(north, east)), axis=-1)
        return origins, rotation

    return OpticalPoseModel(VALIDITY, poses)


def looking_away(times):
    origins, rotations = equatorial_track().evaluate(times)
    rotations[:, :, 1:] *= -1
    return origins, rotations


def imager(**options):
    return FixedFilterImager(
        entrance=CAMERA.entrance,
        fpa=CAMERA.fpa,
        filter=OpticalFilter(1.0, band_id="a"),
        optical_psf=IdealPointImage(),
        detector_calibration=DetectorCalibration(1.0, 0.0, 0.0),
        **options,
    )


def test_mirror_halves_ground_speed_and_doubles_period_at_fixed_step():
    instrument = imager(along_track_gap_m=5.0)

    def scan(track):
        return instrument.plan_acquisition(pose_track=track, along_track_gsd_m=25.0).resolve()

    nominal = scan(equatorial_track())
    slow = scan(equatorial_track(target_speed=50))
    assert slow.epoch == EPOCH
    expected = np.repeat(
        np.array([[-0.5, -0.1], [0.0, 0.4], [0.5, 0.9]], dtype=np.float64), 4, axis=0
    )
    np.testing.assert_allclose(slow.accumulation_bounds_s, expected, rtol=0, atol=4e-9)
    np.testing.assert_allclose(np.diff(nominal.accumulation_bounds_s[::4, 0]), 0.25)
    np.testing.assert_array_equal(slow.windows.bounds_s[:, 0], slow.accumulation_bounds_s)
    for track in (equatorial_track(50), equatorial_track(0, target_speed=50)):
        np.testing.assert_allclose(scan(track).accumulation_bounds_s, expected, rtol=0, atol=4e-9)


def test_acceleration_changes_each_period_and_preserves_frame_selection():
    timing = plan_scan(
        CAMERA,
        pose_track=equatorial_track(acceleration=250.0),
        scan_interval=TimeInterval(EPOCH, 0.1, 0.7),
        along_track_gsd_m=50.0,
        pixels=lambda frame: [(frame, 1)],
    ).resolve()
    np.testing.assert_array_equal(timing.read_ids, [1, 7])
    bounds = timing.accumulation_bounds_s
    np.testing.assert_allclose(
        100 * bounds + 125 * bounds**2, [[11.25, 61.25], [61.25, 111.25]], rtol=0, atol=1e-8
    )
    assert bounds[0, 1] == bounds[1, 0]


@pytest.mark.parametrize("exposure_s", [None, 0.01])
def test_last_complete_frame_at_orbital_speed(exposure_s):
    plan = plan_scan(
        CAMERA,
        pose_track=equatorial_track(7000),
        along_track_gsd_m=70,
        exposure_s=exposure_s,
        pixels=[(0, 0)],
    )
    bounds = plan.resolve().accumulation_bounds_s
    assert len(bounds) == 140
    assert bounds[-1, 1] == VALIDITY.stop_s


def test_distance_accumulates_through_reversal():
    # From t=-0.5 to 0 and back to 0.5 the sight covers 25 m each way.
    timing = plan_scan(
        CAMERA,
        pose_track=equatorial_track(0, acceleration=200),
        scan_interval=TimeInterval(EPOCH, -0.5, 0.5),
        along_track_gsd_m=50,
    ).resolve()
    np.testing.assert_allclose(timing.accumulation_bounds_s[::4], [[-0.5, 0.5]])


def test_default_column_pitch_changes_with_height_at_each_start():
    track = equatorial_track()

    def ascending(times):
        origins, rotations = track.evaluate(times)
        return origins - rotations[:, :, 2] * (times[:, None] * 100_000), rotations

    plan = imager(exposure_s=0.1).plan_acquisition(pose_track=OpticalPoseModel(VALIDITY, ascending))
    bounds = plan.resolve().accumulation_bounds_s[::4]
    np.testing.assert_allclose(bounds[:, 1] - bounds[:, 0], 0.1)
    np.testing.assert_allclose(np.diff(bounds[:, 0]), 0.3 + 0.06 * bounds[:-1, 0], atol=1e-9)
    assert bounds[-1, 0] + 0.3 + 0.06 * bounds[-1, 0] > VALIDITY.stop_s


def test_scan_uses_slit_row_pitch_in_the_objective_focal_plane():
    slit = SlitOptics(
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
    )
    np.testing.assert_allclose(
        plan.resolve().accumulation_bounds_s[::4, 0], np.arange(7) * 0.2 - 0.5, atol=1e-9
    )


def test_instrument_requires_predicted_motion_even_with_fixed_exposure():
    with pytest.raises(TypeError, match="period_s"):
        imager(period_s=0.6)
    instrument = imager(exposure_s=0.2)
    with pytest.raises(TypeError, match="pose_track"):
        instrument.plan_acquisition(scan_interval=VALIDITY)  # pyrefly: ignore[missing-argument]
    with pytest.raises(ValueError, match="motion"):
        instrument.plan_acquisition(pose_track=equatorial_track(0))


def test_fixed_exposure_rejects_overlap_and_spatial_gap():
    with pytest.raises(ValueError, match="overlap"):
        imager(exposure_s=0.25).plan_acquisition(pose_track=equatorial_track(acceleration=100))
    with pytest.raises(ValueError, match="gap"):
        imager(exposure_s=0.15, along_track_gap_m=5).plan_acquisition(pose_track=equatorial_track())


@pytest.mark.parametrize("along, gap", [(np.inf, 0), (50, -1), (50, 50), (None, 31)])
def test_scan_rejects_incompatible_distances(along, gap):
    with pytest.raises(ValueError, match="along_track"):
        plan_scan(
            CAMERA, pose_track=equatorial_track(), along_track_gsd_m=along, along_track_gap_m=gap
        )


@pytest.mark.parametrize(
    "track, interval, error",
    [
        (equatorial_track(0), VALIDITY, "motion"),
        (OpticalPoseModel(VALIDITY, looking_away), VALIDITY, "intersect"),
        (equatorial_track(), TimeInterval(EPOCH, 0.0, 0.0), "positive time"),
        (equatorial_track(), TimeInterval(EPOCH, -1.0, 0.0), "covering"),
    ],
)
def test_scan_requires_resolvable_ground_motion(track, interval, error):
    with pytest.raises(ValueError, match=error):
        plan_scan(CAMERA, pose_track=track, scan_interval=interval)


def test_prediction_resumes_the_original_ground_clock():
    speed = 5000.0
    track = equatorial_track(speed)

    def trajectory(times):
        p, _ = track.evaluate(times)
        velocity = (
            p[:, [1, 0, 2]]
            * np.array([-1.0, 1.0, 0.0], dtype=np.float64)
            * speed
            / WGS84_SEMIMAJOR_AXIS_M
        )
        return CartesianStates(EPOCH, "ITRF", times, p, velocity)

    platform = Platform(
        trajectory, frame="ITRF", validity=VALIDITY, attitude=lambda t: track.evaluate(t)[1]
    )
    mount = OpticalMount(np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
    mounted = imager().mount_on(platform, mount=mount)
    mode = AcquisitionMode(
        sequence=TimeInterval(EPOCH, 0.0, 0.05), along_track_gsd_m=50, pixels=((0, 0),)
    )
    whole = mounted.predict_acquisition(mode=mode, interval=mode.sequence).plan.resolve()
    resumed = mounted.predict_acquisition(
        mode=mode, interval=TimeInterval(EPOCH, 0.024, 0.05)
    ).plan.resolve()
    np.testing.assert_allclose(whole.accumulation_bounds_s[0], [0, 0.01], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(resumed.read_ids, [12, 16])
    np.testing.assert_array_equal(resumed.accumulation_bounds_s, whole.accumulation_bounds_s[3:])
    # Rotating the body at the orbital angular rate keeps the ray at nadir.
    ray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    angular = speed / WGS84_SEMIMAJOR_AXIS_M
    speeds = ground_speeds(platform, mount, ray, 0.03, (angular, 0.0, 0.0))
    assert speeds == pytest.approx((speed, speed), abs=1e-8)
    # A faster rotation compensates 3/4 of the apparent surface motion.
    speeds = ground_speeds(platform, mount, ray, 0.0, (angular + 0.75 * speed / 500000, 0.0, 0.0))
    assert speeds == pytest.approx((speed / 4, speed), abs=1e-8)
