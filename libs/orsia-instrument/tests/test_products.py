"""Exercise the complete product interface independently of lower-level frame imaging."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.radiometry import RadianceSegment, TabulatedRadianceSpectrum
from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.geodetic import to_geocentric
from orsia_geometry.earth.terrain import ElevationGrid, TerrainSurface
from orsia_geometry.frames import CartesianStates, frame_rotations
from orsia_geometry.geolocation.agility import (
    MotionBounds,
    MotionProfile,
    PlatformAgility,
    PlatformState,
    Slew,
    check_platform,
)
from orsia_geometry.geolocation.jitter import JitterHistory
from orsia_geometry.geolocation.pointing import Nadir
from orsia_geometry.geolocation.pose import OpticalMount, OpticalPoseModel, Platform
from orsia_geometry.geolocation.status import GeolocationStatus
from orsia_geometry.geolocation.target import GroundPoint
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_geometry.sights import FootprintDiscretization
from orsia_instrument import (
    AcquisitionPlan,
    CollectionCycle,
    Detector,
    DetectorSchedule,
    EntranceOptics,
    FabryPerotFilter,
    FieldWindow,
    FilterMosaic,
    FocalPlaneArray,
    IdealPointImage,
    InterferometerOutputPort,
    LinearOPD,
    LinearVariableFilter,
    OpticalFilter,
    PixelAddress,
    ScheduledRead,
    SteppedOPD,
    regular_frames,
)
from orsia_instrument.acquisition.assessment import Assessment
from orsia_instrument.acquisition.forecast import AcquisitionMode
from orsia_instrument.acquisition.objectives import (
    CoverageRequest,
    MeasurementRequest,
    SiteRequest,
    SpeedProfile,
    VisibilityRequest,
)
from orsia_instrument.acquisition.orbit import OrbitPlanner, ScanCommand
from orsia_instrument.acquisition.reads import MeasurementStatus as Status
from orsia_instrument.acquisition.reads import ReadFlag
from orsia_instrument.acquisition.scheduling import ShutterSchedule
from orsia_instrument.acquisition.search import Adjustments, find_observations
from orsia_instrument.errors import ErrorSource, JointErrors
from orsia_instrument.instruments import (
    DetectorCalibration,
    DetectorNoise,
    FabryPerotImager,
    FixedFilterImager,
    FourierTransformSpectrometer,
    InterferometricImager,
    LinearVariableFilterImager,
    MosaicImager,
    PartiallySampledInterferometer,
    PSIBand,
    Reconstruction,
    SHSPortRegion,
    SlitSpectrometer,
    SpatialHeterodyneSpectrometer,
    SpectralResponses,
    Swath,
)
from orsia_instrument.selection import SelectionRejection, SelectionRules
from orsia_instrument.simulation.readout import AcquisitionNoise, ReadoutParameters

SPAN = TimeInterval(datetime(2026, 1, 1, tzinfo=UTC), 0, 0.02)
STOP = SpectralCurve(np.array([500, 510], dtype=np.float64), np.ones(2, dtype=np.float64))
A = OpticalFilter(1.0, band_id="a")
B = OpticalFilter(0.4, band_id="b")
PSF = IdealPointImage()
MOSAIC = FilterMosaic([[A], [B]], pixels_per_block_rc=(1, 1))
SWATH = Swath(
    RasterGrid("EPSG:3857", (4, 0, -2, 0, -4, 2), (1, 1)),
    FootprintDiscretization(0.001, 0.01, 0.001),
    0.98,
)


class Flat:
    def spectrum(self, ray, t_s, lambda_nm):
        return np.full_like(lambda_nm, 2.0)


def track(motion=False, offset=0.0):
    def poses(times):
        origin = np.tile(np.array([6878137.0, 0.0, offset], dtype=np.float64), (len(times), 1))
        if motion:
            origin[:, 2] += (times - 0.01) * 500
        rotation = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
        return origin, np.tile(rotation, (len(times), 1, 1))

    return OpticalPoseModel(SPAN, poses)


READOUT = ReadoutParameters(1.0, 10.0, 100.0, 2.0, 1e10)


def setup(shape=(1, 1), *, readout=READOUT):
    return dict(
        entrance=EntranceOptics(1.0, 0.01, STOP),
        fpa=FocalPlaneArray.single(
            Detector("chip", shape, (1e-5, 1e-5), 0.5, readout=readout), adc_max_dn=2**31 - 1
        ),
        detector_calibration=DetectorCalibration(1.0, 10.0, 100.0),
        spectral_responses=SpectralResponses(scales={"chip": 1e6}),
        noise_model=DetectorNoise(2.0),
    )


def regular_plan(inst, exposure_s, *, stop_s=SPAN.stop_s):
    frames = regular_frames(
        inst.fpa.placement().detector,
        start_s=SPAN.start_s,
        stop_s=stop_s,
        exposure_duration_s=exposure_s,
    )
    return AcquisitionPlan(epoch=SPAN.epoch, detector=frames)


def run(inst, plan, pose=None, scene=None):
    if scene is None:
        scene = Flat()
    raw = inst.simulate_l0(scene, plan, pose_track=pose or track())
    a = inst.to_l1a(raw, plan)
    b = inst.to_l1b(a, pose)
    return raw, a, b


def test_uniform_restart_and_independent_noise_configuration():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    plan = regular_plan(inst, 0.01)
    raw, a, b = run(inst, plan)
    assert len(b.measurements) == 2 and a.unit == "e-"
    np.testing.assert_allclose(b.values, 2.0, rtol=1e-5)
    np.testing.assert_allclose(inst.predict(b, Flat()), 2.0)
    flight = replace(inst, fpa=setup(readout=None)["fpa"], noise_model=None)
    other = flight.to_l1a(raw, plan)
    assert other.samples == a.samples and other.errors.covariance is None
    assert np.all(np.diag(a.errors.covariance) > 0)
    np.testing.assert_array_equal(flight.to_l1b(other).values, b.values)
    with pytest.raises(ValueError, match="readout parameters.*chip"):
        flight.simulate_l0(Flat(), plan, pose_track=track())
    with pytest.raises(ValueError, match="configuration"):
        inst.to_l1a(replace(raw, configuration="other"), plan)
    with pytest.raises(ValueError, match="rng"):
        inst.simulate_l0(Flat(), plan, pose_track=track(), noise=AcquisitionNoise(True))
    noise = AcquisitionNoise(
        True, True, True, lambda t, rng: np.full(2, rng.normal(), dtype=np.float64)
    )
    rng = np.random.default_rng(42)

    def acquire(generator):
        return inst.simulate_l0(
            Flat(), plan, pose_track=track(), noise=noise, rng=generator
        ).reads.dn

    first = acquire(rng)
    assert not np.array_equal(first, acquire(rng))
    np.testing.assert_array_equal(first, acquire(np.random.default_rng(42)))


def test_realized_pose_does_not_retime_the_predicted_scan():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF, exposure_s=0.005)
    plan = inst.plan_acquisition(pose_track=track(motion=True), along_track_gsd_m=5.0)
    # The realized sight is stationary. Replanning would reject this scan.
    raw = inst.simulate_l0(Flat(), plan, pose_track=track())
    assert len(raw.reads.dn) == 2
    np.testing.assert_array_equal(
        raw.reads.timing.accumulation_bounds_s, plan.resolve().accumulation_bounds_s
    )


def _platform():
    pose = track(motion=True)

    def trajectory(times):
        positions, _ = pose.evaluate(times)
        velocity = np.zeros_like(positions)
        velocity[:, 2] = 500
        return CartesianStates(SPAN.epoch, "ITRF", times, positions, velocity)

    return Platform(trajectory, validity=SPAN, frame="ITRF", attitude=lambda t: pose.evaluate(t)[1])


def test_mounted_pixel_tracks_site_with_offset_tilt_and_reconstructed_attitude():
    inst = FixedFilterImager(**setup((3, 3)), filter=A, optical_psf=PSF)
    mount = OpticalMount(
        np.array([2, 3, 4], dtype=np.float64),
        np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]], dtype=np.float64),
    )
    site = np.array([6378137, 0, 0], dtype=np.float64)
    nominal = inst.mount_on(_platform(), mount=mount).stare_at(site, pixel_rc=(0, 2))
    times = np.array([0, 0.01, 0.02], dtype=np.float64)
    jitter = JitterHistory(
        SPAN.epoch, times, np.array([[0, 0, 0], [0, 0.001, 0], [0, 0, 0]], dtype=np.float64)
    )
    actual = replace(nominal.platform, jitter=jitter)
    mounted = inst.camera.mount_on(actual, mount=mount)
    pixels = np.tile(np.array([0, 2], dtype=np.float64), (3, 1))
    hit = mounted.detector_to_ground(
        pixels, times, surface="ellipsoid", navigation=nominal.platform
    )
    assert np.all(hit.status == GeolocationStatus.OK)
    np.testing.assert_allclose(
        to_geocentric(*hit.ground_llh.T), np.broadcast_to(site, (3, 3)), atol=1e-7, rtol=0
    )
    realized = mounted.detector_to_ground(pixels, times, surface="ellipsoid")
    assert np.linalg.norm(to_geocentric(*realized.ground_llh[1]) - site) > 400
    with pytest.raises(ValueError, match="outside"):
        mounted.stare_at(site, pixel_rc=(3, 1))


def test_shared_motion_across_schedules_and_separate_navigation():
    class Edge:
        def spectrum(self, ray, t_s, lambda_nm):
            return np.full_like(lambda_nm, 3.0 if ray.unit_direction[1] > 0.0001 else 1.0)

    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF, exposure_s=0.005)
    mount = OpticalMount(np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
    jitter = JitterHistory(
        SPAN.epoch,
        np.array([0, 0.01, 0.02], dtype=np.float64),
        np.array([[0, 0.001, 0], [0, 0.002, 0], [0, 0.001, 0]], dtype=np.float64),
    )
    platform = replace(_platform(), jitter=jitter)
    mounted = inst.mount_on(platform, mount=mount)
    plan = mounted.plan_acquisition(along_track_gsd_m=5)
    raw = mounted.simulate_l0(Edge(), plan)
    a = inst.to_l1a(raw, plan)
    b = mounted.to_l1b(a)
    np.testing.assert_allclose(b.values, [3, 3], rtol=2e-5)
    np.testing.assert_allclose(inst.predict(b, Edge()), 1, rtol=2e-5)
    np.testing.assert_allclose(
        inst.predict(mounted.to_l1b(a, navigation=platform), Edge()), 3, rtol=2e-5
    )
    second = replace(inst, filter=B).camera.mount_on(platform, mount=mount)
    timing = regular_plan(inst, 0.01).resolve()
    for order in (1, 5):
        acquisition = second.acquisition(timing, time_samples_per_exposure=order)
        np.testing.assert_allclose(
            acquisition.charge(Edge()).electrons, 1.5 * acquisition.charge(Flat()).electrons
        )
    np.testing.assert_array_equal(mounted.simulate_l0(Edge(), plan).reads.dn, raw.reads.dn)


def test_simulated_filter_and_gain_are_independent_of_flight_calibration():
    nominal = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    plan = regular_plan(nominal, 0.01)
    simulated = replace(nominal, filter=OpticalFilter(0.5, band_id="a"))
    raw = simulated.simulate_l0(Flat(), plan, pose_track=track())
    corrected = nominal.to_l1a(raw, plan)
    np.testing.assert_allclose(nominal.to_l1b(corrected, navigation=track()).values, 1, rtol=2e-5)
    different_gain = replace(
        nominal, fpa=setup(readout=ReadoutParameters(2, 10, 100, 2, 1e10))["fpa"]
    )
    assert different_gain.to_l1a(raw, plan).samples == corrected.samples
    other = different_gain.simulate_l0(Flat(), plan, pose_track=track())
    np.testing.assert_allclose(other.reads.dn, raw.reads.dn, atol=1)


def test_thermal_state_belongs_to_the_acquisition():
    class Background:
        def rate_e_s(self, pixel, shutter, temperatures):
            return 100 * temperatures

    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF, thermal_model=Background())
    plan = regular_plan(inst, 0.01)
    with pytest.raises(ValueError, match="temperatures"):
        inst.simulate_l0(Flat(), plan, pose_track=track())
    cold = inst.simulate_l0(Flat(), plan, pose_track=track(), temperatures=280)
    warm = inst.simulate_l0(Flat(), plan, pose_track=track(), temperatures=300)
    np.testing.assert_array_equal(warm.reads.dn, cold.reads.dn + 20)


def test_mosaic_scan_navigation_rejection_and_partial_product():
    inst = MosaicImager(
        **setup((2, 1)),
        mosaic=MOSAIC,
        optical_psf=PSF,
        bands=("b", "a"),
        swath=SWATH,
    )
    pose = track(True)
    plan = inst.plan_acquisition(pose_track=pose)
    raw, a, b = run(inst, plan, pose)
    assert b.measurements[0].complete and b.measurements[0].common_coverage > 0.99
    np.testing.assert_allclose(b.cube, np.full((1, 1, 2), 2.0, dtype=np.float64), rtol=1e-5)
    np.testing.assert_allclose(inst.predict(b, Flat()), 2.0)
    with pytest.raises(ValueError, match="navigation"):
        inst.to_l1b(a)
    assert not inst.to_l1b(a, track(True, 100.0)).measurements[0].complete
    reads = replace(raw.reads, received=np.array([True, False, True, False]))
    partial = inst.to_l1b(inst.to_l1a(replace(raw, reads=reads), plan), pose)
    m = partial.measurements[0]
    assert m.cycle_closed and not m.complete and m.components[1].valid
    assert m.components[0].status == Status.MISSING_READ
    cov = partial.errors.covariance
    assert cov is not None and np.isnan(cov[0, 0]) and cov[1, 1] > 0


def test_snapshot_has_distinct_views_and_retains_unknown_state():
    inst = MosaicImager(**setup((2, 1)), mosaic=MOSAIC, optical_psf=PSF, pattern_rc=(2, 1))
    plan = regular_plan(inst, 0.02)
    raw, a, b = run(inst, plan)
    assert a.samples[0].channel.direction != a.samples[1].channel.direction
    assert len(b.measurements) == 1
    lost = replace(raw, states=(None, raw.states[1]), through_s=0.01)
    product = inst.to_l1b(inst.to_l1a(lost, plan))
    assert not product.measurements[0].cycle_closed
    assert product.status.tolist() == [Status.UNKNOWN_STATE, Status.VALID]


def port(col=0, rows=1):
    return InterferometerOutputPort(
        row_bounds=(0, rows), column_bounds=(col, col + 1), optical_axis_rc=((rows - 1) / 2, col)
    )


@pytest.mark.parametrize("first", [0, 1])
def test_complementary_port_sign_and_joint_errors(first):
    inst = InterferometricImager(
        **setup((1, 2)),
        opd_m=80e-9,
        plus_port=port(first),
        minus_port=port(1 - first),
    )
    plan = regular_plan(inst, 0.02)
    raw, a, b = run(inst, plan)
    plus, minus = (s.signal / 1e6 for s in a.samples[:: 1 if first == 0 else -1])
    np.testing.assert_allclose(b.values, [plus + minus, plus - minus])
    assert b.values[1] > 0
    np.testing.assert_allclose(inst.predict(b, Flat()), b.values, rtol=1e-4)
    assert b.errors.covariance[0, 1] == pytest.approx((plus - minus) / (0.02 * 1e6))
    flags = np.array([ReadFlag.SATURATED_WELL, 0], dtype=np.uint32)
    bad = inst.to_l1a(replace(raw, reads=replace(raw.reads, flags=flags)), plan)
    assert bad.samples[1].valid and not inst.to_l1b(bad).measurements[0].complete
    no_k = replace(inst, spectral_responses=SpectralResponses())
    assert np.isnan(no_k.to_l1b(a).values).all()


def test_selected_steps_and_straddling_exposure():
    law = SteppedOPD(validity=SPAN, switch_times_s=(0.01,), paths_m=(0.0, 1.25e-7))
    inst = InterferometricImager(**setup(), opd_m=law, plus_port=port())
    _, a, b = run(inst, regular_plan(inst, 0.01))
    assert [s.channel.opd_m for s in a.samples] == list(law.paths_m)
    assert len(b.measurements) == 1 and b.values[0] > 1.9 * b.values[1]
    _, mixed, result = run(inst, regular_plan(inst, 0.02))
    assert mixed.samples[0].status == Status.AMBIGUOUS and not result.measurements[0].complete


def test_successive_psi_follows_focal_plane_gradient():
    law = LinearOPD(origin_m=1e-7, gradient=0.01)
    paths = tuple(1e-7 + 0.01 * y for y in (-5e-6, 5e-6))
    band = PSIBand(
        band_id="chip",
        opd_m=law,
        paths_m=paths,
        port=port(rows=2),
        pupil_fraction=1.0,
        transmission=STOP,
    )
    inst = PartiallySampledInterferometer(**setup((2, 1)), swath=SWATH, bands=(band,))
    _, a, b = run(inst, regular_plan(inst, 0.01), track(True))
    np.testing.assert_allclose([s.channel.opd_m for s in a.samples], paths * 2)
    assert b.measurements[0].complete and b.values[0] > b.values[1]
    np.testing.assert_allclose(b.values, inst.predict(b, Flat()), rtol=1e-4)


def test_variable_and_multiorder_retain_separate_pass_samples():
    lvf = LinearVariableFilter(reference_transmission=STOP, axis="y", gradient_nm_per_m=1000.0)
    fabry = FabryPerotFilter(4e-6, 1.25, 0.25, STOP)
    for inst in [
        LinearVariableFilterImager(**setup(), swath=SWATH, filter=lvf, optical_psf=PSF),
        FabryPerotImager(**setup(), swath=SWATH, filter=fabry, optical_psf=PSF),
    ]:
        _, a, b = run(inst, regular_plan(inst, 0.01), track())
        assert len(b.values) == 2 and b.measurements[0].complete
        np.testing.assert_allclose(b.values, inst.predict(b, Flat()), rtol=1e-4)
        if isinstance(inst, FabryPerotImager):
            assert a.samples[0].channel.incidence_rad == 0.0
        else:
            assert a.samples[0].channel.filter_m == 0.0


def _slit():
    return SlitSpectrometer(
        **setup((1, 2)),
        slit_x_bounds_m=(-5e-6, 5e-6),
        slit_y_bounds_m=(-5e-6, 5e-6),
        reference_detector_rc=(0, 0),
        reference_wavelength_nm=503.0,
        magnification_xy=(1, 1),
        dispersion_m_per_nm=5e-6,
        optical_psf=PSF,
    )


def test_slit_coordinate_and_radiance():
    inst = _slit()
    _, a, b = run(inst, regular_plan(inst, 0.02))
    assert [s.channel.wavelength_nm for s in a.samples] == [503.0, 505.0]
    np.testing.assert_allclose(b.values, [2.0, 2.0], rtol=1e-4)


def _spectrometers():
    config = Reconstruction((1.96e6, 2.001e6), 1e4, 1e-9)
    law = SteppedOPD(validity=SPAN, switch_times_s=(0.01,), paths_m=(0.0, 1.01e-5))
    ft = FourierTransformSpectrometer(**setup(), sweep=law, plus_port=port(), reconstruction=config)
    shs = SpatialHeterodyneSpectrometer(
        **setup((1, 3)),
        reconstruction=config,
        littrow_wavenumber_m_inv=1.95e6,
        littrow_angle_rad=0.25,
        magnification=1.0,
        row_fields=(FieldWindow((-5e-6, 5e-6), (-5e-6, 5e-6)),),
        transmission=STOP,
        plus_region=SHSPortRegion(row_bounds=(0, 1), column_bounds=(0, 3)),
    )
    return ft, shs


def test_reconstruction_and_spectral_ambiguity():
    class LinearDensity:
        def spectrum(self, ray, t_s, lambda_nm):
            sigma = 1e9 / lambda_nm
            return (0.0006 - 0.0002 * (sigma - 1.96e6) / 41000) * 1e9 / lambda_nm**2

    ft, shs = _spectrometers()
    for inst, duration in [(ft, 0.01), (shs, 0.02)]:
        _, a, b = run(inst, regular_plan(inst, duration), scene=LinearDensity())
        assert b.measurements[0].complete
        np.testing.assert_allclose(b.values, inst.predict(b, LinearDensity()), rtol=0.002)
        np.testing.assert_allclose(b.values, [0.0006, 0.0004], rtol=0.002)
    _, a, b = run(replace(shs, littrow_wavenumber_m_inv=1.98e6), regular_plan(shs, 0.02))
    assert all(b.status == Status.AMBIGUOUS)


def test_nondestructive_increments_share_read_noise_and_cancel_shot_covariance():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    cycle = CollectionCycle(
        pixel=PixelAddress("chip", 0, 0),
        reset_end_s=0.0,
        reads=(
            ScheduledRead(read_id=1, read_time_s=0.01),
            ScheduledRead(read_id=2, read_time_s=0.02),
        ),
    )
    plan = AcquisitionPlan(epoch=SPAN.epoch, detector=DetectorSchedule(cycles=(cycle,)))
    raw = inst.simulate_l0(Flat(), plan, pose_track=track())
    a = inst.to_l1a(raw, plan)
    q1, q2 = raw.reads.dn.astype(np.float64) - 10
    np.testing.assert_allclose([s.signal for s in a.samples], [q1 - 1, q2 - q1 - 1])
    cov = a.errors.covariance
    assert cov is not None
    np.testing.assert_allclose(cov, [[q1 + 4, -4], [-4, q2 - q1 + 8]])
    np.testing.assert_allclose(inst.to_l1b(a).values, 2.0, rtol=1e-5)


def test_shared_dark_reference_and_calibration_errors_survive_restart():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)

    def errors(t, samples):
        source = ErrorSource(
            np.ones(4, dtype=np.float64),
            {("angle", "rad", "instrument"): np.full(4, 1e-6, dtype=np.float64)},
        )
        return JointErrors(
            np.full(4, -3.0, dtype=np.float64), np.zeros((4, 4), dtype=np.float64), {"gain": source}
        )

    cal = DetectorCalibration(
        1.0, 10.0, 0.0, dark_ids=(0,), subtract_dark=((1, 0), (2, 0), (3, 0)), errors=errors
    )
    inst = replace(inst, detector_calibration=cal, noise_model=DetectorNoise(2.0, False, False))
    plan = regular_plan(inst, 0.005)
    raw, _, _ = run(inst, plan)
    raw = replace(raw, reads=replace(raw.reads, dn=np.array([13, 53, 63, 73], dtype=np.uint32)))
    a = inst.to_l1a(raw, plan)
    assert [s.signal for s in a.samples] == [3, 40, 50, 60]

    def extra(product):
        return JointErrors(
            np.zeros(3, dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
            {"gain": ErrorSource(np.full(3, -0.5, dtype=np.float64))},
        )

    other = replace(inst, spectral_responses=SpectralResponses(sensitivity=2.0, errors=extra))
    b = other.to_l1b(a)
    np.testing.assert_array_equal(b.values, [20, 25, 30])
    np.testing.assert_allclose(b.errors.bias, -1.5)
    cov = b.errors.covariance
    assert cov is not None
    np.testing.assert_allclose(cov, [[2, 1, 1], [1, 2, 1], [1, 1, 2]])


def test_onboard_sum_and_distinct_noise_sources():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF, sums=((0, 1),), scale=2.0)
    plan = regular_plan(inst, 0.01)
    raw, a, b = run(inst, plan)
    assert len(a.samples) == 1 and raw.reads.dn[1] == 0 and not raw.reads.received[1]
    np.testing.assert_allclose(b.values, 2.0, rtol=1e-5)
    np.testing.assert_allclose(inst.predict(b, Flat()), 2.0)
    other = replace(
        inst,
        straylight=lambda t, s, p: np.full(2, 100.0, dtype=np.float64),
        optical_coupling=lambda t, x: x * 0.5,
        fpa=replace(inst.fpa, electronic_coupling=lambda t, x: x + 20.0),
    )
    simulated = other.simulate_l0(Flat(), plan, pose_track=track())
    assert simulated.reads.dn[0] == pytest.approx(raw.reads.dn[0] / 2 + 75.5, abs=1.0)


def test_telemetry_counter_alignment_distinguishes_zero_loss_and_uncommanded():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    plan = regular_plan(inst, 0.005)
    raw, _, _ = run(inst, plan)
    order = np.array([3, 0, 2], dtype=np.int64)
    timing = raw.reads.timing.select(order)
    reads = replace(
        raw.reads,
        timing=timing,
        dn=np.array([10, 0, 15], dtype=np.uint32),
        received=raw.reads.received[order],
        flags=raw.reads.flags[order],
    )
    subset = replace(raw, reads=reads, states=tuple(raw.states[i] for i in order))
    a = inst.to_l1a(subset, plan)
    assert a.samples[0].signal == -10.5 and a.samples[1].status == Status.MISSING_READ
    assert a.samples[2].signal == 4.5 and a.samples[3].signal == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="uncommanded"):
        inst.to_l1a(subset, regular_plan(inst, 0.005, stop_s=0.01))


def test_mosaic_registers_a_surface_edge_across_frames_and_bands():
    class Edge:
        def spectrum(self, ray, t_s, lambda_nm):
            # Intersect the ray with the tangent plane at the equator.
            distance = (6378137.0 - ray.origin_m[0]) / ray.unit_direction[0]
            east = ray.origin_m[1] + distance * ray.unit_direction[1]
            return np.full_like(lambda_nm, 1.0 if east < 0 else 3.0)

    swath = replace(SWATH, grid=RasterGrid("EPSG:3857", (5, 0, -5, 0, -4, 2), (1, 2)))
    mosaic = FilterMosaic([[A], [B]], pixels_per_block_rc=(1, 2))
    inst = MosaicImager(
        **setup((2, 2)),
        mosaic=mosaic,
        optical_psf=PSF,
        bands=("b", "a"),
        swath=swath,
    )
    pose = track(True)
    plan = inst.plan_acquisition(pose_track=pose)
    predicted = inst.planned_coverage(plan, pose)
    _, a, b = run(inst, plan, pose, Edge())
    np.testing.assert_allclose(predicted, 1, atol=1e-6)
    np.testing.assert_allclose(b.cube, [[[1, 1], [3, 3]]], rtol=1e-5)
    assert all(m.complete and m.cycle_closed for m in b.measurements)
    assert all(not m.complete for m in inst.to_l1b(a, track(True, 100)).measurements)


def test_product_coaddition_rejects_lost_repetition_from_both_sums():
    inst = MosaicImager(
        **setup((2, 1)),
        mosaic=MOSAIC,
        optical_psf=PSF,
        bands=("a", "b"),
        swath=SWATH,
    )
    pose = track(True)
    plan = inst.plan_acquisition(pose_track=pose, along_track_gsd_m=2.5)
    raw, _, _ = run(inst, plan, pose)
    good = raw.reads.received.copy()
    good[0] = False
    a = inst.to_l1a(replace(raw, reads=replace(raw.reads, received=good)), plan)
    b = inst.to_l1b(a, pose)
    np.testing.assert_allclose(b.values, 2.0, rtol=1e-5)
    np.testing.assert_allclose(inst.predict(b, Flat()), 2.0)


def test_coordinate_covariance_and_shared_source_signal_cross_terms():
    key = ("pointing", "rad", "instrument")
    source = ErrorSource(
        np.array([-2, 1], dtype=np.float64), {key: np.array([3, 4], dtype=np.float64)}
    )
    e = JointErrors(
        np.zeros(2, dtype=np.float64), np.eye(2, dtype=np.float64), {"pointing": source}
    )
    pointing = e.coordinate_covariance(key)
    cross = e.coordinate_covariance(key, with_signal=True)
    assert pointing is not None and cross is not None
    np.testing.assert_allclose(pointing, [[9, 12], [12, 16]])
    np.testing.assert_allclose(cross, [[-6, -8], [3, 4]])
    assert e.coordinate_covariance(("height", "m", "ground")) is None


def test_shared_scale_errors_propagate_to_both_signed_components():
    inst = InterferometricImager(
        **setup((1, 2)), opd_m=80e-9, plus_port=port(0), minus_port=port(1)
    )
    _, a, nominal = run(inst, regular_plan(inst, 0.02))
    key = ("opd", "m", "instrument")
    uncertainty = JointErrors(
        np.array([1e4], dtype=np.float64),
        np.array([[4e8]], dtype=np.float64),
        coordinate_bias={key: np.array([-2e-8], dtype=np.float64)},
    )
    calibration = replace(inst.spectral_responses, scale_errors=uncertainty)
    with_errors = replace(inst, spectral_responses=calibration).to_l1b(a)
    np.testing.assert_array_equal(with_errors.values, nominal.values)
    np.testing.assert_allclose(with_errors.errors.bias, -0.01 * nominal.values)
    before = nominal.errors.covariance
    after = with_errors.errors.covariance
    assert after is not None and before is not None
    np.testing.assert_allclose(after - before, 0.02**2 * np.outer(nominal.values, nominal.values))
    assert with_errors.errors.coordinate_bias is not None
    np.testing.assert_allclose(with_errors.errors.coordinate_bias[key], [-2e-8])


def test_reconstruction_preserves_an_isolated_line_and_rejects_repeated_paths():
    center = 1.98e6
    width = 1e4
    axis = tuple(center + i * width for i in range(-2, 3))
    config = Reconstruction(axis, width, 1e-7)

    class Line:
        def tabulated_spectrum(self, ray, t_s):
            # Declare the line's corners in cm^-1 to the scene integrator.
            points = np.array([19500, 19700, 19800, 19900, 20100], dtype=np.float64)
            density = np.array([0, 0, 0.1, 0, 0], dtype=np.float64)
            return TabulatedRadianceSpectrum(
                SpectralCoordinate.WAVENUMBER_CM1, (RadianceSegment(points, density),)
            )

        def spectrum(self, ray, t_s, lambda_nm):
            density = 0.001 * np.maximum(0, 1 - np.abs(1e9 / lambda_nm - center) / width)
            return density * 1e9 / lambda_nm**2

    law = SteppedOPD(
        validity=SPAN,
        switch_times_s=(0.004, 0.008, 0.012, 0.016),
        paths_m=(0.0, 1e-5, 2e-5, 3e-5, 4e-5),
    )
    inst = FourierTransformSpectrometer(
        **setup(), reconstruction=config, sweep=law, plus_port=port()
    )
    plan = regular_plan(inst, 0.004)
    _, _, b = run(inst, plan, scene=Line())
    assert b.measurements[0].complete
    assert axis[np.argmax(b.values)] == center
    np.testing.assert_allclose(b.values, [0, 0, 0.001, 0, 0], atol=2e-6)
    assert np.trapezoid(b.values, dx=width) == pytest.approx(10.0, rel=0.002)
    repeated = replace(law, paths_m=(0.0,) * 5)
    _, a, failed = run(replace(inst, sweep=repeated), plan, scene=Line())
    assert all(sample.valid for sample in a.samples)
    assert np.all(failed.status == Status.RECONSTRUCTION_FAILED)


def test_psi_binds_path_sequence_and_filter_to_each_detector_region():
    law = SteppedOPD(validity=SPAN, switch_times_s=(0.01,), paths_m=(0.0, 1.25e-7))
    a = PSIBand(band_id="a", port=port(0), transmission=1.0, pupil_fraction=0.5, opd_m=law)
    b = replace(a, band_id="b", port=port(1), transmission=0.5, paths_m=law.paths_m[::-1])
    args = setup((1, 2))
    args["spectral_responses"] = SpectralResponses(scales={"a": 1e6, "b": 1e6})
    inst = PartiallySampledInterferometer(**args, bands=(b, a), swath=SWATH)
    _, samples, product = run(inst, regular_plan(inst, 0.01), track())
    assert [s.channel.band for s in samples.samples] == ["a", "b", "a", "b"]
    assert [c.label for c in product.measurements[0].components] == [
        f"{name}:{path}"
        for name, paths in [("b", law.paths_m[::-1]), ("a", law.paths_m)]
        for path in paths
    ]
    assert product.measurements[0].complete
    np.testing.assert_allclose(product.values[:2], product.values[3:1:-1] / 2, rtol=1e-4)
    with pytest.raises(ValueError, match="unique"):
        replace(inst, bands=(a, replace(b, band_id="a")))
    with pytest.raises(ValueError, match="distinct"):
        replace(a, paths_m=(0.0, 0.0))


def test_mosaic_scan_derives_band_order_and_rejects_mixed_acquisitions():
    inst = MosaicImager(**setup((2, 1)), mosaic=MOSAIC, optical_psf=PSF, swath=SWATH)
    assert inst.bands == ("a", "b")
    with pytest.raises(ValueError, match="snapshot"):
        replace(inst, pattern_rc=(2, 1))
    with pytest.raises(ValueError, match="each named band"):
        replace(inst, bands=("b",))
    uniform = FixedFilterImager(**setup((2, 1)), filter=A, optical_psf=PSF)
    with pytest.raises(ValueError, match="mosaic"):
        replace(inst, spectral_responses=SpectralResponses(camera=uniform.camera))
    with pytest.raises(ValueError, match="uniform"):
        replace(
            uniform,
            spectral_responses=SpectralResponses(camera=inst.camera),
        )


IDENTITY = OpticalMount(np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))


def test_predict_resume_and_replay():
    instrument = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    mounted = instrument.mount_on(_platform(), mount=IDENTITY)
    mode = AcquisitionMode(
        sequence=SPAN,
        period_s=0.005,
        exposure_s=0.005,
        pixels=lambda k: () if k == 1 else ((0, 0),),
        shutter=ShutterSchedule(
            bounds_s=np.array([[0, 0.012], [0.014, 0.016]], dtype=np.float64),
            transmittance=np.array([0.6, 0.8], dtype=np.float64),
        ),
    )
    full = mounted.predict_acquisition(mode=mode, interval=SPAN)
    part = mounted.predict_acquisition(
        mode=mode, interval=replace(SPAN, start_s=0.001, stop_s=0.015)
    )
    assert part.plan.detector.cycles == full.plan.detector.cycles[1:2]
    assert part.channels == full.channels[1:2]
    assert part.plan.shutter is full.plan.shutter
    site = GroundPoint(0, 0)
    seen = part.assess(site)
    assert seen.measurements[0].complete and seen.measurements[0].components[0].read_ids == (2,)
    assert seen.contributions[0].windows == ((0.01, 0.012, 0.6), (0.014, 0.015, 0.8))
    assert not part.assess(GroundPoint(0, 1)).measurements[0].complete
    assert part.platform_check.status == "unverified"
    empty = mounted.predict_acquisition(mode=mode, interval=replace(SPAN, start_s=0.019))
    rejection = empty.assess(site).selection
    assert isinstance(rejection, SelectionRejection) and rejection.reason == "empty_request"
    with pytest.raises(ValueError):
        part.assess(site, through_s=np.nan)
    jitter = JitterHistory(
        SPAN.epoch, np.array([0, 0.02], dtype=np.float64), np.full((2, 3), 1e-6, dtype=np.float64)
    )
    for motion in (None, jitter):
        actual = replace(mounted, platform=replace(mounted.platform, jitter=motion))
        replay = part.assess(site, realized=actual.platform)
        assert replay.contributions[0].windows == seen.contributions[0].windows
        raw = actual.simulate_l0(Flat(), part.plan)
        np.testing.assert_array_equal(raw.reads.timing.read_ids, [2])


def test_incremental_forecast_delayed_reads_and_product_timing():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    mounted = inst.mount_on(_platform(), mount=IDENTITY)
    site = GroundPoint(0, 0)
    mounted = mounted.stare_at(site, pixel_rc=(0, 0))
    cycle = CollectionCycle(
        pixel=PixelAddress("chip", 0, 0),
        reset_end_s=0,
        collection_stop_s=0.005,
        reads=tuple(
            ScheduledRead(read_id=i, read_time_s=t)
            for i, t in [(7, 0.002), (-2, 0.005), (3, 0.012)]
        ),
    )
    mode = AcquisitionMode(sequence=SPAN, schedule=DetectorSchedule(cycles=(cycle,)))
    forecast = mounted.predict_acquisition(mode=mode, interval=replace(SPAN, stop_s=0.005))
    timing = forecast.plan.resolve()
    np.testing.assert_array_equal(
        timing.windows.bounds_s[:, 0], [[0, 0.002], [0, 0.005], [0, 0.005]]
    )
    report = forecast.assess(site, through_s=0.005)
    assert [r.windows for r in report.contributions] == [
        ((0, 0.002, 1.0),),
        ((0.002, 0.005, 1.0),),
        (),
    ]
    assert report.contributions[-1].pending and not report.measurements[-1].cycle_closed
    assert forecast.assess(site).measurements[-1].components[0].status == Status.NO_OPENING
    _, _, product = run(inst, forecast.plan, forecast.pose)
    assert [m.cycle for m in report.measurements] == [m.cycle for m in product.measurements]


def toulouse():
    height, speed = 506645.02436864217, 7122.363330501047
    site = GroundPoint(43.61793268168382, 1.3637164590379764)
    lat, lon = np.radians(np.array([site.lat_deg, site.lon_deg], dtype=np.float64))
    origin = to_geocentric(lat, lon, np.float64(height))
    east = np.array([-np.sin(lon), np.cos(lon), 0], dtype=np.float64)
    north = np.array(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], dtype=np.float64
    )
    attitude = np.column_stack((north, east, -np.cross(east, north)))

    def trajectory(t):
        v = np.tile(speed * east, (len(t), 1))
        return CartesianStates(SPAN.epoch, "ITRF", t, origin + t[:, None] * v, v)

    platform = Platform(
        trajectory,
        frame="ITRF",
        validity=TimeInterval(SPAN.epoch, -1, 1),
        attitude=lambda t: np.tile(attitude, (len(t), 1, 1)),
    )
    grid = RasterGrid(
        f"+proj=ortho +lat_0={site.lat_deg} +lon_0={site.lon_deg} +datum=WGS84 +units=m +type=crs",
        (0, 50, -50, -100, 0, 50),
        (2, 1),
    )
    swath = Swath(grid, FootprintDiscretization(2e-5, 25 / speed / 4, 0.1), 0.98)
    mosaic = FilterMosaic(
        [[OpticalFilter(1.0, band_id=str(i))] for i in range(8)], pixels_per_block_rc=(1, 2)
    )
    options = setup((8, 2))
    options["entrance"] = EntranceOptics(height * 1e-5 / 50, 0.01, STOP)
    instrument = MosaicImager(**options, mosaic=mosaic, swath=swath, optical_psf=PSF)

    def pixels(k):
        return [(r, c) for r in (7 - k, 8 - k) if 0 <= r < 8 for c in (0, 1)]

    seq = TimeInterval(SPAN.epoch, -212.5 / speed, 237.5 / speed)
    mode = AcquisitionMode(sequence=seq, along_track_gsd_m=50, along_track_gap_m=25, pixels=pixels)
    return instrument.mount_on(platform, mount=IDENTITY), mode, site


def test_toulouse_cumulative_common_area():
    mounted, mode, _ = toulouse()
    acquisition = mounted.predict_acquisition(mode=mode, interval=mode.sequence)
    t = acquisition.plan.resolve()
    assert len(t.read_ids) == 32
    for count, expected in [(26, (0, 0)), (30, (100, 25)), (32, (100, 100))]:
        report = acquisition.assess(
            ((1, 0), (0, 0)), through_s=t.accumulation_bounds_s[count - 1, 1]
        )
        assert sum(not r.pending for r in report.contributions) == count
        assert (
            tuple(
                round(m.common_coverage * 100, 2)
                for m in report.measurements
                if m.common_coverage is not None
            )
            == expected
        )
    assert all(m.complete and m.cycle_closed for m in report.measurements)
    with pytest.raises(ValueError):
        acquisition.assess(((2, 0),))


def certified(platform, *, settling=0.0, transition=None, exhaustive=True):
    # Synthetic derivative evidence to exercise the verifier independently of a flight model.
    rates = (0.0, 0.0, 0.000073)

    def profile(law, interval):
        return MotionProfile(lambda t: (rates, (0.0, 0.0, 0.0)), exhaustive=exhaustive)

    agility = PlatformAgility(
        (-4.0,) * 3, (4.0,) * 3, (1.0,) * 3, (1.0,) * 3, settling, profile, transition
    )
    t = platform.validity.start_s
    rotation = frame_rotations(
        np.array([t], dtype=np.float64),
        validity=platform.validity,
        from_frame="ITRF",
        to_frame="GCRS",
    )[0]
    initial = PlatformState(
        platform.validity.epoch, t, rotation @ platform.optical_pose(IDENTITY).at(t)[1], rates, True
    )
    return replace(platform, agility=agility), initial


def test_finite_search_bounds_and_incomplete_extrema():
    site = GroundPoint(0, 0)
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    platform, initial = certified(_platform())
    mounted = inst.mount_on(platform, mount=IDENTITY)
    mode = AcquisitionMode(
        sequence=replace(SPAN, stop_s=0.004),
        period_s=0.004,
        exposure_s=0.004,
        shutter=ShutterSchedule(bounds_s=np.array([[0, 0.004]], dtype=np.float64)),
    )

    def search(platform, starts, **options):
        return find_observations(
            replace(mounted, platform=platform),
            MeasurementRequest(site, options.pop("rules", SelectionRules())),
            mode=mode,
            interval=SPAN,
            initial_platform_state=initial,
            starts_s=starts,
            **options,
        )

    allow = Adjustments(start=SPAN)
    result = search(platform, (0.008, 0.0), allow=allow)
    assert result.departures_s == (0.0, 0.008)
    assert result.solutions[0].report.contributions[0].windows == ((0.008, 0.012, 1.0),)
    assert len(result.unverified) == 1
    assert (
        len(search(certified(_platform(), exhaustive=False)[0], (0.008,), allow=allow).unverified)
        == 1
    )
    assert search(
        platform, (0.008,), allow=allow, rules=SelectionRules(required=frozenset({"b"}))
    ).rejected
    assert search(
        platform, (0.008,), allow=Adjustments(start=SPAN, platform_pointing=(Nadir(),))
    ).unverified
    with pytest.raises(ValueError):
        search(platform, (0.008,))
    with pytest.raises(ValueError):
        search(platform, (0.0, 0.0), allow=allow)


def test_orbit_duplicate_site_and_unverified_speed():
    mounted, mode, site = toulouse()
    platform, initial = certified(mounted.platform)
    mounted = replace(mounted, platform=platform)

    def speeds(scan, slowdown):
        return SpeedProfile(lambda t: (0.0, 0.0, 0.0), (0.0,), exhaustive=True)

    planner = OrbitPlanner(
        mounted=mounted,
        initial_platform_state=initial,
        stop_s=0.5,
        commands=(ScanCommand(mode), ScanCommand(mode)),
        speeds=speeds,
    )
    requests = {
        "a": SiteRequest(
            site,
            6378140 / (6378140 + 506645),
            80,
            tolerance_m_s=1,
            rules=SelectionRules(required=frozenset(map(str, range(8)))),
        ),
        "b": SiteRequest(site, 4, 80, tolerance_m_s=1),
    }
    plan = planner.plan_orbit(requests=requests)
    a, b = plan.reports.values()
    assert plan.status == "passed" and len(plan.scans) == 1 and a.satisfied
    assert a.scan is plan.scans[0] and a.read_ids
    ids = a.scan.plan.resolve().read_ids
    assert a.read_ids == tuple(i for i in ids if i in a.read_ids)
    assert a.along_error_m == pytest.approx(0, abs=1e-6)
    assert a.across_error_m == pytest.approx(0, abs=1e-6)
    assert not b.satisfied and not b.read_ids
    assert plan.phases[0][0].start_s == initial.time_s and plan.phases[-1][0].stop_s == 0.5
    incomplete = replace(planner, commands=(ScanCommand(mode),), speeds=None).plan_orbit(
        requests=requests
    )
    assert not incomplete.scans and "unverified" in str(incomplete.reports["a"].reason)


def test_slew_settling_and_interior_violation():
    def trajectory(t):
        p = np.tile(np.array([6878137.0, 0.0, 0.0], dtype=np.float64), (len(t), 1))
        v = np.zeros_like(p)
        v[:, 2] = 500
        p += v * (t - 21.5)[:, None]
        return CartesianStates(SPAN.epoch, "ITRF", t, p, v)

    span = TimeInterval(SPAN.epoch, 21.5, 26.0)
    platform = Platform(trajectory, frame="ITRF", validity=span, pointing=Nadir())

    def transition(initial, law, first):
        return Slew(initial.time_s + 2.5, lambda t: law.optical_pose(IDENTITY).evaluate(t)[1])

    law, initial = certified(platform, settling=1.0, transition=transition)
    insufficient = check_platform(law, initial, replace(span, start_s=24.5))
    assert insufficient.status == "failed" and "settling" in str(insufficient.reason)
    assert check_platform(law, initial, replace(span, start_s=25.0)).status == "passed"

    def partial(law, interval):
        mid = (interval.start_s + interval.stop_s) / 2
        return MotionProfile(lambda t: ((2.0 if t == mid else 0.0, 0.0, 0.0), (0.0,) * 3), (mid,))

    assert law.agility is not None
    failed = check_platform(
        replace(law, agility=replace(law.agility, profile=partial)),
        initial,
        replace(span, start_s=25.0),
    )
    assert failed.status == "failed" and "rate X" in str(failed.reason)


def test_missing_terrain_differs_from_an_empty_band():
    axis = np.array([0.1, 0.2], dtype=np.float64)
    terrain = TerrainSurface(
        ElevationGrid(axis, axis, np.zeros((2, 2), dtype=np.float64), height_ceiling_m=20.0)
    )
    inst = MosaicImager(**setup((2, 1)), mosaic=MOSAIC, swath=SWATH, optical_psf=PSF)
    mounted = inst.mount_on(_platform(), mount=IDENTITY)
    mode = AcquisitionMode(sequence=SPAN, period_s=0.01, exposure_s=0.01)
    scan = mounted.predict_acquisition(mode=mode, interval=SPAN)
    missing = scan.assess(((0, 0),), dem=terrain).measurements[0]
    assert missing.common_coverage is None and not missing.coverage_ok
    assert all(
        c.status == Status.INVALID_GEOMETRY and c.coverage is None for c in missing.components
    )
    known = scan.assess(((0, 0),), through_s=0.0).measurements[0]
    assert known.common_coverage == 0.0 and not known.cycle_closed
    with pytest.raises(ValueError, match="height"):
        mounted.stare_at(GroundPoint(0, 0), pixel_rc=(0, 0), dem=terrain)


def test_missing_dn_does_not_change_later_increment_noise():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    cycle = CollectionCycle(
        pixel=PixelAddress("chip", 0, 0),
        reset_end_s=0.0,
        reads=tuple(
            ScheduledRead(read_id=i, read_time_s=t) for i, t in enumerate((0.005, 0.010, 0.015))
        ),
    )
    plan = AcquisitionPlan(epoch=SPAN.epoch, detector=DetectorSchedule(cycles=(cycle,)))
    raw = inst.simulate_l0(Flat(), plan, pose_track=track())
    for fill in (0, 65535):
        reads = replace(
            raw.reads,
            dn=np.array([fill, 110, 210], dtype=np.uint32),
            received=np.array([False, True, True]),
        )
        a = inst.to_l1a(replace(raw, reads=reads), plan)
        assert [s.status for s in a.samples] == [Status.MISSING_READ] * 2 + [Status.VALID]
        assert a.samples[2].signal == pytest.approx(99.5)
        assert a.errors.covariance is not None
        assert a.errors.covariance[2, 2] == pytest.approx(100 + 2 * 2**2)


@pytest.mark.parametrize(
    "last_read, nominal_start, count", [(0.005, 0.015, 2), (0.018, 0.015, 1), (0.015, 0.001, 2)]
)
def test_motion_bounds_and_sequence_with_distinct_sites(last_read, nominal_start, count):
    platform, initial = certified(_platform())

    def bounded(law, interval):
        return MotionProfile(
            lambda t: (initial.rate_rad_s, (0.0,) * 3),
            bounds=MotionBounds((-4.0,) * 3, (4.0,) * 3, (1.0,) * 3, (1.0,) * 3),
        )

    assert platform.agility is not None
    platform = replace(platform, agility=replace(platform.agility, profile=bounded))
    assert check_platform(platform, initial, SPAN).status == "passed"
    mosaic = FilterMosaic([[A]], pixels_per_block_rc=(1, 1))
    inst = MosaicImager(**setup(), mosaic=mosaic, swath=SWATH, optical_psf=PSF)

    def command(t, y, start, read):
        grid = RasterGrid("EPSG:3857", (4, 0, -2, 0, 4, y - 2), (1, 1))
        sequence = TimeInterval(SPAN.epoch, start, t + 0.002)
        cycle = CollectionCycle(
            pixel=PixelAddress("chip", 0, 0),
            reset_end_s=t,
            collection_stop_s=t + 0.002,
            reads=(ScheduledRead(read_id=0, read_time_s=read),),
        )
        return ScanCommand(
            AcquisitionMode(sequence=sequence, schedule=DetectorSchedule(cycles=(cycle,))),
            grid=grid,
        )

    one = command(0.003, -3.0, 0.003, last_read)
    two = command(0.015, 3.0, nominal_start, 0.017)
    planner = OrbitPlanner(
        mounted=inst.mount_on(platform, mount=IDENTITY),
        initial_platform_state=initial,
        stop_s=SPAN.stop_s,
        commands=(two, one),
        speeds=lambda scan, slow: SpeedProfile(lambda t: (0.0,) * 3, error_bound_m_s=50),
    )
    requests = {
        str(y): SiteRequest(GroundPoint(float(np.degrees(y / 6378137.0)), 0), 1, tolerance_m_s=50)
        for y in (-3, 3)
    }
    result = planner.plan_orbit(requests=requests)
    assert result.explored == ((one, two) if nominal_start > 0.003 else (two, one))
    assert len(result.scans) == count
    assert sum(r.satisfied for r in result.reports.values()) == count
    if count == 2:
        assert result.scans[1].platform_check.phases[0][0].start_s == 0.005


def _forecast_instruments():
    yield FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    yield MosaicImager(**setup((2, 1)), mosaic=MOSAIC, optical_psf=PSF, pattern_rc=(2, 1))
    yield MosaicImager(**setup((2, 1)), mosaic=MOSAIC, optical_psf=PSF, swath=SWATH)
    yield _slit()
    yield LinearVariableFilterImager(
        **setup(),
        swath=SWATH,
        filter=LinearVariableFilter(
            reference_transmission=STOP, axis="y", gradient_nm_per_m=1000.0
        ),
        optical_psf=PSF,
    )
    yield FabryPerotImager(
        **setup(), swath=SWATH, filter=FabryPerotFilter(4e-6, 1.25, 0.25, STOP), optical_psf=PSF
    )
    yield InterferometricImager(**setup((1, 2)), opd_m=80e-9, plus_port=port(), minus_port=port(1))
    band = PSIBand(band_id="chip", opd_m=80e-9, port=port(), pupil_fraction=1.0, transmission=STOP)
    yield PartiallySampledInterferometer(**setup(), swath=SWATH, bands=(band,))
    yield from _spectrometers()


def _campaign(inst):
    platform, initial = certified(_platform())
    mounted = inst.mount_on(platform, mount=IDENTITY)
    mode = AcquisitionMode(
        sequence=TimeInterval(SPAN.epoch, 0.002, 0.018), period_s=0.008, exposure_s=0.008
    )
    return OrbitPlanner(
        mounted=mounted,
        initial_platform_state=initial,
        stop_s=SPAN.stop_s,
        commands=(ScanCommand(mode),),
    )


def _search(planner, request):
    return find_observations(
        planner.mounted,
        request,
        mode=planner.commands[0].mode,
        interval=SPAN,
        initial_platform_state=planner.initial_platform_state,
    )


@pytest.mark.parametrize(
    "inst", tuple(_forecast_instruments()), ids=lambda inst: type(inst).__name__
)
def test_native_objectives_and_product_parity(inst):
    planner = _campaign(inst)
    mode = planner.commands[0].mode
    scan = planner.mounted.predict_acquisition(mode=mode, interval=mode.sequence)
    point = GroundPoint(0, 0)
    visible = scan.visibility(point)
    assert visible.read_ids
    if isinstance(inst, SpatialHeterodyneSpectrometer):
        assert visible.read_ids == tuple(range(6))
    grid = RasterGrid("EPSG:3857", (2, 0, -1, 0, -2, 1), (1, 1))
    cells = ((0, 0),)
    area = scan.coverage(grid=grid, cells=cells, sampling=SWATH.sampling)
    assert area.fractions[0][1] == pytest.approx(1.0)
    requests = {
        "visible": VisibilityRequest(point),
        "area": CoverageRequest(grid, cells, SWATH.sampling, 0.99),
    }
    plan = planner.plan_orbit(requests=requests)
    for key, request in requests.items():
        (solution,) = _search(planner, request).solutions
        assert plan.reports[key].satisfied
        assert plan.reports[key].read_ids == solution.read_ids
    assert scan.assess(point).measurements
    predicted = scan.assess()
    _, _, product = run(inst, scan.plan, scan.pose)
    assert predicted.measurements
    for expected, actual in zip(predicted.measurements, product.measurements, strict=True):
        assert (expected.element, expected.cycle, expected.complete, expected.cycle_closed) == (
            actual.element,
            actual.cycle,
            actual.complete,
            actual.cycle_closed,
        )
        assert expected.common_coverage == actual.common_coverage
        for planned, formed in zip(expected.components, actual.components, strict=True):
            assert (planned.label, planned.status, planned.coverage, planned.wavenumber_m_inv) == (
                formed.label,
                formed.status,
                formed.coverage,
                formed.wavenumber_m_inv,
            )


def test_visible_without_second_required_state():
    law = SteppedOPD(validity=SPAN, switch_times_s=(0.01,), paths_m=(0.0, 1.25e-7))
    inst = InterferometricImager(**setup(), opd_m=law, plus_port=port())
    planner = _campaign(inst)
    site = GroundPoint(0, 0)
    measure = MeasurementRequest(site)
    assert _search(planner, measure).solutions[0].read_ids == (0, 1)
    mode = replace(planner.commands[0].mode, pixels=lambda k: () if k else ((0, 0),))
    planner = replace(planner, commands=(ScanCommand(mode),))
    see = VisibilityRequest(site)
    assert _search(planner, see).solutions[0].read_ids == (0,)
    (failure,) = _search(planner, measure).rejected
    assert isinstance(failure.report, Assessment)
    assert failure.report.measurements[0].components[1].status == Status.NO_CONTRIBUTION
    plan = planner.plan_orbit(requests={"see": see, "measure": measure})
    assert plan.reports["see"].satisfied and not plan.reports["measure"].satisfied
    assert "NO_CONTRIBUTION" in str(plan.reports["measure"].reason)


def test_multi_detector_addressing_and_onboard_availability():
    inst = FixedFilterImager(**setup(), filter=A, optical_psf=PSF)
    p = inst.fpa.placement()
    other = replace(p, detector=replace(p.detector, detector_id="second"), origin_xy_m=(2e-5, 0.0))
    inst = replace(inst, fpa=FocalPlaneArray((p, other)), sums=((0, 2),))
    planner = _campaign(inst)
    mode = planner.commands[0].mode
    scan = planner.mounted.predict_acquisition(mode=mode, interval=mode.sequence)
    assert scan.visibility(GroundPoint(0, 0)).read_ids == (0, 2)
    assert not scan.assess(through_s=0.01).measurements[0].complete
    report = scan.assess()
    assert [m.element for m in report.measurements] == [(0, 0, 0), (1, 0, 0), (1, 0, 0)]
    assert report.measurements[0].components[0].read_ids == (0, 2)
    _, _, product = run(inst, scan.plan, scan.pose)
    assert [m.element for m in product.measurements] == [m.element for m in report.measurements]


def test_native_scene_and_ground_trigger_outside_filter_models():
    inst = InterferometricImager(**setup(), opd_m=80e-9, plus_port=port())
    planner = _campaign(inst)
    sequence = planner.commands[0].mode.sequence
    mode = AcquisitionMode(
        sequence=sequence, reference_ray=(0.0, 0.0, 1.0), along_track_gsd_m=3.0, exposure_s=0.004
    )
    planner = replace(planner, commands=(ScanCommand(mode),))
    coverage = CoverageRequest(SWATH.grid, ((0, 0),), SWATH.sampling, 0.9)
    request = SiteRequest(GroundPoint(0, 0), coverage=coverage)
    (solution,) = _search(planner, request).solutions
    assert solution.scene is not None
    plan = planner.plan_orbit(requests={"native": request})
    assert plan.reports["native"].read_ids == solution.read_ids
    assert len(solution.read_ids) == 3
    with pytest.raises(ValueError, match="ground step"):
        planner.mounted.predict_acquisition(
            mode=replace(mode, along_track_gsd_m=None), interval=sequence
        )


def test_rank_failure_and_disconnected_angular_windows():
    ft, _ = _spectrometers()
    planner = _campaign(replace(ft, sweep=replace(ft.sweep, paths_m=(0.0, 0.0))))
    point = GroundPoint(0, 0)
    (visible,) = _search(planner, VisibilityRequest(point)).solutions
    assert visible.read_ids == (0, 1)
    (failure,) = _search(planner, MeasurementRequest(point)).rejected
    assert isinstance(failure.report, Assessment)
    assert all(
        c.status == Status.RECONSTRUCTION_FAILED for c in failure.report.measurements[0].components
    )
    scan = visible.acquisition
    fields = ((-3e-5, -2e-5, -1e-5, 1e-5), (2e-5, 3e-5, -1e-5, 1e-5))
    split = replace(scan, channels=tuple(replace(ch, fields=fields) for ch in scan.channels))
    assert not split.visibility(point).read_ids
    assert split.coverage(grid=SWATH.grid, cells=((0, 0),), sampling=SWATH.sampling).fractions == (
        ((0, 0), 0.0),
    )


def test_cell_subset_is_an_objective_in_both_searches():
    mosaic = MosaicImager(**setup((2, 1)), mosaic=MOSAIC, optical_psf=PSF, swath=SWATH)
    planner = _campaign(mosaic)
    mode = replace(planner.commands[0].mode, pixels=((0, 0),))
    planner = replace(planner, commands=(ScanCommand(mode),))
    subset = MeasurementRequest(((0, 0),), SelectionRules(required=frozenset({"a"})))
    complete = MeasurementRequest(((0, 0),))
    (solution,) = _search(planner, subset).solutions
    assert _search(planner, complete).rejected
    plan = planner.plan_orbit(requests={"a": subset, "both": complete})
    assert solution.read_ids == plan.reports["a"].read_ids
    assert not plan.reports["both"].satisfied
