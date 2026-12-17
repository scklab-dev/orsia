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
from orsia_geometry.frames import CartesianStates
from orsia_geometry.geolocation.jitter import JitterHistory
from orsia_geometry.geolocation.pose import OpticalMount, OpticalPoseModel, Platform
from orsia_geometry.geolocation.status import GeolocationStatus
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
from orsia_instrument.acquisition.reads import MeasurementStatus as Status
from orsia_instrument.acquisition.reads import ReadFlag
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


def test_slit_coordinate_and_radiance():
    inst = SlitSpectrometer(
        **setup((1, 2)),
        slit_x_bounds_m=(-5e-6, 5e-6),
        slit_y_bounds_m=(-5e-6, 5e-6),
        reference_detector_rc=(0, 0),
        reference_wavelength_nm=503.0,
        magnification_xy=(1, 1),
        dispersion_m_per_nm=5e-6,
        optical_psf=PSF,
    )
    _, a, b = run(inst, regular_plan(inst, 0.02))
    assert [s.channel.wavelength_nm for s in a.samples] == [503.0, 505.0]
    np.testing.assert_allclose(b.values, [2.0, 2.0], rtol=1e-4)


def test_reconstruction_and_spectral_ambiguity():
    class LinearDensity:
        def spectrum(self, ray, t_s, lambda_nm):
            sigma = 1e9 / lambda_nm
            return (0.0006 - 0.0002 * (sigma - 1.96e6) / 41000) * 1e9 / lambda_nm**2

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
