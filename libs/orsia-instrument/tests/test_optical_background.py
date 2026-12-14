"""Exercise thermal emission, accumulation and correction against physical references."""

from dataclasses import replace
from datetime import UTC, datetime
from math import expm1, sqrt

import numpy as np
import pytest
from instrument_acquisition_support import _StaticPose
from scipy.constants import c, h, k
from scipy.integrate import quad

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    AcquisitionPlan,
    CollectionCycle,
    Detector,
    DetectorSchedule,
    EntranceOptics,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    LinearVariableFilter,
    LinearVariableFilterImager,
    OpticalFilter,
    PixelAddress,
    ScheduledRead,
    ShutterSchedule,
)
from orsia_instrument.calibration import RadiometricCalibration, calibrate
from orsia_instrument.readout import ReadoutLaw, simulate_reads
from orsia_instrument.reads import MeasurementStatus, ReadFlag, ReadSensitivity
from orsia_instrument.thermal import (
    ImagerTemperatures,
    ImagerThermalModel,
    ShutterState,
    TableTemperatures,
    ThermalRateSample,
    ThermalRateTable,
    optical_background,
)

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
PIXEL = PixelAddress("chip", 0, 0)
OPEN, CLOSED = ShutterState.OPEN, ShutterState.CLOSED
TEMPS = ImagerTemperatures(305, 290, 300)
LAW = ReadoutLaw(1, 0, 0, 0, 1e9, adc_max_dn_override=2**32 - 1)


def curve(wavelengths, values):
    return SpectralCurve(
        np.array(wavelengths, dtype=np.float64), np.array(values, dtype=np.float64)
    )


def model(*, internal=0.8, transmission=0.4):
    detector = Detector(
        "chip",
        (1, 1),
        (12e-6, 12e-6),
        curve([8000, 12000], [0.7, 0.7]),
        active_size_xy_m=(10e-6, 8e-6),
    )
    camera = GenericCamera(
        EntranceOptics(0.1, 1e-4, 0.5),
        FixedFilterImager(
            OpticalFilter(transmission), IdealPointImage(), internal_transmission=internal
        ),
        FocalPlaneArray.single(detector),
    )
    return ImagerThermalModel(
        camera=camera,
        projected_solid_angle_sr=lambda pixel: 1e-5,
        objective_emissivity=0.2,
        shutter_emissivity=0.9,
        filter_emissivity={PIXEL: 0.1},
    )


def blackbody(temperature):
    def photons(w):
        radiance = 2 * h * c**2 / (w**5 * expm1(h * c / (k * w * temperature)))
        return radiance * w / (h * c)

    return 10e-6 * 8e-6 * 1e-5 * 0.7 * quad(photons, 8e-6, 12e-6)[0]


def test_downstream_paths_planck_units_and_filter_outside_scene_passband():
    m = model()
    a = m.component_rates(PIXEL, OPEN, TEMPS)
    b = m.component_rates(PIXEL, CLOSED, TEMPS)
    assert a.objective_e_s == pytest.approx(blackbody(305) * 0.2 * 0.8 * 0.4, rel=1e-12)
    assert a.shutter_e_s == b.objective_e_s == 0
    assert b.shutter_e_s == pytest.approx(blackbody(290) * 0.9 * 0.4, rel=1e-12)
    assert a.filter_e_s == b.filter_e_s == pytest.approx(blackbody(300) * 0.1, rel=1e-12)
    opaque = model(transmission=curve([8000, 10000, 12000], [0, 0, 0]))
    assert opaque.rate_e_s(PIXEL, OPEN, TEMPS) == pytest.approx(a.filter_e_s)
    assert opaque.rate_e_s(PIXEL, OPEN, replace(TEMPS, filter_K=301)) > a.filter_e_s
    with pytest.raises(ValueError, match="support"):
        model(transmission=curve([9000, 11000], [0.4, 0.4])).rate_e_s(PIXEL, OPEN, TEMPS)
    with pytest.raises(ValueError, match="detector band"):
        replace(m, objective_emissivity=curve([8100, 12000], [0.2, 0.2])).rate_e_s(
            PIXEL, OPEN, TEMPS
        )
    with pytest.raises(ValueError, match="solid angle"):
        replace(m, projected_solid_angle_sr=0).rate_e_s(PIXEL, OPEN, TEMPS)
    with pytest.raises(ValueError, match="emissivity"):
        replace(m, filter_emissivity={}).rate_e_s(PIXEL, OPEN, TEMPS)


@pytest.mark.parametrize("gradient", [0, -1e8, 1e8])
def test_lvf_active_area_average_of_a_linear_ramp(gradient):
    profile = curve([7000, 13000], [0.1, 0.7])
    m = model(transmission=profile)
    lvf = LinearVariableFilter(reference_transmission=profile, axis="x", gradient_nm_per_m=gradient)
    instrument = LinearVariableFilterImager(lvf, IdealPointImage(), internal_transmission=0.8)
    variable = replace(m, camera=GenericCamera(m.camera.entrance, instrument, m.camera.fpa))
    assert variable.rate_e_s(PIXEL, OPEN, TEMPS) == pytest.approx(
        m.rate_e_s(PIXEL, OPEN, TEMPS), rel=1e-12
    )


def test_named_axes_exact_nodes_interpolation_and_holes():
    samples = tuple(
        ThermalRateSample(PIXEL, OPEN, (x, y), r)
        for x, y, r in ((290, 280, 0), (300, 280, 20), (290, 300, 10), (300, 300, 50))
    )
    table = ThermalRateTable(("lens", "blade"), samples)

    def rate(x, y):
        return table.rate_e_s(PIXEL, OPEN, TableTemperatures({"blade": y, "lens": x}))

    assert rate(290, 280) == 0
    assert rate(295, 290) == 20
    assert rate(300, 290) == 35
    with pytest.raises(ValueError, match="outside"):
        rate(310, 290)
    with pytest.raises(ValueError, match="missing temperature"):
        table.rate_e_s(PIXEL, OPEN, TableTemperatures({"lens": 290}))
    with pytest.raises(ValueError, match="missing thermal"):
        table.rate_e_s(PIXEL, CLOSED, TableTemperatures({"lens": 290, "blade": 280}))
    table = replace(table, samples=samples[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        rate(295, 290)
    with pytest.raises(ValueError, match="distinct"):
        replace(table, temperature_axes=("a", "a"))
    with pytest.raises(ValueError, match="unique"):
        replace(table, samples=samples + samples)
    with pytest.raises(ValueError, match="nonnegative"):
        replace(samples[0], rate_e_s=-1)
    with pytest.raises(ValueError, match="positive"):
        TableTemperatures({"blade": np.nan})


def cycle(reset, *times, stop=None, first=0):
    return CollectionCycle(
        pixel=PIXEL,
        reset_end_s=reset,
        collection_stop_s=stop,
        reads=tuple(ScheduledRead(read_id=i, read_time_s=t) for i, t in enumerate(times, first)),
    )


def timing():
    detector = DetectorSchedule(cycles=(cycle(0, 0.010, 0.025, 0.030, stop=0.020),))
    shutter = ShutterSchedule(bounds_s=np.array([[0, 0.015]], dtype=np.float64))
    return AcquisitionPlan(epoch=EPOCH, detector=detector, shutter=shutter).resolve()


class Black:
    def spectrum(self, ray, t_s, lambda_nm):
        return np.zeros_like(lambda_nm)


def sensitivity(t, scales):
    return ReadSensitivity(
        t,
        TimeInterval(EPOCH, 0, 1e6),
        "radiance",
        "unit",
        "flat",
        np.array(scales, dtype=np.float64),
    )


@pytest.mark.parametrize("axes,point", [(("blade",), (290,)), (("lens", "blade"), (305, 290))])
def test_physical_simulation_table_calibration_and_error_model(axes, point):
    m = model()
    t = timing().select(np.array([1, 0, 2], dtype=np.int64))
    np.testing.assert_array_equal(t.collection_stop_s, [0.020] * 3)
    background = optical_background(t, m, TEMPS)
    a, b = (m.rate_e_s(PIXEL, s, TEMPS) for s in (OPEN, CLOSED))
    np.testing.assert_allclose(background.increment_e, [0.005 * (a + b), 0.010 * a, 0], rtol=1e-13)
    assert not background.increment_e.flags.writeable
    table = ThermalRateTable(
        axes, (ThermalRateSample(PIXEL, OPEN, point, a), ThermalRateSample(PIXEL, CLOSED, point, b))
    )
    estimates = TableTemperatures({"blade": 290, "lens": 305})
    pose = _StaticPose(TimeInterval(EPOCH, 0, 1))
    raw = simulate_reads(
        t,
        m.camera,
        pose,
        Black(),
        replace(LAW, dark_rate_e_s=400),
        np.random.default_rng(42),
        optical_frame=pose.optical_frame,
        time_samples_per_exposure=1,
        thermal_model=m,
        temperatures=TEMPS,
    )
    expected = np.random.default_rng(42).poisson([a * 0.01 + 4, 0.005 * (a + b) + 6, 2]).cumsum()
    np.testing.assert_array_equal(raw.dn, expected[[1, 0, 2]])
    scale = sensitivity(t, [2, 3, 4])
    seen = []

    def errors(reads, values, valid, estimate):
        seen.append(estimate)
        assert valid.all()
        return None, None

    cal = RadiometricCalibration(scale, 1, 0, 400, errors, table)
    result = calibrate(raw, cal, temperatures=estimates)
    np.testing.assert_array_equal(seen[0].increment_e, background.increment_e)
    np.testing.assert_allclose(
        result.values,
        (raw.dn - np.array([10, 4, 12], dtype=np.float64) - background.cumulative_e)
        / scale.electrons_per_unit,
    )
    with pytest.raises(ValueError, match="together"):
        calibrate(raw, cal)
    with pytest.raises(ValueError, match="collection stop"):
        replace(t, collection_stop_s=np.array([0.020, 0.010, 0.020], dtype=np.float64))


def test_saturation_zero_rate_and_binary_shutter():
    m = model()
    t = timing()
    pose = _StaticPose(TimeInterval(EPOCH, 0, 1))
    acq = m.camera.acquisition(
        t, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1
    )

    def draw(law, **kw):
        return acq.simulate_reads(Black(), law, np.random.default_rng(77), **kw)

    noisy = replace(LAW, dark_rate_e_s=1000, read_noise_e_rms=1)
    zero = replace(m, objective_emissivity=0, shutter_emissivity=0, filter_emissivity={PIXEL: 0})
    np.testing.assert_array_equal(
        draw(noisy).dn, draw(noisy, thermal_model=zero, temperatures=TEMPS).dn
    )
    raw = draw(replace(LAW, full_well_e=5), thermal_model=m, temperatures=TEMPS)
    assert np.all(raw.flags & int(ReadFlag.SATURATED_WELL))
    result = calibrate(
        raw,
        RadiometricCalibration(sensitivity(t, [1, 1, 1]), 1, 0, 0, thermal_model=m),
        temperatures=TEMPS,
    )
    assert np.all(result.status == MeasurementStatus.SATURATED)
    fractional = replace(t.windows, transmittance=np.full((3, 1), 0.5, dtype=np.float64))
    with pytest.raises(ValueError, match="binary"):
        optical_background(replace(t, windows=fractional), m, TEMPS)


def test_empirical_background_shot_noise_reset_and_temperature_bias():
    # One electron per DN with no read noise or clipping preserves integer Poisson draws.
    n = 6000
    t = AcquisitionPlan(
        epoch=EPOCH,
        detector=DetectorSchedule(
            cycles=tuple(cycle(2 * i, 2 * i + 1, 2 * i + 2, first=2 * i) for i in range(n))
        ),
    ).resolve()
    pose = _StaticPose(TimeInterval(EPOCH, 0, 2 * n))
    acq = model(internal=0).camera.acquisition(
        t, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1
    )
    table = ThermalRateTable(
        ("T",),
        (ThermalRateSample(PIXEL, OPEN, (290,), 80), ThermalRateSample(PIXEL, OPEN, (300,), 100)),
    )
    hot = TableTemperatures({"T": 300})
    raw = acq.simulate_reads(
        Black(), LAW, np.random.default_rng(783), thermal_model=table, temperatures=hot
    )
    assert not raw.flags.any()
    pairs = raw.dn.reshape(n, 2)
    np.testing.assert_allclose(pairs.mean(axis=0), [100, 200], atol=6 * sqrt(200 / n))
    # Independent adjacent pairs of cycles, with the shared increment only inside a cycle.
    cov = np.cov(raw.dn.reshape(-1, 4).T)
    expected = np.kron(
        np.eye(2, dtype=np.float64), np.array([[100, 100], [100, 200]], dtype=np.float64)
    )
    variance = np.diag(expected)
    sigma = np.sqrt((np.outer(variance, variance) + expected**2 + expected) / (n // 2 - 1))
    assert np.all(np.abs(cov - expected) < 6 * sigma)
    scale = sensitivity(t, np.tile(np.array([2, 4], dtype=np.float64), n))
    covariance = optical_background(t, table, hot).radiance_covariance(scale, [1, 0, 2])
    np.testing.assert_allclose(covariance, [[12.5, 12.5, 0], [12.5, 25, 0], [0, 0, 25]])
    cal = RadiometricCalibration(scale, 1, 0, 0, thermal_model=table)
    for temperature, residual in ((hot, 0), (TableTemperatures({"T": 290}), 10)):
        measured = calibrate(raw, cal, temperatures=temperature)
        np.testing.assert_allclose(
            measured.values.reshape(n, 2).mean(axis=0), residual, atol=6 * sqrt(25 / n)
        )
