"""Check reusable spectral responses against native charge and observation processing."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from instrument_acquisition_support import finite_band_camera

from orsia_foundations.covariance import Covariance
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.pose import EarthFrame, OpticalFrame
from orsia_foundations.radiometry import (
    PredictionStatus,
    RadianceSegment,
    TabulatedRadianceSpectrum,
)
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    AcquisitionPlan,
    CollectionCycle,
    Detector,
    DetectorSchedule,
    FilterMosaic,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    PixelAddress,
    ScheduledRead,
    ShutterSchedule,
    SlitSpectrometer,
    lorentzian_transmission,
    regular_frames,
)
from orsia_instrument.acquisition import ExpectedCharge, SpectralTimeline
from orsia_instrument.reads import ReadSensitivity
from orsia_observations.coaddition import coadd_coefficients
from orsia_observations.measure import MeasurementErrors, project_errors
from orsia_observations.placement import ImagePlacement

_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
_FRAME = OpticalFrame(("right", "up", "forward"))
_TIME_RULE = {"optical_frame": _FRAME, "time_samples_per_exposure": 1}


@dataclass(frozen=True)
class _Pose:
    validity: TimeInterval = TimeInterval(_EPOCH, 0.0, 4.0)
    earth_frame: EarthFrame = "ITRF"
    optical_frame: OpticalFrame = _FRAME

    def at(self, t_s):
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)


@dataclass(frozen=True)
class _Field:
    table: TabulatedRadianceSpectrum
    second_table: TabulatedRadianceSpectrum | None = None

    def tabulated_spectrum(self, ray, t_s):
        return self.second_table if self.second_table is not None and t_s > 1 else self.table


def _sensitivity(timing, electrons):
    return ReadSensitivity(timing, _Pose().validity, "radiance", "unit L", "flat", electrons)


def _cycle(row, reset, stops, first=0):
    return CollectionCycle(
        pixel=PixelAddress("D", row, 0),
        reset_end_s=reset,
        reads=tuple(
            ScheduledRead(read_id=i, read_time_s=stop) for i, stop in enumerate(stops, first)
        ),
    )


_SINGLE_PIXEL = Detector("D", (1, 1), (12e-6, 12e-6), 0.9)


def _single_acquisition(schedule):
    camera = finite_band_camera(FocalPlaneArray.single(_SINGLE_PIXEL))
    return camera.acquisition(schedule.resolve(), _Pose(), **_TIME_RULE)


def test_wavenumber_basis_keeps_support_and_read_prefix():
    # A gap inside optical support is not covered. The second read in the covered
    # case collects no additional light, but still includes the first read's charge.
    coordinates = np.array([18000, 20000, 20000.001, 23000], dtype=np.float64)
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, coordinates, breaks=(2,))
    schedule = AcquisitionPlan(
        epoch=_EPOCH, detector=DetectorSchedule(cycles=(_cycle(0, 0, (1, 2)),))
    )
    response = _single_acquisition(schedule).prepare_spectral_response(grid)
    assert np.all(response.status == PredictionStatus.OUTSIDE_MODEL)
    assert np.isnan(response.charge(np.full(4, np.nan, dtype=np.float64)).electrons).all()
    scene = SpectralTimeline(
        epoch=_EPOCH, initial=lambda _: pytest.fail("a read outside spectral support has no nodes")
    )
    temporal = _single_acquisition(schedule).prepare_spectral_response(grid, scene=scene)
    charge = temporal.charge(scene)
    np.testing.assert_array_equal(charge.status, response.status)
    assert np.isnan(charge.electrons).all()

    coordinates[2] = 21000
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, coordinates)
    shutter = ShutterSchedule(
        bounds_s=np.array([[0, 1]], dtype=np.float64),
        transmittance=np.array([0.75], dtype=np.float64),
    )
    acquisition = _single_acquisition(replace(schedule, shutter=shutter))
    response = acquisition.prepare_spectral_response(grid)
    grid.points[0] = 17000
    assert response.grid.points[0] == 18000
    assert not response.coefficients.flags.writeable
    assert not response.status.flags.writeable
    density = np.array([1, 4, 2, 3], dtype=np.float32)
    table = TabulatedRadianceSpectrum(
        grid.coordinate,
        (RadianceSegment(coordinates, density),),
    )
    field = _Field(table)
    expected = acquisition.charge(field)
    assert expected.electrons[0] > 0
    actual = response.charge(density)
    assert isinstance(actual, ExpectedCharge) and isinstance(expected, ExpectedCharge)
    assert actual.timing is expected.timing is acquisition.timing
    np.testing.assert_array_equal(actual.valid, [True, True])
    np.testing.assert_allclose(actual.electrons, expected.electrons, rtol=2e-12, atol=0)
    np.testing.assert_array_equal(actual.electrons[0], actual.electrons[1])
    sensitivity = _sensitivity(response.timing, np.full(2, 2e8, dtype=np.float64))
    native = acquisition.read_response(sensitivity)
    native_y, native_codes = native.predict(field)
    y, codes = response.radiance(density, sensitivity)
    np.testing.assert_array_equal(codes, native_codes)
    np.testing.assert_allclose(y, native_y, rtol=2e-12, atol=0)


def test_preparation_and_prediction_keep_unknowns_and_validate_active_samples():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([450, 550], dtype=np.float32))
    schedule = AcquisitionPlan(
        epoch=_EPOCH,
        detector=regular_frames(
            _SINGLE_PIXEL, start_s=0, stop_s=6, exposure_duration_s=1, frame_period_s=5
        ),
    )
    acquisition = _single_acquisition(schedule)
    response = acquisition.prepare_spectral_response(grid)
    density = np.array([[2, 3], [np.nan, np.nan]], dtype=np.float32)
    charge = response.charge(density)
    assert charge.electrons[0] > 0 and np.isnan(charge.electrons[1])
    np.testing.assert_array_equal(
        charge.status, [PredictionStatus.VALID, PredictionStatus.MISSING_POSE]
    )
    shared = response.charge(density[0])
    np.testing.assert_array_equal(shared.status, charge.status)
    np.testing.assert_allclose(shared.electrons, charge.electrons, rtol=2e-12, atol=0)
    with pytest.raises(ValueError, match="radiance nonnegative"):
        response.charge(-density[0])
    with pytest.raises(ValueError, match="native read and spectral axes"):
        response.charge(density[0, :1])
    with pytest.raises(ValueError, match="native read and spectral axes"):
        response.charge_jacobian(density)
    sensitivity = _sensitivity(schedule.resolve(), charge.electrons)
    with pytest.raises(ValueError, match="exact read schedule"):
        response.radiance(density, sensitivity)
    with pytest.raises(ValueError, match="exact read schedule"):
        acquisition.read_response(sensitivity)
    sensitivity = _sensitivity(response.timing, np.full(2, np.nan, dtype=np.float64))
    _, codes = response.radiance(density, sensitivity)
    np.testing.assert_array_equal(
        codes, [PredictionStatus.MISSING_CHARACTERIZATION, PredictionStatus.MISSING_POSE]
    )


def test_time_resolved_switch_preserves_shutter_weights_and_resets():
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, np.array([18000, 20000, 20100, 23000], dtype=np.float64)
    )
    shutter = ShutterSchedule(
        bounds_s=np.array([[0, 2], [3, 4]], dtype=np.float64),
        transmittance=np.array([0.5, 0.25], dtype=np.float64),
    )
    plan = AcquisitionPlan(
        epoch=_EPOCH,
        detector=DetectorSchedule(cycles=(_cycle(0, 3, (4,), first=3), _cycle(0, 0, (1, 2, 3)))),
        shutter=shutter,
    )
    acquisition = _single_acquisition(plan)
    density = np.array([1, 4, 2, 3], dtype=np.float32)
    times = []

    def early(t_s):
        times.append(t_s)
        return density

    def late(t_s):
        times.append(t_s)
        return 3 * density

    scene = SpectralTimeline(
        epoch=_EPOCH,
        initial=early,
        changes=((-1, early), (0, early), *((t, late) for t in (0.25, 1, 2, 2.5, 3, 4, 5))),
    )
    response = acquisition.prepare_spectral_response(grid, scene=scene)
    assert times == []
    steady = acquisition.prepare_spectral_response(grid).charge(density)
    actual = response.charge(scene)
    assert times == [0.125, 0.625, 1.5, 3.5]
    assert actual.timing is steady.timing
    np.testing.assert_array_equal(actual.status, steady.status)
    # Normalize by the same camera's charge over one open second, before the shutter factor.
    per_second = steady.electrons[1] / 0.5
    np.testing.assert_allclose(
        actual.electrons / per_second, [0.75, 1.25, 2.75, 2.75], atol=0, rtol=2e-12
    )


def test_time_resolved_requires_prepared_epoch_and_changes_at_offset_reset():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([450, 550], dtype=np.float64))
    plan = AcquisitionPlan(
        epoch=_EPOCH, detector=DetectorSchedule(cycles=(_cycle(0, 2, (2.5, 3)),))
    )
    acquisition = _single_acquisition(plan)
    red = np.array([1, 4], dtype=np.float64)
    blue = np.array([5, 1], dtype=np.float64)
    scene = SpectralTimeline(epoch=_EPOCH, initial=red, changes=((2.25, blue),))
    assert scene.spectrum_at(2.0) is red
    assert scene.spectrum_at(2.25) is blue

    def unexpected_sample(t_s):
        pytest.fail(f"incompatible scene evaluated at {t_s}")

    # 0.25 s from the reset is only valid if the declared origin moves with it.
    wrong_epoch = replace(
        scene,
        epoch=_EPOCH + timedelta(seconds=2),
        initial=unexpected_sample,
        changes=((0.25, unexpected_sample),),
    )
    with pytest.raises(ValueError, match="same UTC epoch"):
        acquisition.prepare_spectral_response(grid, scene=wrong_epoch)
    response = acquisition.prepare_spectral_response(grid, scene=scene)
    with pytest.raises(ValueError, match="same UTC epoch"):
        response.charge(wrong_epoch)
    with pytest.raises(ValueError, match="prepare the response again"):
        response.charge(
            replace(scene, changes=((2.3, unexpected_sample),), initial=unexpected_sample)
        )

    # The constant response over one second supplies the two independent charge rates.
    steady = acquisition.prepare_spectral_response(grid)
    a, b = steady.charge(red).electrons[-1], steady.charge(blue).electrons[-1]
    np.testing.assert_allclose(
        response.charge(scene).electrons, [a / 4 + b / 4, a / 4 + 3 * b / 4], rtol=2e-12
    )
    variant = replace(scene, initial=blue, changes=((2.25, red),))
    np.testing.assert_allclose(
        response.charge(variant).electrons, [b / 4 + a / 4, b / 4 + 3 * a / 4], rtol=2e-12
    )


def test_time_resolved_scene_method_matches_direct_charge_at_shared_nodes():
    grid = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([449, 500, 500.1, 551], dtype=np.float64)
    )
    detector = Detector("D", (2, 1), (12e-6, 12e-6), 0.9)
    camera = finite_band_camera(FocalPlaneArray.single(detector))
    plan = AcquisitionPlan(
        epoch=_EPOCH, detector=regular_frames(detector, start_s=0, stop_s=1, exposure_duration_s=1)
    )
    acquisition = camera.acquisition(
        plan.resolve(), _Pose(), optical_frame=_FRAME, time_samples_per_exposure=2
    )
    seen = []

    class DriftingScene:
        def spectrum_at(self, t_s):
            density = np.array([2, 1 + t_s**3, 1, 4 - t_s], dtype=np.float64)
            return TabulatedRadianceSpectrum(
                grid.coordinate, (RadianceSegment(grid.points, density),)
            )

        def tabulated_spectrum(self, ray, t_s):
            return self.spectrum_at(t_s)

    scene = DriftingScene()

    def record(t_s):
        seen.append(t_s)
        return scene.spectrum_at(t_s)

    timeline = SpectralTimeline(epoch=_EPOCH, initial=record)
    response = acquisition.prepare_spectral_response(grid, scene=timeline)
    assert seen == []
    direct = acquisition.charge(scene)
    np.testing.assert_allclose(response.charge(timeline).electrons, direct.electrons, rtol=2e-12)
    np.testing.assert_allclose(seen, (1 + np.polynomial.legendre.leggauss(2)[0]) / 2)
    assert not response.grid.points.flags.writeable
    assert not response.status.flags.writeable
    with pytest.raises(ValueError, match="spectral coordinate and segments"):
        response.charge(
            replace(
                timeline,
                initial=lambda t: TabulatedRadianceSpectrum(
                    SpectralCoordinate.WAVENUMBER_CM1, scene.spectrum_at(t).segments
                ),
            )
        )
    grid.points[0] = 448
    with pytest.raises(ValueError, match="prepared spectral points"):
        response.charge(timeline)


def test_time_resolved_skips_unavailable_prefixes_and_rejects_bad_inputs():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([450, 550], dtype=np.float64))
    schedule = AcquisitionPlan(
        epoch=_EPOCH,
        detector=DetectorSchedule(cycles=(_cycle(0, 0, (1,)), _cycle(0, 3, (5, 6), first=1))),
        shutter=ShutterSchedule(bounds_s=np.array([[0, 1], [3, 3.5], [4, 5]], dtype=np.float64)),
    )
    acquisition = _single_acquisition(schedule)
    density = np.ones(2, dtype=np.float64)

    def spectrum_at(t_s):
        assert t_s == 0.5  # Discard even the supported nodes of an unavailable increment.
        return density

    scene = SpectralTimeline(epoch=_EPOCH, initial=spectrum_at)
    response = acquisition.prepare_spectral_response(grid, scene=scene)
    charge = response.charge(scene)
    np.testing.assert_array_equal(
        charge.status,
        [PredictionStatus.VALID, PredictionStatus.MISSING_POSE, PredictionStatus.MISSING_POSE],
    )
    assert charge.electrons[0] > 0 and np.isnan(charge.electrons[1:]).all()
    for bad_breaks in ((0.5, 0.5), (1.0, 0.5), (np.inf,)):
        with pytest.raises(ValueError, match="finite and strictly increasing"):
            replace(scene, changes=tuple((t, density) for t in bad_breaks))
    with pytest.raises(ValueError, match="timezone-aware UTC datetime"):
        replace(scene, epoch=_EPOCH.replace(tzinfo=None))
    with pytest.raises(ValueError, match="query time must be finite"):
        scene.spectrum_at(np.nan)
    with pytest.raises(ValueError, match="time quadrature nodes are not resolved"):
        acquisition.prepare_spectral_response(
            grid, scene=replace(scene, changes=((float(np.nextafter(1.0, 0.0)), density),))
        )
    for bad_density in (-density, density[:1], density * np.nan):
        with pytest.raises(ValueError, match="finite, nonnegative and aligned"):
            response.charge(replace(scene, initial=bad_density))
    with pytest.raises(ValueError, match="overflowed"):
        response.charge(replace(scene, initial=density * 1e308))


def test_uniform_scene_spectrum_with_direction_dependent_slit_band():
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([498, 502], dtype=np.float64))
    fpa = FocalPlaneArray.single(_SINGLE_PIXEL)
    camera = GenericCamera(
        finite_band_camera(fpa).entrance,
        SlitSpectrometer(
            slit_x_bounds_m=(-3e-6, 3e-6),
            slit_y_bounds_m=(-6e-6, 6e-6),
            reference_detector_rc=(0, 0),
            reference_wavelength_nm=500,
            magnification_xy=(1, 1),
            dispersion_m_per_nm=1e-5,
            optical_psf=IdealPointImage(),
        ),
        fpa,
    )
    timing = AcquisitionPlan(
        epoch=_EPOCH,
        detector=regular_frames(_SINGLE_PIXEL, start_s=0, stop_s=1, exposure_duration_s=1),
    ).resolve()
    acquisition = camera.acquisition(timing, _Pose(), **_TIME_RULE)
    response = acquisition.prepare_spectral_response(grid)
    density = np.array([[1, 3]], dtype=np.float64)
    field = _Field(
        TabulatedRadianceSpectrum(grid.coordinate, (RadianceSegment(grid.points, density[0]),))
    )
    expected = acquisition.charge(field)
    assert expected.electrons[0] > 0
    np.testing.assert_allclose(response.charge(density).electrons, expected.electrons, rtol=2e-10)


@pytest.fixture(scope="module")
def strip():
    points = np.linspace(450.0, 550.0, 25, dtype=np.float64)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, points)
    filters = tuple(
        (OpticalFilter(lorentzian_transmission(centre_nm=centre, fwhm_nm=7.0, peak=0.7)),)
        for centre in range(455, 550, 10)
    )
    fpa = FocalPlaneArray.single(Detector("D", (10, 1), (12e-6, 12e-6), 0.9))
    base = finite_band_camera(fpa)
    # The tabulated stop defines the finite blocking support for every band.
    stop = SpectralCurve(points[[0, -1]], np.ones(2, dtype=np.float64))
    camera = replace(
        base,
        entrance=replace(base.entrance, transmission=stop),
        instrument=FixedFilterImager(
            FilterMosaic(filters, pixels_per_block_rc=(1, 1)), IdealPointImage()
        ),
    )
    plan = AcquisitionPlan(
        epoch=_EPOCH,
        detector=DetectorSchedule(
            cycles=tuple(_cycle(row, 0, (1,), row) for row in range(10))
            + tuple(_cycle(row, 1, (3,), 10 + row) for row in range(10))
        ),
    )
    acquisition = camera.acquisition(plan.resolve(), _Pose(), **_TIME_RULE)
    return acquisition.prepare_spectral_response(grid), acquisition


def test_ten_band_coaddition_shares_admission_and_weights(strip):
    response, acquisition = strip
    grid = response.grid
    flat = np.ones(response.coefficients.shape, dtype=np.float64)
    scale = response.charge(flat).electrons
    sensitivity = _sensitivity(response.timing, scale)
    np.testing.assert_allclose(scale[10:] / scale[:10], 2, rtol=2e-12)
    spectrum = 1.0 - 0.25 * np.exp(-(((grid.points - 501.0) / 8.0) ** 2))
    density = flat * spectrum
    density[10:] *= 0.8
    field = _Field(
        TabulatedRadianceSpectrum(grid.coordinate, (RadianceSegment(grid.points, density[0]),)),
        TabulatedRadianceSpectrum(grid.coordinate, (RadianceSegment(grid.points, density[10]),)),
    )
    expected = acquisition.charge(field)
    charges = response.charge(density).electrons
    np.testing.assert_allclose(charges, expected.electrons, rtol=2e-10, atol=0)
    radiance, codes = response.radiance(density, sensitivity)
    assert np.all(codes == PredictionStatus.VALID)
    derivatives = np.stack((-flat, flat * (grid.points - 500) / 50), axis=-1)
    derivatives[10:, :, 1] *= 0.7
    jac, codes = response.radiance_jacobian(derivatives, sensitivity)
    assert np.all(codes == PredictionStatus.VALID)
    np.testing.assert_allclose(response.charge_jacobian(derivatives) / scale[:, None], jac)
    np.testing.assert_allclose(jac[:, 0], -1, rtol=2e-12)

    # Same coefficients for the ratio of sums, the Jacobian and correlated errors.
    placement = ImagePlacement((1, 10))
    admitted = np.ones((1, 10), dtype=np.bool_)
    partial = admitted.copy()
    partial[0, 5] = False
    x = np.arange(20, dtype=np.float64) / 10
    covariance = np.eye(20, dtype=np.float64) + x[:, None] * x[None, :]
    bias = np.linspace(-1, 1, 20, dtype=np.float64)

    def provider(indices):
        return Covariance.from_matrix(covariance[np.ix_(indices, indices)])

    errors = MeasurementErrors(sensitivity.space, bias, provider)
    output = MeasurementSpace(("band",), (10,), sensitivity.quantity, sensitivity.unit)
    for mask in (admitted, partial):
        weights = coadd_coefficients(
            placement, [(admitted, scale[:10][None, :]), (mask, scale[10:][None, :])], slice(0, 1)
        )
        actual = radiance.copy()
        actual[10:][~mask[0]] = np.nan
        reference = (charges[:10] + np.where(mask[0], charges[10:], 0)) / (
            scale[:10] + np.where(mask[0], scale[10:], 0)
        )
        combined = weights @ actual
        np.testing.assert_allclose(combined, reference, rtol=2e-12)
        if mask is partial:
            assert combined[5] == radiance[5]
            assert combined[5] != (charges[5] + charges[15]) / (scale[5] + scale[15])
        plus, _ = response.radiance(density + 1e-4 * derivatives[:, :, 1], sensitivity)
        minus, _ = response.radiance(density - 1e-4 * derivatives[:, :, 1], sensitivity)
        np.testing.assert_allclose(
            weights @ jac[:, 1], (weights @ plus - weights @ minus) / 2e-4, atol=1e-11
        )
        projected = project_errors(errors, output, weights)
        assert projected is not None and projected.covariance_provider is not None
        assert projected.signed_bias is not None
        projected_covariance = projected.covariance_provider(np.arange(10, dtype=np.intp))
        assert projected_covariance is not None
        dense = weights.toarray()
        np.testing.assert_allclose(projected.signed_bias, dense @ bias)
        np.testing.assert_allclose(
            projected_covariance.to_dense(max_bytes=800),
            dense @ covariance @ dense.T,
        )
