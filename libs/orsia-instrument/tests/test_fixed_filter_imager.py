"""Verify absolute optical area, focal-plane correspondence and point support."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import erf, erfc, sqrt
from typing import Any, cast

import numpy as np
import pytest

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralCoverage
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FixedFilterOptics,
    FocalPlaneArray,
    GaussianPSF,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    OpticalPSF,
    PixelAddress,
    detector_projection,
    optical_response,
)
from orsia_instrument.camera.psf import gaussian_pixel_fraction

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
NM = SpectralCoordinate.WAVELENGTH_NM
FULL = SpectralCoverage(NM, ((400, 600),))
FPA = Detector("detector", (1, 2), (1.2, 1.0), 0.74, active_size_xy_m=(0.8, 0.6))
CAMERA = GenericCamera(
    EntranceOptics(0.9, 0.017, 1.0),
    FixedFilterOptics(OpticalFilter(0.65), IdealPointImage()),
    FocalPlaneArray.single(FPA, optical_axis_rc=(0.25, -0.5 / 1.2)),
)
REAR = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
WAVES = np.array([500.0], dtype=np.float64)
TIMES = np.array([2.0], dtype=np.float64)


def active_bounds(camera: GenericCamera[FixedFilterOptics], pixel_rc: tuple[int, int]):
    return camera.instrument.registered_footprint(camera.fpa.placement(), pixel_rc).bounds_m


def area_at(
    camera,
    rays=REAR,
    times=TIMES,
    wavelengths=WAVES,
    *,
    epoch=EPOCH,
    **kwargs,
):
    return optical_response(
        camera,
        epoch=epoch,
        directions_i=rays,
        times_s=times,
        wavelength_nm=wavelengths,
        **kwargs,
    )


def rays_at_xy(xy):
    xyz = np.column_stack((xy, np.full(len(xy), CAMERA.entrance.focal_length_m, dtype=np.float64)))
    return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


def test_absolute_area_and_nominal_projection_use_the_same_mount():
    times = np.array([1.0, 3.0, 2.0], dtype=np.float64)
    # Fractional column 0.5 is nominally supported but lies in the interpixel gap.
    projected = detector_projection(CAMERA).pixels_to_directions(
        np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]], dtype=np.float64), times
    )
    assert projected.valid.all()
    rays = projected.directions_i
    times = np.concatenate((times, np.full(2, 2, dtype=times.dtype)))
    rays = np.vstack((rays, -rays[0], np.array([1.0, 0.0, 0.0], dtype=rays.dtype)))
    waves = np.array([600.0, 400.0], dtype=np.float64)
    response = area_at(CAMERA, rays, times, waves, working_dtype=np.float32)
    assert response.shape == (1, 2, 5, 2) and response.dtype == np.float64
    area = response[0, 0]
    expected_left = 0.017 * 0.74 * 0.65 * rays[0, 2]
    np.testing.assert_allclose(area[0], [expected_left, expected_left], rtol=1e-7)
    assert not area[1:].any()
    expected = 0.017 * 0.74 * 0.65 * rays[2, 2]
    np.testing.assert_allclose(response[0, 1, 2], [expected, expected], rtol=1e-7)
    assert not response[0, 1, [0, 1, 3, 4]].any()

    changed = replace(
        CAMERA,
        fpa=FocalPlaneArray.single(
            replace(FPA, active_size_xy_m=(0.4, 0.3)), optical_axis_rc=(0.25, -0.5 / 1.2)
        ),
        entrance=replace(CAMERA.entrance, pupil_area_m2=0.034),
    )
    assert area_at(changed, rays[:1], times[:1], waves)[0, 0, 0, 0] == pytest.approx(
        2 * expected_left
    )


def test_float32_optical_factors_preserve_a_weak_effective_area():
    factor = 1e-30
    camera = replace(
        CAMERA,
        entrance=replace(CAMERA.entrance, transmission=factor),
        instrument=replace(CAMERA.instrument, filter=OpticalFilter(factor)),
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    result = area_at(
        camera, rays, pixel=PixelAddress(FPA.detector_id, 0, 0), working_dtype=np.float32
    )

    expected = 0.017 * rays[0, 2] * 0.74 * float(np.float32(factor)) ** 2
    assert result[0, 0] == pytest.approx(expected, rel=1e-7, abs=0)
    assert result.dtype == np.float64


def test_focal_plane_projection_uses_optical_axes_without_detector_clipping():
    expected = np.array([[0.0, 0.0], [0.5, -0.25], [2.35, -0.25]], dtype=np.float64)
    rays = rays_at_xy(expected)
    projected, xy = CAMERA.entrance.focal_xy(rays)
    np.testing.assert_array_equal(projected, [True, True, True])
    np.testing.assert_allclose(xy, expected)
    assert xy.dtype == np.float64

    result = detector_projection(CAMERA).directions_to_pixels(
        rays, np.full(3, 2.0, dtype=np.float64)
    )
    np.testing.assert_array_equal(result.valid, [True, True, False])
    np.testing.assert_allclose(result.pixels_rc[0], CAMERA.fpa.placement().optical_axis_rc)
    np.testing.assert_allclose(result.pixels_rc[1], [0.0, 0.0], atol=1e-15)
    assert np.isnan(result.pixels_rc[2]).all()


def test_focal_plane_projection_masks_invalid_rays_without_warnings():
    rays = np.array(
        [
            [0, 0, -1],
            [1, 0, 0],
            [np.nan, 0, 1],
            [0, 0, np.inf],
            [1, 0, np.finfo(np.float64).tiny / 8],
        ],
        dtype=np.float64,
    )
    with np.errstate(all="raise"):
        valid, xy = CAMERA.entrance.focal_xy(rays)
    assert not valid.any() and np.isnan(xy).all()


def test_focal_plane_projection_accepts_float32_directions():
    objective = EntranceOptics(0.25, 0.03, 0.5)
    rays = np.array([[0.0, 0.0, 1.0], [2.0, -0.5, 0.25], [0.0, 1.0, 0.0]], dtype=np.float32)
    valid, xy = objective.focal_xy(rays)
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_allclose(xy, [[0.0, 0.0], [2.0, -0.5], [np.nan, np.nan]])
    assert xy.dtype == np.float64


def test_focal_plane_projection_requires_float_direction_rows():
    with pytest.raises(ValueError, match="shape"):
        CAMERA.entrance.focal_xy(np.ones(3, dtype=np.float64))
    with pytest.raises(ValueError, match="float32 or float64"):
        CAMERA.entrance.focal_xy(cast(Any, np.ones((1, 3), dtype=np.float16)))


def test_directions_to_pixels_requires_float64_directions():
    rays = cast(Any, np.ones((1, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="float64"):
        detector_projection(CAMERA).directions_to_pixels(rays, np.array([2.0], dtype=np.float64))


def test_passband_depends_on_pixel_image_position_and_wavelength_but_not_time():
    def transmission(*, pixel_rc, focal_xy_m, wavelength_nm):
        assert focal_xy_m.dtype == wavelength_nm.dtype == np.dtype(np.float64)
        assert not (focal_xy_m.flags.writeable or wavelength_nm.flags.writeable)
        sign = 1 if pixel_rc == (0, 0) else -1
        return 0.3 + sign * 0.001 * focal_xy_m[:, :1] * (wavelength_nm - 500)

    camera = replace(
        CAMERA, instrument=replace(CAMERA.instrument, filter=OpticalFilter(transmission))
    )
    times, waves = (
        np.array([1.0, 3.0], dtype=np.float64),
        np.array([400.0, 600.0], dtype=np.float64),
    )
    for col, sign in ((1, -1), (0, 1)):
        low, high = active_bounds(camera, (0, col))
        # Include both closed active edges.
        rays = rays_at_xy(np.stack((low, high)))
        area = area_at(camera, rays, times, waves)[0, col]
        expected = 0.3 + sign * 0.001 * np.array([[low[0]], [high[0]]], dtype=np.float64) * (
            waves - 500
        )
        np.testing.assert_allclose(area, (0.017 * 0.74 * rays[:, 2:]) * expected)
        assert abs(np.linalg.det(area)) > 1e-8  # A product of angular and spectral marginals fails.
        later = area_at(camera, rays, times + 10, waves, epoch=EPOCH + timedelta(days=1))
        np.testing.assert_array_equal(later[0, col], area)
        assert times.flags.writeable and waves.flags.writeable


def test_known_inactive_area_is_zero_even_with_an_unusable_transmission_callback():
    def unused(**_):
        pytest.fail("inactive rays must not reach transmission")

    camera = replace(CAMERA, instrument=replace(CAMERA.instrument, filter=OpticalFilter(unused)))
    np.testing.assert_array_equal(area_at(camera), np.zeros((1, 2, 1, 1), dtype=np.float64))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ideal_imager_does_not_fill_a_narrow_gap_or_double_count_a_shared_edge(dtype):
    fpa = Detector("two pixels", (1, 2), (1.0, 1.0), 1.0, active_size_xy_m=(1.0 - 2**-22, 1.0))
    imager = FixedFilterOptics(OpticalFilter(1.0), IdealPointImage())
    camera = GenericCamera(
        EntranceOptics(1, 1, 1), imager, FocalPlaneArray.single(fpa, optical_axis_rc=(0.0, -0.5))
    )
    rays = np.array([[1 / sqrt(2), 0, 1 / sqrt(2)]], dtype=dtype)  # Exactly u = 1.
    times, waves = np.zeros(1, dtype=np.float64), np.array([500], dtype=dtype)
    assert not area_at(camera, rays, times, waves).any()
    full = replace(
        camera,
        fpa=FocalPlaneArray.single(
            replace(fpa, active_size_xy_m=(1.0, 1.0)), optical_axis_rc=(0.0, -0.5)
        ),
    )
    np.testing.assert_array_equal(area_at(full, rays, times, waves).ravel(), [0, rays[0, 2]])


def test_area_indexes_shared_and_pixel_specific_samples_in_native_order():
    def transmission(*, pixel_rc, focal_xy_m, wavelength_nm):
        row, col = pixel_rc
        return 0.1 + 0.2 * row + 0.1 * col + 0.0001 * (wavelength_nm - 400)

    camera = replace(
        CAMERA,
        fpa=FocalPlaneArray.single(
            replace(FPA, shape_rc=(2, 3)), optical_axis_rc=(0.25, -0.5 / 1.2)
        ),
        instrument=replace(CAMERA.instrument, filter=OpticalFilter(transmission)),
    )
    shape_rc = camera.fpa.placement().detector.shape_rc
    shared_pixels = np.array(list(np.ndindex(shape_rc)), dtype=np.float64)
    shared_times = np.linspace(1, 3, len(shared_pixels), dtype=np.float64)
    projected = detector_projection(camera).pixels_to_directions(shared_pixels, shared_times)
    rays = projected.directions_i
    waves = np.array([580.0, 410.0], dtype=np.float64)
    shared_area = area_at(camera, rays, shared_times, waves, working_dtype=np.float32)
    ray_at = np.arange(len(rays)).reshape(shape_rc)
    paired_rays = np.stack((rays[ray_at], -rays[ray_at]), axis=-2)
    paired_times = np.stack(
        (shared_times[ray_at], np.full(ray_at.shape, 2.0, dtype=np.float64)), axis=-1
    )
    paired_area = area_at(camera, paired_rays, paired_times, waves, working_dtype=np.float32)
    shared_time_area = area_at(camera, paired_rays, np.array([2.0, 2.0], dtype=np.float64), waves)
    pixel_time_area = area_at(
        camera, rays, np.full((*shape_rc, len(rays)), 2.0, dtype=np.float64), waves
    )
    assert shared_area.shape == (2, 3, 6, 2) and shared_area.dtype == np.float64
    assert paired_area.shape == (2, 3, 2, 2) and paired_area.dtype == np.float64
    for pixel in np.ndindex(shape_rc):
        i = ray_at[pixel]
        row, col = pixel
        geometric = 0.017 * 0.74 * rays[i, 2]
        base = 0.1 + 0.2 * row + 0.1 * col + 0.0001 * (waves - 400)
        expected = geometric * base
        np.testing.assert_allclose(
            shared_area[pixel][i], expected, rtol=4 * float(np.finfo(np.float32).eps)
        )
        np.testing.assert_array_equal(paired_area[pixel][0], shared_area[pixel][i])
        assert (
            np.count_nonzero(shared_area[pixel]) == len(waves) and not paired_area[pixel][1].any()
        )
        np.testing.assert_allclose(shared_time_area[pixel][0], expected)
        np.testing.assert_array_equal(shared_time_area[pixel][0], pixel_time_area[pixel][i])


def test_matrix_area_rejects_incompatible_axes_and_invalid_dark_samples():
    rear = np.array([[[[0.0, 0.0, -1.0]], [[0.0, 0.0, -1.0]]]], dtype=np.float64)
    times = np.ones((1, 2, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="matrix form"):
        area_at(CAMERA, rear.transpose((1, 0, 2, 3)), times)
    with pytest.raises(ValueError, match="float64"):
        area_at(CAMERA, rear, cast(Any, times.astype(np.float32)))
    times[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        area_at(CAMERA, rear, times)


@pytest.mark.parametrize("index", [(1, 0), (0, -1)])
def test_invalid_pixel_is_rejected_even_for_dark_rays(index):
    with pytest.raises(ValueError, match="outside the detector|nonnegative"):
        area_at(CAMERA, pixel=PixelAddress(FPA.detector_id, *index))


def test_epoch_is_utc_without_a_camera_calibration_date():
    np.testing.assert_array_equal(area_at(CAMERA, epoch=EPOCH + timedelta(days=1)), area_at(CAMERA))
    with pytest.raises(ValueError, match="UTC epoch"):
        area_at(CAMERA, epoch=EPOCH.replace(tzinfo=None))


def test_centered_camera_places_the_principal_point_at_the_array_midpoint():
    fpa = replace(FPA, shape_rc=(3, 4))
    camera = GenericCamera(
        CAMERA.entrance,
        FixedFilterOptics(CAMERA.instrument.filter, CAMERA.instrument.optical_psf),
        FocalPlaneArray.single(fpa),
    )
    np.testing.assert_array_equal(camera.fpa.placement().optical_axis_rc, (1.0, 1.5))
    projected = detector_projection(camera).pixels_to_directions(
        np.array([[1.0, 1.5]], dtype=np.float64), TIMES
    )
    assert projected.valid[0]
    np.testing.assert_array_equal(projected.directions_i, [[0, 0, 1]])
    with pytest.raises(ValueError, match="placed detector bounds"):
        FocalPlaneArray.single(fpa, optical_axis_rc=(np.inf, 0.0))


def test_external_psf_requires_spectral_coverage():
    with pytest.raises(ValueError, match="requires declared spectral coverage"):
        OpticalPSF(
            (1.0, 1.0), lambda *_: np.float64(0.5), spectral_coverage=SpectralCoverage(NM, None)
        )


def test_pointwise_psf_support_limits_filter_queries_without_defining_filter_response():
    supported = [550, 440, 450, 490, 510, 480, 550, 560]

    def transmission(*, pixel_rc, focal_xy_m, wavelength_nm):
        np.testing.assert_array_equal(wavelength_nm, supported)
        return np.where(wavelength_nm == 490, 0, wavelength_nm / 1000)

    def rectangle(epoch, low, high, xy, times, waves, dtype):
        np.testing.assert_array_equal(waves, supported)
        return dtype.type(0.5)

    filter_ = OpticalFilter(transmission)
    psf = OpticalPSF(
        (0.2, 0.2),
        rectangle,
        spectral_coverage=SpectralCoverage(NM, ((400, 490), (510, 600))),
    )
    camera = replace(
        CAMERA,
        instrument=replace(CAMERA.instrument, filter=filter_, optical_psf=psf),
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    waves = np.array(
        [550.0, 440.0, 450.0, 490.0, 510.0, 500.0, 480.0, 550.0, 560.0], dtype=np.float64
    )
    response = area_at(camera, rays, wavelengths=waves)
    fractions = np.array([0.55, 0.44, 0.45, 0, 0.51, 0, 0.48, 0.55, 0.56], dtype=np.float64)
    np.testing.assert_allclose(response[0, 0, 0], 0.017 * rays[0, 2] * 0.74 * 0.5 * fractions)
    assert not response[0, 1].any()


@pytest.mark.parametrize(
    "transmission",
    [
        np.float32(np.nan),
        np.float64(-0.1),
        np.float64(1.1),
        np.ones((2, 3), dtype=np.float64),
        np.array(0.5j),
    ],
)
def test_transmission_must_be_physical_and_broadcastable(transmission):
    camera = replace(
        CAMERA,
        instrument=replace(CAMERA.instrument, filter=OpticalFilter(lambda **_: transmission)),
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    with pytest.raises(ValueError):
        area_at(camera, rays)


@pytest.mark.parametrize("supplied_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("working_dtype", [np.float32, np.float64])
def test_transmission_broadcasts_numpy_scalars_in_the_working_dtype(supplied_dtype, working_dtype):
    camera = replace(
        CAMERA,
        instrument=replace(
            CAMERA.instrument, filter=OpticalFilter(lambda **_: supplied_dtype(0.5))
        ),
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    waves = np.array([450.0, 550.0], dtype=np.float64)

    result = area_at(camera, rays, wavelengths=waves, working_dtype=working_dtype)

    assert result.dtype == np.float64
    expected = 0.017 * 0.74 * 0.5 * rays[0, 2]
    np.testing.assert_allclose(result[0, 0, 0], [expected, expected], rtol=2e-7, atol=0)


@pytest.mark.parametrize("transmission", [1.0, 1, np.float16(1)])
def test_transmission_rejects_scalars_outside_its_dtype_contract(transmission):
    camera = replace(
        CAMERA,
        instrument=replace(
            CAMERA.instrument, filter=OpticalFilter(cast(Any, lambda **_: transmission))
        ),
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    with pytest.raises(ValueError, match="transmission must return.*float32 or float64"):
        area_at(camera, rays)


@pytest.mark.parametrize("as_array", [False, True])
def test_transmission_checks_range_before_narrowing_to_float32(as_array):
    above_one = np.nextafter(np.float64(1), np.float64(2))
    assert np.float32(above_one) == 1
    value = np.array([above_one], dtype=np.float64) if as_array else above_one
    camera = replace(
        CAMERA, instrument=replace(CAMERA.instrument, filter=OpticalFilter(lambda **_: value))
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    with pytest.raises(ValueError, match="transmission must be finite and between zero and one"):
        area_at(camera, rays, working_dtype=np.float32)


def test_filter_law_reports_a_wavelength_outside_its_characterisation():
    def transmission(*, pixel_rc, focal_xy_m, wavelength_nm):
        if np.any(wavelength_nm > 600):
            raise ValueError("filter characterisation ends at 600 nm")
        return wavelength_nm.dtype.type(0.5)

    camera = replace(
        CAMERA, instrument=replace(CAMERA.instrument, filter=OpticalFilter(transmission))
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    with pytest.raises(ValueError, match="filter characterisation"):
        area_at(camera, rays, wavelengths=np.array([610.0], dtype=np.float64))


def test_point_api_rejects_malformed_coordinates():
    time, waves = np.array([2.0], dtype=np.float64), np.array([410.0], dtype=np.float64)
    ray = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    for direction, wavelength, message in (
        (ray.astype(np.float16), waves, "float32 or float64"),
        (ray, waves.astype(np.int64), "float32 or float64"),
        (ray[:, :2], waves, "paired"),
        (ray * 2, waves, "unit vectors"),
        (ray.astype(np.float32) * 1.01, waves, "unit vectors"),
        (ray, np.array([np.nan], dtype=np.float64), "positive vacuum wavelengths"),
    ):
        with pytest.raises(ValueError, match=message):
            area_at(CAMERA, cast(Any, direction), time, wavelength)


def test_pointwise_area_can_exceed_the_range_of_the_optical_factor_dtype():
    large = replace(CAMERA, entrance=replace(CAMERA.entrance, pupil_area_m2=1e40))
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    result = area_at(
        large, rays, pixel=PixelAddress(FPA.detector_id, 0, 0), working_dtype=np.float32
    )
    assert result[0, 0] == pytest.approx(1e40 * 0.74 * float(np.float32(0.65)) * rays[0, 2])


def test_float32_wavelengths_do_not_extend_tabulated_support():
    curve = SpectralCurve(
        np.array([500.000003, 600], dtype=np.float64), np.ones(2, dtype=np.float64)
    )
    camera = replace(
        CAMERA,
        entrance=replace(CAMERA.entrance, transmission=curve),
        fpa=FocalPlaneArray.single(
            replace(FPA, quantum_efficiency=curve), optical_axis_rc=(0.25, -0.5 / 1.2)
        ),
    )
    rays = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    waves = np.array([500, 501], dtype=np.float32)
    result = area_at(camera, rays, wavelengths=waves, pixel=PixelAddress(FPA.detector_id, 0, 0))
    np.testing.assert_allclose(result[0], [0, 0.017 * 0.65 * rays[0, 2]], atol=0)


def test_each_spectral_factor_keeps_its_absolute_scale_and_independent_support():
    objective = EntranceOptics(
        0.9,
        0.017,
        SpectralCurve(
            np.array([450.0, 650.0], dtype=np.float64), np.array([0.4, 0.8], dtype=np.float64)
        ),
    )
    filter_ = OpticalFilter(
        SpectralCurve(
            np.array([450.0, 550.0, 700.0], dtype=np.float64),
            np.array([0.0, 0.9, 0.3], dtype=np.float64),
        )
    )
    fpa = replace(
        FPA,
        quantum_efficiency=SpectralCurve(
            np.array([500.0, 600.0], dtype=np.float64), np.array([0.2, 0.8], dtype=np.float64)
        ),
    )
    camera = replace(
        CAMERA,
        entrance=objective,
        instrument=replace(CAMERA.instrument, filter=filter_),
        fpa=FocalPlaneArray.single(fpa, optical_axis_rc=(0.25, -0.5 / 1.2)),
    )
    ray = rays_at_xy(np.array([[0.5, -0.25]], dtype=np.float64))
    wavelengths = np.array([600.0, 500.0, 550.0], dtype=np.float64)
    expected = (
        0.017
        * ray[0, 2]
        * np.array([0.7, 0.5, 0.6], dtype=np.float64)
        * np.array([0.7, 0.45, 0.9], dtype=np.float64)
        * [0.8, 0.2, 0.5]
    )
    np.testing.assert_allclose(area_at(camera, ray, TIMES, wavelengths)[0, 0, 0], expected)
    assert not area_at(camera, ray, wavelengths=np.array([499.0], dtype=np.float64)).any()


def test_default_active_rectangle_fills_the_pixel_pitch():
    fpa = Detector("detector", FPA.shape_rc, FPA.pitch_xy_m, 0.74)
    assert fpa.active_size_xy_m == fpa.pitch_xy_m
    camera = replace(CAMERA, fpa=FocalPlaneArray.single(fpa, optical_axis_rc=(0.25, -0.5 / 1.2)))
    ray = rays_at_xy(
        np.array([[1.05, -0.25]], dtype=np.float64)
    )  # In the gap of the narrower rectangles.
    assert not area_at(CAMERA, ray).any()
    np.testing.assert_allclose(
        area_at(camera, ray)[0, :, 0, 0], [0.017 * ray[0, 2] * 0.65 * 0.74, 0]
    )


def test_gaussian_point_in_gap_lights_both_active_rectangles_without_renormalisation():

    psf = GaussianPSF((0.2, 0.1), 2.0)
    camera = replace(CAMERA, instrument=replace(CAMERA.instrument, optical_psf=psf))
    rays = rays_at_xy(np.array([[1.1, -0.25], [0.5, -0.25], [3.0, -0.25]], dtype=np.float64))
    area = area_at(camera, rays, np.full(3, 2.0, dtype=np.float64))
    mass_y = erf(2 / sqrt(2))
    mass_edge = 0.5 * (erf(2 / sqrt(2)) - erf(1 / sqrt(2)))
    measured = area[0, :, :, 0] / (rays[:, 2] * 0.017 * 0.65 * 0.74)
    np.testing.assert_allclose(
        measured, [[mass_y * mass_edge, mass_y**2, 0.0], [mass_y * mass_edge, 0.0, 0.0]]
    )


@pytest.mark.parametrize(("dtype", "tail"), [(np.float32, 8), (np.float64, 38)])
def test_gaussian_batch_preserves_small_masses_in_both_tails(dtype, tail):
    psf = GaussianPSF((1, 1), tail + 1)
    low, high = np.array([0, -1], dtype=dtype), np.array([0.25, 1], dtype=dtype)
    centres = np.array([[-tail, 0], [tail + 0.25, 0], [tail + 2, 0]], dtype=dtype)
    mass = gaussian_pixel_fraction(psf, low, high, centres)
    x_mass = dtype(0.5 * (erfc(tail / sqrt(2)) - erfc((tail + 0.25) / sqrt(2))))
    expected = x_mass * dtype(erf(1 / sqrt(2)))

    assert mass.dtype == dtype and mass.shape == (3, 1)
    assert expected > 0
    np.testing.assert_allclose(mass[:, 0], [expected, expected, 0], rtol=1e-6, atol=0)
    np.testing.assert_allclose(
        gaussian_pixel_fraction(psf, low, high, centres[:1]), mass[:1], rtol=1e-6, atol=0
    )


def test_external_optical_psf_owns_chromatic_rectangle_fraction():
    def rectangle(epoch, low, high, xy, times, waves, dtype):
        assert epoch == EPOCH
        assert not any(item.flags.writeable for item in (low, high, xy, times, waves))
        np.testing.assert_allclose(low, [0.1, -0.55])
        np.testing.assert_allclose(high, [0.9, 0.05])
        np.testing.assert_allclose(xy, [[0.95, -0.25]])
        return np.array([0.1, 0.4], dtype=dtype)

    psf = OpticalPSF((0.2, 0.2), rectangle, spectral_coverage=FULL)
    camera = replace(
        CAMERA,
        fpa=FocalPlaneArray.single(
            replace(FPA, shape_rc=(1, 1)), optical_axis_rc=(0.25, -0.5 / 1.2)
        ),
        instrument=replace(CAMERA.instrument, optical_psf=psf),
    )
    rays = rays_at_xy(np.array([[0.95, -0.25], [2.0, -0.25]], dtype=np.float64))
    area = area_at(
        camera, rays, np.full(2, 2.0, dtype=np.float64), np.array([430.0, 570.0], dtype=np.float64)
    )[0, 0]
    np.testing.assert_allclose(
        area,
        [[*(0.017 * 0.65 * 0.74 * rays[0, 2] * np.array([0.1, 0.4], dtype=np.float64))], [0, 0]],
    )
    bad = replace(
        camera,
        instrument=replace(
            camera.instrument, optical_psf=replace(psf, pixel_fraction=lambda *_: np.float64(1.1))
        ),
    )
    with pytest.raises(ValueError, match="PSF pixel fraction"):
        area_at(bad, rays[:1])


@pytest.mark.parametrize("bad_fraction", [-0.1, 1.1])
def test_components_reject_curves_outside_their_physical_range(bad_fraction):
    curve = SpectralCurve(
        np.array([400.0, 500.0], dtype=np.float64), np.array([0.2, bad_fraction], dtype=np.float64)
    )
    with pytest.raises(ValueError, match="objective transmission"):
        replace(CAMERA.entrance, transmission=curve)
    with pytest.raises(ValueError, match="filter transmission"):
        OpticalFilter(curve)
    with pytest.raises(ValueError, match="quantum efficiency"):
        replace(FPA, quantum_efficiency=curve)


def test_invalid_component_ranges_are_rejected():
    with pytest.raises(ValueError, match="entrance pupil"):
        EntranceOptics(0.9, np.inf, 1.0)
    with pytest.raises(ValueError, match="objective transmission"):
        EntranceOptics(0.9, 0.017, -1.0)
    with pytest.raises(ValueError, match="shape"):
        replace(FPA, shape_rc=(0, 1))
    with pytest.raises(ValueError, match="pitches"):
        replace(FPA, active_size_xy_m=(3.0, 1.0))
    with pytest.raises(ValueError, match="quantum efficiency"):
        replace(FPA, quantum_efficiency=1.1)
    with pytest.raises(ValueError, match="filter transmission"):
        OpticalFilter(np.nan)
    with pytest.raises(ValueError, match="Gaussian widths"):
        GaussianPSF((0.2, 0.1), 0.0)
    with pytest.raises(ValueError, match="support half-widths"):
        OpticalPSF((0.2, np.inf), lambda *_: np.float64(0), spectral_coverage=FULL)
