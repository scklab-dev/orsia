from dataclasses import replace
from datetime import UTC, datetime
from math import erf, sqrt

import numpy as np
import pytest
from instrument_acquisition_support import nominal_charge, uniform_plan
from scipy.integrate import dblquad

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FocalPlaneArray,
    GaussianPSF,
    GenericCamera,
    IdealPointImage,
    SlitSpectrometer,
    detector_projection,
    optical_response,
)

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
ENTRANCE = EntranceOptics(0.1, 0.04, 0.8)
FPA = Detector("slit-fpa", (3, 3), (0.001, 0.002), 0.5)
SLIT = SlitSpectrometer(
    slit_x_bounds_m=(-0.0015, 0.0015),
    slit_y_bounds_m=(-0.003, 0.003),
    reference_detector_rc=(1.0, 1.0),
    reference_wavelength_nm=500.0,
    magnification_xy=(1.0, -1.0),
    dispersion_m_per_nm=-1e-4,
    optical_psf=IdealPointImage(),
)


def rays_through(entrance, xy):
    rays = np.array([(x, y, entrance.focal_length_m) for x, y in xy], dtype=np.float64)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def support(instrument, entrance, fpa, pixel_rc):
    return instrument.optical_support(
        entrance,
        FocalPlaneArray.single(fpa).placement(),
        pixel_rc,
        exposure=TimeInterval(EPOCH, 0.0, 1.0),
        working_dtype=np.float64,
    )


def test_detector_projection_uses_dispersion_and_clips_to_the_slit():
    camera = GenericCamera(ENTRANCE, SLIT, FocalPlaneArray.single(FPA))
    detector = detector_projection(camera, wavelength_nm=510.0)
    # Signed dispersion moves x_s=0 to column 0, and m_y=-1 sends y_s=2 mm to row 0.
    # At column 1.5 the ray is on the slit edge; 1.75 is still on the FPA but outside the slit.
    pixels = np.array([[0, 1], [1, 1.5], [1, 1.75], [3, 0]], dtype=np.float64)
    times = np.zeros(len(pixels), dtype=np.float64)
    outgoing = detector.pixels_to_directions(pixels, times)
    np.testing.assert_array_equal(outgoing.valid, [True, True, False, False])
    rays = outgoing.directions_i
    np.testing.assert_allclose(rays[:2], rays_through(ENTRANCE, [(0.001, 0.002), (0.0015, 0)]))
    assert np.isnan(rays[2:]).all()
    sources = rays_through(ENTRANCE, [(0.001, 0.002), (0.0015, 0), (0.00175, 0), (0, 0.004)])
    recovered = detector.directions_to_pixels(sources, times)
    np.testing.assert_array_equal(recovered.valid, [True, True, False, False])
    np.testing.assert_allclose(recovered.pixels_rc[:2], pixels[:2], atol=1e-14)
    assert np.isnan(recovered.pixels_rc[2:]).all()
    at_reference = detector_projection(camera, wavelength_nm=500.0)
    shifted = at_reference.directions_to_pixels(sources[:1], times[:1])
    np.testing.assert_allclose(shifted.pixels_rc, [[0, 2]], atol=1e-14)
    off_detector = detector_projection(camera, wavelength_nm=600.0)
    assert not off_detector.pixels_to_directions(pixels, times).valid.any()


@pytest.mark.parametrize("wavelength_nm", [None, 0.0, -1.0, np.inf, np.nan])
def test_detector_projection_requires_positive_finite_wavelength(wavelength_nm):
    with pytest.raises(ValueError, match="finite positive wavelength_nm"):
        detector_projection(
            GenericCamera(ENTRANCE, SLIT, FocalPlaneArray.single(FPA)), wavelength_nm=wavelength_nm
        )


@pytest.mark.parametrize("sign", [1, -1])
def test_closed_slit_edge_round_trips_at_large_detector_reference(sign):
    slit = replace(
        SLIT,
        slit_x_bounds_m=(-3e-6, 3e-6),
        reference_detector_rc=(0, 1000),
        magnification_xy=(sign, 1),
    )
    fpa = replace(FPA, shape_rc=(1, 1002), pitch_xy_m=(1e-5, 1e-5), active_size_xy_m=(1e-5, 1e-5))
    projection = detector_projection(
        GenericCamera(ENTRANCE, slit, FocalPlaneArray.single(fpa)), wavelength_nm=500
    )
    directions = rays_through(ENTRANCE, [(-3e-6, 0), (3e-6, 0), (3.001e-6, 0)])
    times = np.zeros(3, dtype=np.float64)
    result = projection.directions_to_pixels(directions, times)
    np.testing.assert_array_equal(result.valid, [True, True, False])
    pixels = result.pixels_rc.copy()
    np.testing.assert_allclose(
        pixels[:2, 1], [1000 - sign * 0.3, 1000 + sign * 0.3], rtol=0, atol=0
    )
    back = projection.pixels_to_directions(pixels[:2], times[:2])
    assert back.valid.all()
    np.testing.assert_allclose(back.directions_i, directions[:2], rtol=0, atol=1e-16)
    pixels[:2, 1] = np.nextafter(pixels[:2, 1], [-sign * np.inf, sign * np.inf])
    assert not projection.pixels_to_directions(pixels[:2], times[:2]).valid.any()


def test_monochromatic_response_moves_across_columns_and_along_rows():
    camera = GenericCamera(ENTRANCE, SLIT, FocalPlaneArray.single(FPA))
    front = rays_through(ENTRANCE, [(-0.001, 0), (0.001, 0), (0.001, 0.002), (0.002, 0)])
    rays = np.vstack((front, -front[0], np.array([0, 1, 0], dtype=np.float64)))
    area = optical_response(
        camera,
        epoch=EPOCH,
        directions_i=rays,
        times_s=np.zeros(len(rays), dtype=np.float64),
        wavelength_nm=np.array([510, 500, 490], dtype=np.float32),
    )
    expected = np.zeros((3, 3, 6, 3), dtype=np.float64)
    for i, row, columns in ((0, 1, (None, 0, 1)), (1, 1, (1, 2, None)), (2, 0, (1, 2, None))):
        for k, col in enumerate(columns):
            if col is not None:
                expected[row, col, i, k] = 0.8 * 0.5 * 0.04 * rays[i, 2]
    np.testing.assert_allclose(area, expected, atol=0)

    optical = support(SLIT, ENTRANCE, FPA, (1, 1))
    (window,) = optical.field_windows
    assert window.x_bounds_m == SLIT.slit_x_bounds_m
    assert window.y_bounds_m == (-0.001, 0.001)
    bands = optical.spectral_bands_nm
    assert callable(bands)
    assert bands(rays[0], EPOCH, 0.0) == ((485.0, 495.0),)
    assert bands(rays[1], EPOCH, 0.0) == ((505.0, 515.0),)
    for ray in rays[2:]:
        assert bands(ray, EPOCH, 0.0) == ()


def test_ideal_image_on_shared_edge_or_in_a_detector_gap():
    instrument = replace(SLIT, reference_detector_rc=(0, 0.5))
    fpa = replace(FPA, shape_rc=(1, 2))
    kwargs = {
        "epoch": EPOCH,
        "directions_i": np.array([[0, 0, 1]], dtype=np.float64),
        "times_s": np.zeros(1, dtype=np.float64),
        "wavelength_nm": np.array([500], dtype=np.float64),
    }
    area = optical_response(
        GenericCamera(ENTRANCE, instrument, FocalPlaneArray.single(fpa)), **kwargs
    )
    np.testing.assert_allclose(area[0, :, 0, 0], [0.0, 0.8 * 0.5 * 0.04], atol=0)
    gapped = replace(fpa, active_size_xy_m=(0.0008, 0.002))
    assert not optical_response(
        GenericCamera(ENTRANCE, instrument, FocalPlaneArray.single(gapped)), **kwargs
    ).any()


def test_gaussian_mass_in_active_rectangles_includes_blur_but_not_lost_tails():
    instrument = replace(
        SLIT,
        reference_detector_rc=(0, 0.5),
        dispersion_m_per_nm=0.001,
        optical_psf=GaussianPSF((0.001, 0.001), 1),
    )
    fpa = replace(FPA, shape_rc=(1, 2), pitch_xy_m=(0.002, 0.002), active_size_xy_m=(0.001, 0.001))
    entrance = replace(ENTRANCE, transmission=1.0)
    rays = rays_through(entrance, [(0, 0)])
    times = np.zeros(1, dtype=np.float64)
    waves = np.array([500.0, 500.75, 502.51], dtype=np.float64)

    def mass(a, b):
        return (erf(b / sqrt(2)) - erf(a / sqrt(2))) / 2

    for col, shifted in ((0, 0), (1, mass(-0.25, 0.75))):
        actual = instrument.transmittance(
            entrance,
            FocalPlaneArray.single(fpa).placement(),
            (0, col),
            rays,
            times,
            waves,
            epoch=EPOCH,
            working_dtype=np.float32,
        )
        expected = np.array([[mass(0.5, 1), shifted, 0.0]], dtype=np.float64) * mass(-0.5, 0.5)
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, rtol=6e-8, atol=0)
    optical = support(instrument, entrance, fpa, (0, 1))
    assert optical.field_windows[0].y_bounds_m[0] == -0.0015
    assert optical.field_windows[-1].y_bounds_m[1] == 0.0015
    bands = optical.spectral_bands_nm
    assert callable(bands)
    assert bands(rays[0], EPOCH, 0.0) == ((499.5, 502.5),)


def test_geometric_support_intersects_the_transmission_domains_and_rejects_unreachable_rows():
    objective = SpectralCurve(np.array([490, 503], dtype=np.float64), np.ones(2, dtype=np.float64))
    entrance = replace(ENTRANCE, transmission=objective)
    internal = SpectralCurve(
        np.array([501, 506], dtype=np.float64), np.full(2, 0.25, dtype=np.float64)
    )
    instrument = replace(SLIT, reference_detector_rc=(0, 1), internal_transmission=internal)
    optical = support(instrument, entrance, FPA, (0, 1))
    bands = optical.spectral_bands_nm
    assert callable(bands)
    rays = rays_through(entrance, [(0.0005, 0), (0.001, 0)])
    assert bands(rays[0], EPOCH, 0.0) == ((501.0, 503.0),)
    assert bands(rays[1], EPOCH, 0.0) == ()
    assert support(instrument, entrance, FPA, (2, 1)).field_windows == ()
    actual = instrument.transmittance(
        entrance,
        FocalPlaneArray.single(FPA).placement(),
        (0, 1),
        rays[:1],
        np.zeros(1, dtype=np.float64),
        np.array([500.5, 502, 504], dtype=np.float64),
        epoch=EPOCH,
        working_dtype=np.float64,
    )
    np.testing.assert_array_equal(actual, [[0, 0.25, 0]])


def test_slit_exposure_against_ray_dependent_photon_integral():
    instrument = replace(
        SLIT,
        reference_detector_rc=(0, 0),
        slit_x_bounds_m=(-0.00025, 0.0004),
        dispersion_m_per_nm=1e-4,
    )
    # Two linear pieces, with the slope change near the middle of the dispersed band.
    objective = SpectralCurve(
        np.array([475, 499, 525], dtype=np.float64), np.array([0.5, 0.5, 0.76], dtype=np.float64)
    )
    entrance = replace(ENTRANCE, transmission=objective)
    camera = GenericCamera(
        entrance, instrument, FocalPlaneArray.single(replace(FPA, shape_rc=(1, 1)))
    )

    spectrum = ((np.array([400, 600], dtype=np.float64), np.ones((1, 2), dtype=np.float64)),)

    def primitive(w):
        # Integral of wavelength times (0.5 + 0.01 max(0, wavelength - 499)).
        dw = max(w - 499, 0)
        return w**2 / 4 + 0.01 * (499 * dw**2 / 2 + dw**3 / 3)

    def integrand(v, u):
        centre_nm = 500 - 1000 * u
        return (primitive(centre_nm + 5) - primitive(centre_nm - 5)) / (1 + u * u + v * v) ** 2

    integral, _ = dblquad(integrand, -0.0025, 0.004, -0.01, 0.01, epsabs=1e-11, epsrel=1e-11)
    expected = 2 * 0.04 * 0.5 * integral * 1e-9 / (PLANCK_J_S * LIGHT_SPEED_M_S)
    charge = nominal_charge(
        camera,
        spectrum,
        uniform_plan(camera.fpa.placement().detector, epoch=EPOCH, first_start_s=1, duration_s=2),
    ).electrons.reshape(camera.fpa.placement().detector.shape_rc)
    assert charge.dtype == np.float64
    assert charge[0, 0] == pytest.approx(expected, rel=3e-7)
    assert camera.entrance.transmission is objective
    assert objective.wavelength_nm.dtype == np.float64


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"reference_wavelength_nm": 0}, "reference wavelength"),
        ({"dispersion_m_per_nm": 0}, "dispersion"),
        ({"reference_detector_rc": (np.inf, 0)}, "detector reference"),
        ({"slit_x_bounds_m": (0, 0)}, "slit bounds"),
        ({"magnification_xy": (1, 0)}, "slit magnification"),
    ],
)
def test_rejects_invalid_geometry(changes, error):
    with pytest.raises(ValueError, match=error):
        replace(SLIT, **changes)


def test_rejects_unresolvable_mount():
    with pytest.raises(ValueError, match="active pixel bounds"):
        GenericCamera(
            ENTRANCE, replace(SLIT, reference_detector_rc=(0, 1e30)), FocalPlaneArray.single(FPA)
        )
