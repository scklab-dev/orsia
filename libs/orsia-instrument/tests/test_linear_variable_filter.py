from dataclasses import replace
from datetime import UTC, datetime
from math import erf, exp, pi, sqrt

import numpy as np
import pytest
from instrument_acquisition_support import nominal_charge, uniform_plan
from scipy.integrate import dblquad, quad

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralCoverage
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FixedFilterImager,
    FocalPlaneArray,
    GaussianPSF,
    GenericCamera,
    IdealPointImage,
    LinearVariableFilter,
    LinearVariableFilterImager,
    OpticalFilter,
    OpticalPSF,
    PixelAddress,
    optical_response,
)

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
ENTRANCE = EntranceOptics(0.1, 0.04, 0.8)
FPA = Detector("lvf", (1, 1), (0.002, 0.002), 0.5, active_size_xy_m=(0.001, 0.001))


def curve(waves, values):
    return SpectralCurve(np.array(waves, dtype=np.float64), np.array(values, dtype=np.float64))


REFERENCE = curve([495, 500, 505], [0, 0.8, 0])
LVF = LinearVariableFilter(reference_transmission=REFERENCE, axis="x", gradient_nm_per_m=2e4)


def rays_through(xy, dtype=np.float64):
    rays = np.array([(x, y, ENTRANCE.focal_length_m) for x, y in xy], dtype=dtype)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def response(camera, rays, waves, **kwargs):
    return optical_response(
        camera,
        epoch=EPOCH,
        directions_i=rays,
        times_s=np.zeros(len(rays), dtype=np.float64),
        wavelength_nm=waves,
        **kwargs,
    )


def support(imager, entrance=ENTRANCE):
    return imager.optical_support(
        entrance,
        FocalPlaneArray.single(FPA).placement(),
        (0, 0),
        exposure=TimeInterval(EPOCH, 0.0, 1.0),
        working_dtype=np.float64,
    )


def test_zero_gradient_matches_uniform_filter_and_working_calibration():
    fpa = replace(FPA, shape_rc=(1, 2))
    psf = GaussianPSF((0.0003, 0.0002), 2.0)
    uniform = FixedFilterImager(OpticalFilter(REFERENCE), psf)
    uniform_camera = GenericCamera(ENTRANCE, uniform, FocalPlaneArray.single(fpa))
    lvf = LinearVariableFilterImager(replace(LVF, gradient_nm_per_m=0), psf)
    lvf_camera = GenericCamera(ENTRANCE, lvf, FocalPlaneArray.single(fpa))
    rays = rays_through([(-0.001, 0), (-0.0005, 0), (0, 0), (0.001, 0.001)], np.float32)
    waves = np.array([510, 503, 498, 490, 500], dtype=np.float64)
    actual = response(lvf_camera, rays, waves, working_dtype=np.float32)
    expected = response(uniform_camera, rays, waves, working_dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)
    assert support(lvf) == support(uniform)
    _, prepared, (knots,) = lvf.spectral_calibration(ENTRANCE, working_dtype=np.float32)
    assert knots.dtype == np.float32
    assert isinstance(prepared.filter, LinearVariableFilter)
    assert prepared.filter.reference_transmission.wavelength_nm is knots
    assert REFERENCE.wavelength_nm.dtype == np.float64


def test_ideal_image_shifts_along_rows_with_negative_gradient_and_leaves_gaps_dark():
    lvf = replace(LVF, axis="y", gradient_nm_per_m=-2e4, reference_position_m=0.00025)
    imager = LinearVariableFilterImager(lvf, IdealPointImage())
    entrance = replace(ENTRANCE, transmission=curve([485, 515], [0.8, 0.8]))
    rays = rays_through([(0, 0.00025), (0.0001, -0.00025), (0, 0.00075)], np.float32)
    waves = np.array([510, 518, 500], dtype=np.float64)
    response_fraction = response(
        GenericCamera(entrance, imager, FocalPlaneArray.single(FPA)),
        rays,
        waves,
        pixel=PixelAddress(FPA.detector_id, *(0, 0)),
    )
    response_fraction /= 0.04 * 0.8 * 0.5 * rays[:, 2, None].astype(np.float64)
    np.testing.assert_allclose(response_fraction, [[0, 0, 0.8], [0.8, 0, 0], [0, 0, 0]], atol=2e-7)
    optical = support(imager, entrance)
    bands = optical.spectral_bands_nm
    assert callable(bands)
    np.testing.assert_allclose(bands(rays[1], EPOCH, 0.0), ((505.0, 515.0),))
    assert optical.spectral_knots_nm is not None
    np.testing.assert_allclose(
        optical.spectral_knots_nm(rays[1], EPOCH, 0.0, ((505.0, 515.0),)), [505, 510, 515]
    )
    assert bands(-rays[1], EPOCH, 0.0) == ()


@pytest.mark.parametrize(("axis", "sign"), [("x", 1), ("y", -1)])
def test_gaussian_lvf_matches_independent_spatial_integral_at_pixel_edge(axis, sign):
    lvf = replace(LVF, axis=axis, gradient_nm_per_m=sign * 2e4)
    psf = GaussianPSF((0.00025, 0.00025), 2.0)
    imager = LinearVariableFilterImager(lvf, psf)
    camera = GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(FPA))
    centres = np.array([0, 0.00045, 0.00075, -0.001], dtype=np.float64)
    rays = rays_through([(c, 0) if axis == "x" else (0, c) for c in centres])
    waves = np.array([520, 500, 498, 513, 490, 499.999999], dtype=np.float64)
    actual = response(camera, rays, waves, pixel=PixelAddress(FPA.detector_id, *(0, 0)))
    actual /= 0.04 * 0.8 * 0.5 * rays[:, 2, None]

    def reference(centre, wavelength):
        # Integrate the local spectrum directly in units of sigma, splitting only at the
        # triangle's endpoints and peak. The orthogonal retained interval is [-2, 2].
        lo, hi = max(-2.0, (-0.0005 - centre) / 0.00025), min(2.0, (0.0005 - centre) / 0.00025)
        if lo >= hi:
            return 0.0
        points = [(wavelength - w - sign * 2e4 * centre) / (sign * 5) for w in (495, 500, 505)]

        def density(z):
            local = wavelength - sign * 2e4 * (centre + z * 0.00025)
            return exp(-(z**2) / 2) * 0.8 * max(0.0, 1 - abs(local - 500) / 5) / sqrt(2 * pi)

        mass, _ = quad(density, lo, hi, points=points, epsabs=1e-13, epsrel=1e-13)
        return erf(sqrt(2)) * mass

    expected = np.array([[reference(c, w) for w in waves] for c in centres], dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-15)
    # The off-axis spot contributes at 500 nm even though its nominal centre transmits zero.
    assert actual[1, 1] > 0
    optical = support(imager)
    assert optical.spectral_knots_nm is not None
    np.testing.assert_allclose(
        optical.spectral_knots_nm(rays[2], EPOCH, 0.0, ((485.0, 515.0),)),
        [500, 505, 510, 515] if sign > 0 else [485, 490, 495, 500],
    )
    bands = optical.spectral_bands_nm
    assert callable(bands)
    assert bands(rays[3], EPOCH, 0.0) == ()


def test_exposure_resolves_a_narrow_passband_over_the_full_pixel_gradient():
    width_nm = 0.002
    narrow = curve([500 - width_nm, 500, 500 + width_nm], [0, 0.8, 0])
    lvf = replace(LVF, reference_transmission=narrow, reference_position_m=0.0003)
    camera = GenericCamera(
        ENTRANCE,
        LinearVariableFilterImager(lvf, IdealPointImage()),
        FocalPlaneArray.single(FPA),
    )
    spectrum = ((np.array([400, 800], dtype=np.float64), np.ones((1, 2), dtype=np.float64)),)

    def integrand(v, u):
        # The first spectral moment of the shifted triangle is its area times its centre.
        centre_nm = 500 + 2e4 * (ENTRANCE.focal_length_m * u - 0.0003)
        return (0.8 * width_nm * centre_nm) / (1 + u * u + v * v) ** 2

    integral, _ = dblquad(integrand, -0.005, 0.005, -0.005, 0.005, epsabs=1e-15)
    expected = 2 * 0.04 * 0.8 * 0.5 * integral * 1e-9 / (PLANCK_J_S * LIGHT_SPEED_M_S)
    charge = nominal_charge(
        camera,
        spectrum,
        uniform_plan(camera.fpa.placement().detector, epoch=EPOCH, first_start_s=1, duration_s=2),
    ).electrons.reshape(camera.fpa.placement().detector.shape_rc)
    assert charge[0, 0] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"axis": "z"}, "axis"),
        ({"gradient_nm_per_m": np.inf}, "finite"),
        ({"reference_position_m": np.nan}, "finite"),
        ({"reference_transmission": curve([400, 500], [1.1, 0])}, "fractions"),
    ],
)
def test_invalid_lvf_calibration_is_rejected(changes, error):
    with pytest.raises(ValueError, match=error):
        replace(LVF, **changes)


def test_lvf_requires_a_tabulated_profile():
    with pytest.raises(TypeError, match="SpectralCurve"):
        replace(LVF, reference_transmission=0.7)  # type: ignore[bad-argument-type]


def test_mount_rejects_nonpositive_shifted_wavelengths():
    lvf = replace(LVF, gradient_nm_per_m=2e6)
    with pytest.raises(ValueError, match="shifted LVF knots"):
        GenericCamera(
            ENTRANCE,
            LinearVariableFilterImager(lvf, IdealPointImage()),
            FocalPlaneArray.single(FPA),
        )


def test_mount_rejects_a_rectangle_only_psf_for_nonuniform_lvf():
    psf = OpticalPSF(
        (0.002, 0.002),
        lambda *_: np.float64(0.5),
        spectral_coverage=SpectralCoverage(SpectralCoordinate.WAVELENGTH_NM, ((490, 510),)),
    )
    imager = LinearVariableFilterImager(LVF, psf)
    with pytest.raises(ValueError, match="IdealPointImage or GaussianPSF"):
        GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(FPA))
