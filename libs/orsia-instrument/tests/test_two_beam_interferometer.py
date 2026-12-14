"""Verify complementary output routing and photon integration on a single FPA."""

from dataclasses import replace
from datetime import UTC, datetime
from math import pi

import numpy as np
import pytest
from instrument_acquisition_support import nominal_charge, uniform_plan
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FocalPlaneArray,
    GaussianPSF,
    GenericCamera,
    InterferometerOutputPort,
    OPDStrip,
    PixelAddress,
    StripOPD,
    TwoBeamInterferometer,
    optical_response,
)

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
ENTRANCE = EntranceOptics(0.1, 0.04, 0.8)
TRANSMISSION = SpectralCurve(
    np.array([700, 800, 1200], dtype=np.float64),
    np.array([0.4, 0.6, 0.6], dtype=np.float64),
)
PLUS = InterferometerOutputPort(row_bounds=(0, 1), column_bounds=(0, 2), optical_axis_rc=(0, 0.5))
MINUS = replace(PLUS, column_bounds=(3, 5), optical_axis_rc=(0, 3.5))
FPA = Detector("single", (1, 5), (0.001, 0.001), 0.5)


def test_reversing_one_output_port_reverses_only_its_native_columns():
    instrument = TwoBeamInterferometer(
        opd_m=StripOPD((OPDStrip((-0.001, 0), 0), OPDStrip((0, 0.001), -4e-7))),
        plus_port=PLUS,
        minus_port=MINUS,
        visibility=0.9,
        transmission=TRANSMISSION,
    )
    reversed_minus = replace(MINUS, magnification_xy=(-1, 1))
    flipped = replace(instrument, minus_port=reversed_minus)
    rays = np.array([[-0.005, 0, 1], [0.005, 0, 1], [0.02, 0, 1], [0, 0, -1]], dtype=np.float64)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    waves = np.array([1000, 650, 800], dtype=np.float64)

    def response(model):
        return optical_response(
            GenericCamera(ENTRANCE, model, FocalPlaneArray.single(FPA)),
            directions_i=rays,
            times_s=np.zeros(len(rays), dtype=np.float64),
            wavelength_nm=waves,
            epoch=EPOCH,
        )

    normal, mirrored = response(instrument), response(flipped)
    assert normal.shape == (1, 5, 4, 3)
    assert not normal[:, 2].any()  # Unassigned column.
    assert not normal[:, :, 2:].any()
    assert not normal[..., 1].any()  # Outside the pair transmission table.
    np.testing.assert_array_equal(normal[:, :3], mirrored[:, :3])
    np.testing.assert_array_equal(normal[:, 3:], mirrored[:, 3:][:, ::-1])
    for i, path in enumerate((0, -4e-7)):
        admitted = waves[[0, 2]]
        base = rays[i, 2] * 0.04 * 0.8 * 0.6 * 0.5
        modulation = 0.9 * np.cos(2 * pi * path * 1e9 / admitted)
        np.testing.assert_allclose(normal[0, i, i, [0, 2]], base * (1 + modulation) / 2)
        np.testing.assert_allclose(normal[0, i + 3, i, [0, 2]], base * (1 - modulation) / 2)
    with pytest.raises(ValueError, match="outside"):
        response(replace(instrument, minus_port=replace(MINUS, column_bounds=(3, 6))))


def test_asymmetric_output_blur_uses_the_common_ray_opd_before_routing():
    psf = GaussianPSF((0.0006, 0.0006), 4)
    instrument = TwoBeamInterferometer(
        opd_m=StripOPD((OPDStrip((-0.001, 0), 0), OPDStrip((0, 0.001), 4e-7))),
        plus_port=replace(PLUS, optical_psf=psf),
        minus_port=MINUS,
        visibility=1.0,
    )
    rays = np.array([[-0.005, 0, 1], [0.005, 0, 1]], dtype=np.float64)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    times = np.zeros(2, dtype=np.float64)
    waves = np.array([800], dtype=np.float64)
    fractions = np.stack(
        [
            instrument.transmittance(
                ENTRANCE,
                FocalPlaneArray.single(FPA).placement(),
                (0, col),
                rays,
                times,
                waves,
                epoch=EPOCH,
                working_dtype=np.float64,
            )[:, 0]
            for col in range(5)
        ]
    )
    y_mass = ndtr(0.0005 / 0.0006) - ndtr(-0.0005 / 0.0006)
    x_edges = np.array([-0.0005, 0.0005, 0.0015], dtype=np.float64)
    # The + port is fully bright for the zero-OPD ray and dark for the half-wave ray.
    np.testing.assert_allclose(fractions[:2, 0], 0.8 * np.diff(ndtr(x_edges / 0.0006)) * y_mass)
    np.testing.assert_array_equal(fractions[2:, 0], 0)
    np.testing.assert_array_equal(fractions[:4, 1], 0)
    assert fractions[4, 1] == pytest.approx(0.8)
    assert (fractions.sum(axis=0) <= 0.8).all()


def test_uncollected_output_and_inactive_area_are_not_redistributed():
    instrument = TwoBeamInterferometer(opd_m=100.0, minus_port=MINUS, visibility=0)
    detector = Detector("gap", FPA.shape_rc, FPA.pitch_xy_m, 1, active_size_xy_m=(0.0008, 0.001))
    rays = np.array([[-0.005, 0, 1], [0, 0, 1]], dtype=np.float64)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    camera = GenericCamera(ENTRANCE, instrument, FocalPlaneArray.single(detector))
    response = optical_response(
        camera,
        directions_i=rays,
        times_s=np.zeros(2, dtype=np.float64),
        wavelength_nm=np.array([1e-10, 1000], dtype=np.float64),
        epoch=EPOCH,
    )
    np.testing.assert_allclose(response[0, 3, 0, :], 0.5 * 0.8 * 0.04 * rays[0, 2])
    np.testing.assert_array_equal(response[0, [0, 1, 2, 4]], 0)
    np.testing.assert_array_equal(response[..., 1, :], 0)
    assert _support(instrument, (0, 3)).spectral_knots_nm is None
    assert _support(instrument, (0, 0)).field_windows == ()


def _support(instrument, pixel, dtype=np.float64):
    return instrument.optical_support(
        ENTRANCE,
        FocalPlaneArray.single(FPA).placement(),
        pixel,
        exposure=TimeInterval(EPOCH, 0.0, 1.0),
        working_dtype=dtype,
    )


def test_support_splits_a_pixel_across_opd_edges_and_uses_final_bands():
    instrument = TwoBeamInterferometer(
        opd_m=StripOPD((OPDStrip((-0.0004, 0), 0), OPDStrip((0, 0.0004), -1e-5))),
        plus_port=replace(PLUS, optical_axis_rc=(0, 0)),
    )
    support = _support(instrument, (0, 0))
    assert [window.x_bounds_m for window in support.field_windows] == [(-0.0004, 0), (0, 0.0004)]
    assert _support(instrument, (0, 1)).field_windows == ()
    assert support.spectral_bands_nm is None
    knots_at = support.spectral_knots_nm
    assert knots_at is not None
    bands = ((820.0, 1000.0), (1000.0, 1070.0), (1090.0, 1120.0))
    candidates = 40_000 / np.arange(49, 34, -1, dtype=np.float64)
    expected = [w for w in candidates if any(lo < w < hi for lo, hi in bands)]
    for slope, selected in ((-0.001, []), (0.0, expected), (0.006, []), (0.001, expected)):
        ray = np.array([slope, 0, 1], dtype=np.float64)
        ray /= np.linalg.norm(ray)
        np.testing.assert_allclose(knots_at(ray, EPOCH, 0.0, bands), selected, rtol=1e-14)


def test_spectral_calibration_prepares_both_tables_without_mutating_them():
    obj = SpectralCurve(np.array([760, 1050], dtype=np.float64), np.ones(2, dtype=np.float64))
    instrument = TwoBeamInterferometer(opd_m=0, plus_port=PLUS, transmission=TRANSMISSION)
    entrance = replace(ENTRANCE, transmission=obj)
    prepared_entrance, prepared, knots = instrument.spectral_calibration(
        entrance, working_dtype=np.float32
    )
    assert isinstance(prepared_entrance.transmission, SpectralCurve)
    assert isinstance(prepared.transmission, SpectralCurve)
    assert knots[0] is prepared_entrance.transmission.wavelength_nm
    assert knots[1] is prepared.transmission.wavelength_nm
    assert all(k.dtype == np.float32 for k in knots)
    assert obj.wavelength_nm.dtype == TRANSMISSION.wavelength_nm.dtype == np.float64
    assert prepared.plus_port is instrument.plus_port and prepared.minus_port is None


def test_float32_support_merges_coincident_strip_and_blur_transitions():
    output = replace(
        PLUS,
        column_bounds=(0, 1),
        optical_axis_rc=(0, 0),
        optical_psf=GaussianPSF((0.001, 0.001), 4),
    )
    edge = 0.0005000000000000004
    law = StripOPD(
        (
            OPDStrip((-0.0015, -edge), 0),
            OPDStrip((-edge, edge), 4e-7),
            OPDStrip((edge, 0.0015), 8e-7),
        )
    )
    instrument = TwoBeamInterferometer(opd_m=law, plus_port=output)
    windows = _support(instrument, (0, 0), np.float32).field_windows
    x_bounds = sorted({window.x_bounds_m for window in windows})
    assert x_bounds == [strip.x_bounds_m for strip in law.strips]
    for window in windows:
        distance = np.float32(window.distance_m)
        for lo, hi in (window.x_bounds_m, window.y_bounds_m):
            assert np.float32(lo) / distance < np.float32(hi) / distance


def test_high_opd_charge_matches_wavenumber_integral_in_one_native_image():
    opd_m, visibility = 1.8e-3, 0.93
    plus = replace(PLUS, column_bounds=(0, 1), optical_axis_rc=(0, 0))
    minus = replace(MINUS, column_bounds=(2, 3), optical_axis_rc=(0, 2))
    instrument = TwoBeamInterferometer(
        opd_m=opd_m,
        plus_port=plus,
        minus_port=minus,
        visibility=visibility,
        transmission=TRANSMISSION,
    )
    qe = SpectralCurve(np.array([998, 1002], dtype=np.float64), np.full(2, 0.5, dtype=np.float64))
    spectrum = (
        (np.array([997, 999], dtype=np.float64), np.ones((1, 2), dtype=np.float64)),
        (np.array([999, 1001], dtype=np.float64), np.zeros((1, 2), dtype=np.float64)),
        (np.array([1001, 1003], dtype=np.float64), np.full((1, 2), 0.25, dtype=np.float64)),
    )

    # In z = 1000 / wavelength_nm, lambda_nm d(lambda_nm) = -10**6 / z**3 dz.
    # QUADPACK's cosine-weighted rule uses no optical wavelength knots.
    mean = fringe = 0.0
    for lo, hi, radiance in ((998.0, 999.0, 1.0), (1001.0, 1002.0, 0.25)):
        mean += radiance * (hi**2 - lo**2) / 2
        weighted, _ = quad(
            lambda z: 1e6 / z**3,
            1000 / hi,
            1000 / lo,
            weight="cos",
            wvar=2 * pi * opd_m * 1e6,
            epsabs=1e-9,
        )
        fringe += radiance * weighted
    nodes, weights = leggauss(8)
    projected_solid_angle = 1e-4 * sum(
        a * b / (1 + (0.01 * x) ** 2 + (0.01 * y) ** 2) ** 2
        for x, a in zip(nodes, weights, strict=True)
        for y, b in zip(nodes, weights, strict=True)
    )
    scale = (
        projected_solid_angle * 2 * 0.04 * 0.8 * 0.5 * 0.6 * 1e-9 / (PLANCK_J_S * LIGHT_SPEED_M_S)
    )
    assert abs(visibility * fringe / mean) > 1e-5  # A flat half-split cannot pass.
    detector = Detector("both", (1, 3), (0.002, 0.002), qe)
    camera = GenericCamera(ENTRANCE, instrument, FocalPlaneArray.single(detector))
    charge = nominal_charge(
        camera,
        spectrum,
        uniform_plan(camera.fpa.placement().detector, epoch=EPOCH, first_start_s=1, duration_s=2),
    ).electrons.reshape(camera.fpa.placement().detector.shape_rc)
    np.testing.assert_allclose(
        charge,
        [[scale * (mean + visibility * fringe) / 2, 0, scale * (mean - visibility * fringe) / 2]],
        rtol=1e-8,
        atol=0,
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"opd_m": 1e308}, "opd_m"),
        ({"visibility": np.nan}, "visibility"),
        ({"transmission": 1.01}, "port-pair transmission"),
        ({"plus_port": None}, "at least one"),
        ({"minus_port": PLUS}, "must not overlap"),
    ],
)
def test_invalid_characterisation_is_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        replace(TwoBeamInterferometer(opd_m=0, plus_port=PLUS), **changes)


def test_opd_law_rejects_empty_discontinuous_and_invalid_strips():
    with pytest.raises(ValueError, match="nonempty"):
        StripOPD(())
    with pytest.raises(ValueError, match="contiguous"):
        StripOPD((OPDStrip((0, 1), 0), OPDStrip((2, 3), 0)))
    with pytest.raises(ValueError, match="strictly increasing"):
        OPDStrip((1, 1), 0)
    with pytest.raises(ValueError, match="finite in nm"):
        OPDStrip((0, 1), 1e308)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"column_bounds": (0, 0)}, "nonempty region"),
        ({"optical_axis_rc": (np.inf, 0)}, "axis coordinates"),
        ({"magnification_xy": (1, 0)}, "magnifications"),
    ],
)
def test_invalid_output_port_is_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        replace(PLUS, **changes)


def test_unresolved_or_unbounded_fringes_fail_explicitly():
    instrument = TwoBeamInterferometer(opd_m=100.0, plus_port=PLUS)
    ray = np.array([-0.005, 0, 1], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    for dtype, match in ((np.float32, "working_dtype"), (np.float64, "candidate knots")):
        knots_at = _support(instrument, (0, 0), dtype).spectral_knots_nm
        assert knots_at is not None
        with pytest.raises(ValueError, match=match):
            knots_at(ray, EPOCH, 0.0, ((900, 1100),))
    with pytest.raises(ValueError, match="float64"):
        optical_response(
            GenericCamera(ENTRANCE, instrument, FocalPlaneArray.single(FPA)),
            pixel=PixelAddress(FPA.detector_id, 0, 0),
            directions_i=ray[None, :],
            times_s=np.zeros(1, dtype=np.float64),
            wavelength_nm=np.array([1e-10], dtype=np.float64),
            epoch=EPOCH,
        )
