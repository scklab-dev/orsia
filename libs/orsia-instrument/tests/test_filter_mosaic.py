"""Check block filter registration, optical blur and per-pixel spectral integration."""

from datetime import UTC, datetime
from itertools import pairwise
from math import erf, sqrt

import numpy as np
import pytest
from instrument_acquisition_support import nominal_charge, uniform_plan
from scipy.integrate import dblquad

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.curves import SpectralCurve
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FilterMosaic,
    FixedFilterImager,
    FocalPlaneArray,
    GaussianPSF,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    optical_response,
)

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
ENTRANCE = EntranceOptics(0.2, 0.03, 0.75)
FPA = Detector("four pixels", (1, 4), (0.002, 0.002), 0.6)


def flat_filter(lo: float, hi: float, level: float) -> OpticalFilter:
    return OpticalFilter(
        SpectralCurve(np.array([lo, hi], dtype=np.float64), np.full(2, level, dtype=np.float64))
    )


def test_mosaic_maps_native_pixels_to_their_blocks_and_snapshots_the_grid():
    a, b, c, d = (OpticalFilter(t) for t in (0.25, 0.5, 0.75, 1.0))
    top = [a, b]
    source = [top, [c, d]]
    mosaic = FilterMosaic(source, pixels_per_block_rc=(2, 3))
    top.reverse()
    source.clear()
    assert mosaic.detector_shape_rc == (4, 6)
    assert mosaic.filter_at((0, 0)) is mosaic.filter_at((1, 2)) is a
    assert mosaic.filter_at((1, 3)) is b
    assert mosaic.filter_at((2, 2)) is c
    assert mosaic.filter_at((3, 5)) is d


@pytest.mark.parametrize("pixel_rc", [(-1, 0), (0, -1), (2, 0), (0, 3)])
def test_mosaic_rejects_pixels_outside_its_grid(pixel_rc):
    mosaic = FilterMosaic([[OpticalFilter(1.0)]], pixels_per_block_rc=(2, 3))
    with pytest.raises(ValueError, match="outside the filter mosaic"):
        mosaic.filter_at(pixel_rc)


@pytest.mark.parametrize(
    ("rows", "error", "message"),
    [
        ([], ValueError, "nonempty rectangular"),
        ([[]], ValueError, "nonempty rectangular"),
        ([[OpticalFilter(1.0)], []], ValueError, "nonempty rectangular"),
        ([[1.0]], TypeError, "one OpticalFilter per block"),
    ],
)
def test_mosaic_rejects_an_invalid_filter_grid(rows, error, message):
    with pytest.raises(error, match=message):
        FilterMosaic(rows, pixels_per_block_rc=(2, 3))


@pytest.mark.parametrize(
    ("pixels_per_block_rc", "error"),
    [((2,), ValueError), ((0, 2), ValueError), ((2, -1), ValueError), ((1.5, 2), TypeError)],
)
def test_mosaic_requires_positive_integer_block_dimensions(pixels_per_block_rc, error):
    with pytest.raises(error):
        FilterMosaic([[OpticalFilter(1.0)]], pixels_per_block_rc=pixels_per_block_rc)


@pytest.mark.parametrize("pixels_per_block_rc", [(1, 1), (1, 3), (2, 1)])
def test_camera_requires_the_block_grid_to_cover_the_detector_exactly(pixels_per_block_rc):
    filt = OpticalFilter(1.0)
    mosaic = FilterMosaic([[filt, filt]], pixels_per_block_rc=pixels_per_block_rc)
    imager = FixedFilterImager(mosaic, IdealPointImage())
    with pytest.raises(ValueError, match="mosaic detector_shape_rc must match the FPA shape_rc"):
        GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(FPA))


def test_spectral_calibration_preserves_shared_filters_and_block_assignments():
    shared = flat_filter(450, 560, 0.7)
    opaque = OpticalFilter(0.0)
    mosaic = FilterMosaic([[shared, opaque, shared, opaque]], pixels_per_block_rc=(1, 1))
    imager = FixedFilterImager(mosaic, IdealPointImage())

    _, prepared, knots = imager.spectral_calibration(ENTRANCE, working_dtype=np.float32)

    calibrated = prepared.filter
    assert isinstance(calibrated, FilterMosaic)
    assert calibrated.detector_shape_rc == mosaic.detector_shape_rc
    assert calibrated.filter_at((0, 1)) is calibrated.filter_at((0, 3)) is opaque
    assert calibrated.filter_at((0, 0)) is calibrated.filter_at((0, 2))
    assert mosaic.filter_at((0, 0)) is shared
    curve = calibrated.filter_at((0, 0)).transmission
    assert isinstance(curve, SpectralCurve)
    assert curve.wavelength_nm.dtype == np.float32
    (wavelengths,) = knots
    np.testing.assert_array_equal(wavelengths, curve.wavelength_nm)


def test_one_block_covering_the_detector_matches_a_uniform_filter():
    filt = flat_filter(450, 560, 0.7)
    psf = GaussianPSF((0.0006, 0.001), 4.0)
    fixed = FixedFilterImager(filt, psf)
    mosaic = FixedFilterImager(FilterMosaic([[filt]], pixels_per_block_rc=(1, 4)), psf)
    rays = np.array([[-0.001, 0, 0.2], [0.0005, 0, 0.2]], dtype=np.float64)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    samples = {
        "epoch": EPOCH,
        "directions_i": rays,
        "times_s": np.zeros(len(rays), dtype=np.float64),
        "wavelength_nm": np.array([560, 440, 505, 450, 561], dtype=np.float64),
    }
    actual = optical_response(
        GenericCamera(ENTRANCE, mosaic, FocalPlaneArray.single(FPA)), **samples
    )
    expected = optical_response(
        GenericCamera(ENTRANCE, fixed, FocalPlaneArray.single(FPA)), **samples
    )
    np.testing.assert_array_equal(actual, expected)


def test_blur_uses_the_filter_of_each_receiving_pixels_block():
    filters = FilterMosaic(
        [[flat_filter(450, 470, 0.4), flat_filter(620, 650, 0.8)]], pixels_per_block_rc=(1, 2)
    )
    imager = FixedFilterImager(filters, GaussianPSF((0.001, 0.001), 4.0))
    ray = np.array([[-0.001, 0, 0.2]], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    response = optical_response(
        GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(FPA)),
        epoch=EPOCH,
        directions_i=ray,
        times_s=np.zeros(1, dtype=np.float64),
        wavelength_nm=np.array([630, 500, 460], dtype=np.float64),
    )
    # The ray is centred on column 1. Column 2 is in the next block and spans 1 to 3 sigma in x.
    centred = erf(1 / sqrt(2))
    neighbour = (erf(3 / sqrt(2)) - centred) / 2
    tail = (erf(4 / sqrt(2)) - erf(3 / sqrt(2))) / 2
    scale = 0.03 * 0.75 * 0.6 * ray[0, 2]
    np.testing.assert_allclose(
        response[0, :, 0, :],
        [
            [0, 0, scale * 0.4 * neighbour * centred],
            [0, 0, scale * 0.4 * centred**2],
            [scale * 0.8 * neighbour * centred, 0, 0],
            [scale * 0.8 * tail * centred, 0, 0],
        ],
        rtol=1e-13,
        atol=0,
    )


def test_exposure_integrates_each_pixel_separately_using_its_blocks_band():
    bands = ((450.1, 470.1, 0.4), (620.2, 650.2, 0.8))
    filters = FilterMosaic([[flat_filter(*band) for band in bands]], pixels_per_block_rc=(1, 2))
    imager = FixedFilterImager(filters, IdealPointImage())
    camera = GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(FPA))
    spectrum = ((np.array([400, 700], dtype=np.float64), np.ones((1, 2), dtype=np.float64)),)
    charge = nominal_charge(
        camera,
        spectrum,
        uniform_plan(camera.fpa.placement().detector, epoch=EPOCH, first_start_s=0, duration_s=2),
    ).electrons.reshape(camera.fpa.placement().detector.shape_rc)

    # Integrate the projected solid angle in focal-plane metres for each active rectangle.
    f = 0.2
    scale = 2 * 0.03 * 0.75 * 0.6 * 1e-9 / (PLANCK_J_S * LIGHT_SPEED_M_S)
    expected = []
    x_edges_m = (-0.004, -0.002, 0.0, 0.002, 0.004)
    for band, (x_min, x_max) in zip(
        (bands[0], bands[0], bands[1], bands[1]), pairwise(x_edges_m), strict=True
    ):
        projected_sr = dblquad(
            lambda y, x: (1 + (x / f) ** 2 + (y / f) ** 2) ** -2 / f**2,
            x_min,
            x_max,
            -0.001,
            0.001,
        )[0]
        lo, hi, level = band
        expected.append(scale * projected_sr * level * (hi**2 - lo**2) / 2)
    assert charge.dtype == np.float64 and charge.shape == (1, 4)
    np.testing.assert_allclose(charge[0], expected, rtol=1e-6)
