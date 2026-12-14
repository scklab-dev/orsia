"""Check the local etalon law and charge across multiple transmitted orders."""

from dataclasses import replace
from datetime import UTC, datetime
from math import atan, cos, pi, sin, sqrt, tan

import numpy as np
import pytest
from instrument_acquisition_support import nominal_charge, uniform_plan
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FabryPerotFilter,
    FabryPerotImager,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    PixelAddress,
    optical_response,
)

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
ENTRANCE = EntranceOptics(0.1, 0.04, 0.8)
FPA = Detector("etalon", (1, 1), (0.04, 0.04), 0.5)
SORTER = SpectralCurve(
    np.array([900.0, 1000.0, 1100.0], dtype=np.float64),
    np.array([0.4, 0.75, 0.7], dtype=np.float64),
)
ETALON = FabryPerotFilter(4e-6, 1.25, 0.85, SORTER)


def response(camera, rays, waves):
    return optical_response(
        camera,
        epoch=EPOCH,
        directions_i=rays,
        times_s=np.zeros(len(rays), dtype=np.float64),
        wavelength_nm=waves,
        pixel=PixelAddress(FPA.detector_id, *(0, 0)),
    )


def test_etalon_preserves_order_sorting_and_shifts_peaks_with_ray_angle():
    angle = atan(0.1)
    rays = np.array([[0, 0, 1], [sin(angle), 0, cos(angle)], [0, 0, -1]], dtype=np.float64)
    off_axis_path_nm = 10_000 * sqrt(1 - (sin(angle) / 1.25) ** 2)
    valley_nm = 10_000 / 10.5
    waves = np.array([1110, 1000, off_axis_path_nm / 10, valley_nm, 10_000 / 11], dtype=np.float64)
    imager = FabryPerotImager(ETALON, IdealPointImage())
    camera = GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(FPA))
    uniform = FixedFilterImager(OpticalFilter(SORTER), IdealPointImage())
    base = response(GenericCamera(ENTRANCE, uniform, FocalPlaneArray.single(FPA)), rays, waves)
    actual = response(camera, rays, waves)
    ratio = actual[:2, 1:] / base[:2, 1:]

    assert not actual[:, 0].any() and not actual[2].any()
    assert ratio[0, 0] == pytest.approx(1)
    assert ratio[0, 2] == pytest.approx(((1 - 0.85) / (1 + 0.85)) ** 2, rel=1e-13)
    assert ratio[0, 3] == pytest.approx(1)
    assert ratio[1, 1] == pytest.approx(1)
    assert ratio[1, 1] > ratio[1, 0]

    support = imager.optical_support(
        ENTRANCE,
        FocalPlaneArray.single(FPA).placement(),
        (0, 0),
        exposure=TimeInterval(EPOCH, 0.0, 1.0),
        working_dtype=np.float64,
    )
    assert support.spectral_bands_nm == ((900, 1100),)  # Including the inter-order minimum.
    assert support.spectral_knots_nm is not None
    for ray, peak_nm in zip(rays[:2], [1000, off_axis_path_nm / 10], strict=True):
        knots = support.spectral_knots_nm(ray, EPOCH, 0.0, ((900.0, 1100.0),))
        assert np.all(np.diff(knots) > 0)
        assert knots[np.argmin(abs(knots - peak_nm))] == pytest.approx(peak_nm, abs=1e-10)
    assert not support.spectral_knots_nm(rays[2], EPOCH, 0.0, ((900.0, 1100.0),)).size


def test_nonreflecting_etalon_reduces_to_the_sorter_and_prepares_its_curve():
    etalon = replace(ETALON, reflectivity=0)
    imager = FabryPerotImager(etalon, IdealPointImage())
    _, prepared, (knots,) = imager.spectral_calibration(ENTRANCE, working_dtype=np.float32)
    assert isinstance(prepared.filter, FabryPerotFilter)
    assert (
        knots.dtype == np.float32
        and prepared.filter.order_sorting_transmission.wavelength_nm is knots
    )
    assert SORTER.wavelength_nm.dtype == np.float64
    rays = np.array([[0, 0, 1]], dtype=np.float32)
    waves = np.array([1090, 880, 960], dtype=np.float32)
    actual = response(GenericCamera(ENTRANCE, prepared, FocalPlaneArray.single(FPA)), rays, waves)
    sorted_only = FixedFilterImager(
        OpticalFilter(prepared.filter.order_sorting_transmission), prepared.optical_psf
    )
    np.testing.assert_array_equal(
        actual,
        response(GenericCamera(ENTRANCE, sorted_only, FocalPlaneArray.single(FPA)), rays, waves),
    )


def test_exposure_retains_two_narrow_orders_against_a_phase_coordinate_integral():
    low_nm, high_nm = 934.0, 1081.0
    reflectivity = 0.99  # Resonance FWHM near 1 µm is about 0.3 nm.
    sorter = SpectralCurve(
        np.array([low_nm, high_nm], dtype=np.float64),
        np.full(2, 0.7, dtype=np.float64),
    )
    etalon = FabryPerotFilter(5.2531e-6, 1.0, reflectivity, sorter)
    fpa = replace(FPA, pitch_xy_m=(0.0002, 0.0002), active_size_xy_m=(0.0002, 0.0002))
    imager = FabryPerotImager(etalon, IdealPointImage())
    camera = GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(fpa, optical_axis_rc=(0, -50)))
    spectrum = ((np.array([850, 1200], dtype=np.float64), np.ones((1, 2), dtype=np.float64)),)

    # Change variables from wavelength to q=B/lambda, then to z=atan(k tan(pi(q-m)))
    # within each order m. In z, the Airy factor times dq is exactly dz/(pi*k),
    # so the reference never has to sample a narrow peak in wavelength coordinates.
    k = (1 + reflectivity) / (1 - reflectivity)

    def spectral_moment(u: float, v: float) -> float:
        length = sqrt(1 + u * u + v * v)
        path_nm = 10506.2 / length
        moment = 0.0
        for m in (10, 11):
            q0 = max(m - 0.5, path_nm / high_nm)
            q1 = min(m + 0.5, path_nm / low_nm)
            assert q0 < m < q1
            z0, z1 = (atan(k * tan(pi * (q - m))) for q in (q0, q1))

            def integrand(z: float, order: int = m) -> float:
                q = order + atan(tan(z) / k) / pi
                return path_nm**2 / (pi * k * q**3)

            moment += quad(integrand, z0, z1, epsabs=1e-13, epsrel=1e-11)[0]
        return moment / length**4  # Projected pupil times solid-angle Jacobian.

    nodes, weights = leggauss(6)
    angular_moment = 1e-6 * sum(
        a * b * spectral_moment(0.1 + 0.001 * x, 0.001 * y)
        for x, a in zip(nodes, weights, strict=True)
        for y, b in zip(nodes, weights, strict=True)
    )
    expected = (2 * 0.04 * 0.8 * 0.5 * 0.7 * 1e-9 / (PLANCK_J_S * LIGHT_SPEED_M_S)) * angular_moment
    charge = nominal_charge(
        camera,
        spectrum,
        uniform_plan(camera.fpa.placement().detector, epoch=EPOCH, first_start_s=1, duration_s=2),
    ).electrons.reshape(camera.fpa.placement().detector.shape_rc)
    assert charge[0, 0] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"spacing_m": 0}, ValueError, "spacing_m"),
        ({"spacing_m": 1e308}, ValueError, "optical path"),
        ({"refractive_index": 0.9}, ValueError, "refractive_index"),
        ({"reflectivity": 1}, ValueError, "reflectivity"),
        ({"order_sorting_transmission": 0.7}, TypeError, "SpectralCurve"),
        (
            {"order_sorting_transmission": replace(SORTER, values=SORTER.values * 2)},
            ValueError,
            "fractions",
        ),
    ],
)
def test_invalid_etalon_parameters(changes, error, match):
    with pytest.raises(error, match=match):
        replace(ETALON, **changes)


def test_unresolvable_or_oversized_partitions_fail_explicitly():
    xy = np.zeros((1, 2), dtype=np.float32)
    bands = ((900.0, 1100.0),)
    narrow = replace(ETALON, reflectivity=0.999999)
    with pytest.raises(ValueError, match="resonance widths"):
        narrow.wavelength_partition(xy, 0.1, bands, np.float32)
    thick = replace(ETALON, spacing_m=100)
    with pytest.raises(ValueError, match="candidate knots"):
        thick.wavelength_partition(xy, 0.1, bands, np.float64)
    with pytest.raises(ValueError, match="interference order"):
        thick.airy_fraction(xy, 0.1, np.array([1e-10], dtype=np.float64))
