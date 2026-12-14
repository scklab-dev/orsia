"""Absolute charge checks for narrow optical support and PSF transitions."""

from dataclasses import replace
from datetime import UTC, datetime
from math import erf, log, pi, sqrt

import numpy as np
import pytest
from instrument_acquisition_support import (
    _StaticPose,
    _TabulatedField,
    nominal_charge,
    uniform_plan,
)
from scipy.integrate import quad

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.radiometry import RadianceSegment, TabulatedRadianceSpectrum
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FabryPerotFilter,
    FabryPerotImager,
    FixedFilterImager,
    FocalPlaneArray,
    GaussianPSF,
    GenericCamera,
    IdealPointImage,
    LinearVariableFilter,
    LinearVariableFilterImager,
    OpticalFilter,
    SlitSpectrometer,
    gaussian_transmission,
)
from orsia_instrument.acquisition import SpectralTimeline

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
FPA = Detector("single pixel", (1, 1), (1e-5, 1e-5), 1.0)
ENTRANCE = EntranceOptics(0.1, 1e-4, 1.0)
ELECTRONS = (
    1e-9 * ENTRANCE.pupil_area_m2 / (ENTRANCE.focal_length_m**2 * PLANCK_J_S * LIGHT_SPEED_M_S)
)


def unit_curve(lo, hi):
    return SpectralCurve(np.array([lo, hi], dtype=np.float64), np.ones(2, dtype=np.float64))


def charge(camera, lo, hi):
    segment = ((np.array([lo, hi], dtype=np.float64), np.ones((1, 2), dtype=np.float64)),)
    return nominal_charge(
        camera,
        segment,
        uniform_plan(camera.fpa.placement().detector, epoch=EPOCH, first_start_s=0, duration_s=1),
    ).electrons.reshape(camera.fpa.placement().detector.shape_rc)[0, 0]


def strip(x, half_height=5e-6):
    # One cosine from projected pupil area and three from dΩ. Integrate in focal-plane metres.
    f = ENTRANCE.focal_length_m
    return quad(lambda y: (1 + (x / f) ** 2 + (y / f) ** 2) ** -2, -half_height, half_height)[0]


@pytest.mark.parametrize("sign", [1, -1])
def test_slit_at_a_narrow_objective_band_near_a_slit_edge(sign):
    lo, hi = 1002.499, 1002.5
    slit = SlitSpectrometer(
        slit_x_bounds_m=(-20e-6, 20e-6),
        slit_y_bounds_m=(-5e-6, 5e-6),
        reference_detector_rc=(0, 0),
        reference_wavelength_nm=1000,
        magnification_xy=(1, 1),
        dispersion_m_per_nm=sign * 1e-5,
        optical_psf=IdealPointImage(),
    )
    camera = GenericCamera(
        replace(ENTRANCE, transmission=unit_curve(lo, hi)), slit, FocalPlaneArray.single(FPA)
    )

    def wavelength_integrand(w):
        # Reorder the integrals: for each wavelength, the positive-dispersion image intersects
        # only the left edge of the slit. The sign reversal reflects x and preserves etendue.
        x_stop = 5e-6 - 1e-5 * (w - 1000)
        return w * quad(strip, -20e-6, x_stop)[0]

    expected = ELECTRONS * quad(wavelength_integrand, lo, hi)[0]
    assert charge(camera, 900, 1100) == pytest.approx(expected, rel=2e-7)


@pytest.mark.parametrize("mode", ["direct", "prepared", "time-resolved"])
@pytest.mark.parametrize("qe_kind", ["narrow-domain", "interior-peak", "interior-peak-gaussian"])
def test_slit_resolves_narrow_detector_qe_in_angular_quadrature(mode, qe_kind):
    narrow_domain = qe_kind == "narrow-domain"
    centre, half_width = (1001.96, 0.0002) if narrow_domain else (1196.0, 0.02)
    lo, hi = centre - half_width, centre + half_width
    if narrow_domain:
        qe = unit_curve(lo, hi)
        qe_area = 2 * half_width
    else:
        qe = SpectralCurve(
            np.array([700, lo, centre, hi, 1300], dtype=np.float64),
            np.array([0, 0, 1, 0, 0], dtype=np.float64),
        )
        qe_area = half_width
    gaussian = qe_kind == "interior-peak-gaussian"
    pixel_width, slit_height = 1e-8, 1e-5
    slit = SlitSpectrometer(
        slit_x_bounds_m=(-20e-6, 20e-6),
        slit_y_bounds_m=(-slit_height / 2, slit_height / 2),
        reference_detector_rc=(0, 0),
        reference_wavelength_nm=1000,
        magnification_xy=(1, 1),
        dispersion_m_per_nm=1e-5 if narrow_domain else -1e-7,
        optical_psf=GaussianPSF((1e-8, 1e-6), 1) if gaussian else IdealPointImage(),
    )
    detector = Detector(FPA.detector_id, (1, 1), (pixel_width, 2 * slit_height), qe)
    entrance = replace(ENTRANCE, transmission=unit_curve(750, 1250)) if gaussian else ENTRANCE
    camera = GenericCamera(entrance, slit, FocalPlaneArray.single(detector))
    timing = uniform_plan(detector, epoch=EPOCH, first_start_s=0, duration_s=1).resolve()
    pose = _StaticPose(TimeInterval(EPOCH, 0, 1))
    acquisition = camera.acquisition(
        timing, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1
    )
    waves = np.array([700, 1300], dtype=np.float64)
    density = np.ones(2, dtype=np.float64)
    coordinate = SpectralCoordinate.WAVELENGTH_NM
    if mode == "direct":
        table = TabulatedRadianceSpectrum(coordinate, (RadianceSegment(waves, density),))
        scene = _TabulatedField(table)
        result = acquisition.charge(scene)
    else:
        grid = SpectralGrid(coordinate, waves)
        if mode == "prepared":
            result = acquisition.prepare_spectral_response(grid).charge(density)
        else:
            timeline = SpectralTimeline(epoch=EPOCH, initial=density)
            result = acquisition.prepare_spectral_response(grid, scene=timeline).charge(timeline)

    # At every nonzero QE wavelength the entire x acceptance fits inside the slit,
    # and every slit y reaches the detector. The angular correction to this area
    # in focal-plane metres differs from 1 by less than 9e-8 over the slit.
    psf_mass = erf(1 / sqrt(2)) ** 2 if gaussian else 1.0
    expected = ELECTRONS * pixel_width * slit_height * centre * qe_area * psf_mass
    assert result.valid[0]
    assert result.electrons[0] == pytest.approx(expected, rel=2e-7)


def test_lvf_only_transmits_in_a_narrow_strip_of_the_pixel():
    lo, hi = 505.999, 506.0
    lvf = LinearVariableFilter(
        reference_transmission=unit_curve(500, 501), axis="x", gradient_nm_per_m=1e6
    )
    imager = LinearVariableFilterImager(lvf, IdealPointImage())
    camera = GenericCamera(
        replace(ENTRANCE, transmission=unit_curve(lo, hi)), imager, FocalPlaneArray.single(FPA)
    )
    expected = ELECTRONS * quad(lambda w: w * quad(strip, (w - 501) / 1e6, 5e-6)[0], lo, hi)[0]
    assert charge(camera, 400, 600) == pytest.approx(expected, rel=2e-7)


def test_gaussian_passband_with_only_two_source_knots():
    centre, lo, hi = 1373.0, 1369.0, 1377.0
    imager = FixedFilterImager(
        OpticalFilter(gaussian_transmission(centre_nm=centre, fwhm_nm=1)), IdealPointImage()
    )
    moment = centre * sqrt(pi / (4 * log(2)))  # Negligible tails beyond the spectrum.
    expected = ELECTRONS * quad(strip, -5e-6, 5e-6)[0] * moment
    assert charge(
        GenericCamera(
            replace(ENTRANCE, transmission=unit_curve(lo, hi)), imager, FocalPlaneArray.single(FPA)
        ),
        lo,
        hi,
    ) == pytest.approx(expected, rel=1e-9)


def test_slit_gaussian_retains_the_correct_wavelength_integrated_mass():
    slit = SlitSpectrometer(
        slit_x_bounds_m=(-5e-6, 5e-6),
        slit_y_bounds_m=(-5e-6, 5e-6),
        reference_detector_rc=(0, 0),
        reference_wavelength_nm=1000,
        magnification_xy=(1, 1),
        dispersion_m_per_nm=1e-3,
        optical_psf=GaussianPSF((1e-6, 1e-6), 1),
    )
    camera = GenericCamera(
        ENTRANCE,
        slit,
        FocalPlaneArray.single(
            replace(FPA, pitch_xy_m=(1e-3, 1e-3), active_size_xy_m=(1e-3, 1e-3))
        ),
    )
    # The convolution has a 1 nm geometric width times the retained Gaussian mass and
    # a spectral centroid of 1000 nm after averaging the symmetric slit.
    expected = ELECTRONS * quad(strip, -5e-6, 5e-6)[0] * 1000 * erf(1 / sqrt(2)) ** 2
    assert charge(camera, 998, 1002) == pytest.approx(expected, rel=1e-9)


def test_etalon_requires_radiance_on_its_finite_qe_intersection():
    etalon = FabryPerotFilter(
        spacing_m=0.002,
        refractive_index=1,
        reflectivity=0.95,
        order_sorting_transmission=unit_curve(400, 2500),
    )
    imager = FabryPerotImager(etalon, IdealPointImage())
    camera = GenericCamera(
        ENTRANCE,
        imager,
        FocalPlaneArray.single(replace(FPA, quantum_efficiency=unit_curve(1500, 1501))),
    )
    assert np.isnan(charge(camera, 2600, 2700))
    # Matching optical restriction gives the same charge as restricting by QE.
    optics_limited = GenericCamera(
        replace(ENTRANCE, transmission=unit_curve(1500, 1501)), imager, FocalPlaneArray.single(FPA)
    )
    restricted = charge(camera, 400, 2500)
    assert restricted > 0
    assert restricted == pytest.approx(charge(optics_limited, 1500, 1501), rel=1e-12)


def test_lvf_resolves_narrow_shifted_band_in_native_precision():
    pitch = 2**-17
    fpa = replace(FPA, pitch_xy_m=(pitch, pitch), active_size_xy_m=(pitch, pitch))
    lvf = LinearVariableFilter(
        reference_transmission=SpectralCurve(
            np.array([500, 500 + 2**-15], dtype=np.float32), np.ones(2, dtype=np.float32)
        ),
        axis="x",
        gradient_nm_per_m=1,
        reference_position_m=-(20 + 2**-16),
    )
    imager = LinearVariableFilterImager(lvf, IdealPointImage())
    camera = GenericCamera(ENTRANCE, imager, FocalPlaneArray.single(fpa))
    etendue_m = quad(lambda x: strip(x, pitch / 2), -pitch / 2, pitch / 2)[0]
    expected = ELECTRONS * etendue_m * (520 + 2**-15) * 2**-15
    assert charge(camera, 519, 521) == pytest.approx(expected, rel=1e-10)
