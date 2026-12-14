"""Exercise the shared optical increment and native retrieval paths offline."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from math import atan, log1p, pi
from typing import Any, Literal, cast

import numpy as np
import pytest
from instrument_acquisition_support import finite_band_camera, uniform_plan
from scipy.integrate import dblquad, quad

from orsia_foundations.arrays import FloatVector
from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.covariance import Covariance
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.image import PixelAddresses
from orsia_foundations.pose import EarthFrame, OpticalFrame
from orsia_foundations.radiometry import (
    PredictionStatus,
    PupilRay,
    PupilTimeBreaks,
    RadianceSegment,
    RadianceStatus,
    TabulatedRadianceSpectrum,
)
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows
from orsia_geometry.earth.ellipsoid import WGS84_SEMIAXES_M
from orsia_geometry.footprints import compare_footprints
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_geometry.sights import FootprintDiscretization, locate_footprints
from orsia_geometry.terrain import Wgs84Terrain
from orsia_instrument import InterferometerChannel, PartiallySampledInterferometer, SteppedOPD
from orsia_instrument.acquisition import SpectralTimeline
from orsia_instrument.calibration import RadiometricCalibration, calibrate
from orsia_instrument.camera import GenericCamera
from orsia_instrument.components import Detector, DetectorPlacement, EntranceOptics, FocalPlaneArray
from orsia_instrument.filters.fabry_perot import FabryPerotFilter
from orsia_instrument.filters.mosaic import FilterMosaic
from orsia_instrument.filters.optical_filter import OpticalFilter, lorentzian_transmission
from orsia_instrument.instruments.fabry_perot_imager import FabryPerotImager
from orsia_instrument.instruments.fixed_filter_imager import FixedFilterImager
from orsia_instrument.instruments.optical_instrument import FieldWindow, OpticalCoverageError
from orsia_instrument.instruments.slit_spectrometer import SlitSpectrometer
from orsia_instrument.instruments.spatial_heterodyne_spectrometer import (
    SHSPortRegion,
    SpatialHeterodyneSpectrometer,
)
from orsia_instrument.instruments.two_beam_interferometer import (
    InterferometerOutputPort,
    TwoBeamInterferometer,
)
from orsia_instrument.psf import IdealPointImage
from orsia_instrument.readout import ReadoutLaw, simulate_reads
from orsia_instrument.reads import DetectorReads, MeasurementStatus, ReadFlag, ReadSensitivity
from orsia_instrument.scheduling import ReadSchedule
from orsia_inverse.fit import FitSolution, fit_state
from orsia_inverse.information import LocalInformation, local_information
from orsia_inverse.model import StateParameter
from orsia_observations.selection import MeasurementSelection, select_measurements
from orsia_observations.spectra import PhaseConventions, ReadSpectralMetadata
from orsia_scene.raster import raster_radiance

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
FRAME = OpticalFrame(("right", "up", "forward"))
VALIDITY = TimeInterval(EPOCH, 0, 4)
NM = SpectralCoordinate.WAVELENGTH_NM
CM1 = SpectralCoordinate.WAVENUMBER_CM1


def f64(value):
    return np.array(value, dtype=np.float64)


class Pose:
    optical_frame = FRAME
    earth_frame: EarthFrame = "ITRF"

    def __init__(self, validity=VALIDITY):
        self.validity = validity
        self.times = []

    def at(self, t_s):
        self.times.append(t_s)
        return f64([t_s, 3, 4]), f64([[0, -1, 0], [1, 0, 0], [0, 0, 1]])


@dataclass(frozen=True)
class LinearField:
    amplitude: float = 1.0
    tilt: float = 0.0

    def spectrum(self, ray, t_s, lambda_nm):
        assert ray.origin_m[0] == t_s and ray.earth_frame == "ITRF"
        assert np.isclose(np.linalg.norm(ray.unit_direction), 1)
        assert not lambda_nm.flags.writeable
        return self.amplitude + self.tilt * (lambda_nm - 500) / 50


def camera():
    return finite_band_camera(FocalPlaneArray.single(Detector("chip", (1, 2), (0.008, 0.008), 0.9)))


def schedule(*, split=False):
    # Two reads of the same cycle (late, then early in native order), an independent
    # pixel in a second filter block, a shutter-closed reset cycle and a later reset.
    a = [[[0, 2]], [[0, 1]], [[0, 1]], [[2, 2]], [[3, 4]]]
    if split:
        a = [[[0, 0.25], [0.25, 2]], *[row + [[row[0][1]] * 2] for row in a[1:]]]
    return ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([9, 6, 8, 10, 11], dtype=np.int64),
        pixels=PixelAddresses(
            np.array([[0, 0], [0, 0], [0, 1], [0, 0], [0, 0]], dtype=np.intp),
            ("chip",),
            np.zeros(5, dtype=np.intp),
            (),
            np.full(5, -1, dtype=np.intp),
        ),
        accumulation_bounds_s=f64([[0, 2], [0, 1], [0, 1], [2, 3], [3, 4]]),
        windows=OpticalWindows(f64(a)),
    )


def predict(timing, field, *, pose=None, instrument=None, samples=1):
    acquisition = (instrument or camera()).acquisition(
        timing,
        pose or Pose(),
        optical_frame=FRAME,
        time_samples_per_exposure=samples,
    )
    return acquisition.charge(field)


def response(
    timing, instrument, sensitivity, *, pose=None, validity=VALIDITY, convention="flat nm"
):
    scale = ReadSensitivity.resolve(
        timing,
        sensitivity,
        validity=validity,
        quantity="radiance",
        unit="W m^-2 sr^-1 nm^-1",
        convention=convention,
    )
    acquisition = instrument.acquisition(
        timing,
        pose or Pose(),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    return acquisition.read_response(scale)


def test_native_cumulative_charge_time_quadrature_and_adjacent_windows():
    class Changing:
        def spectrum(self, ray, t_s, wavelengths):
            return np.full_like(wavelengths, t_s**2)

    timing = schedule()
    pose = Pose()
    sensitivity = predict(timing, LinearField()).electrons
    first = predict(timing, Changing(), pose=pose).electrons
    assert sorted(pose.times) == [0.5, 0.5, 1.5, 3.5]
    refined = predict(timing, Changing(), samples=2).electrons
    target = sensitivity * f64([4 / 3, 1 / 3, 1 / 3, 0, 37 / 3])
    assert np.linalg.norm(refined - target) < 1e-12 * np.linalg.norm(first - target)
    np.testing.assert_array_equal(
        predict(schedule(split=True), Changing(), samples=2).electrons, refined
    )
    assert refined[3] == 0
    assert not refined.flags.writeable


def test_native_scene_time_breaks_split_only_open_physical_increments():
    class Switching:
        time_breaks = PupilTimeBreaks(EPOCH, (0.25, 2.5))

        def spectrum(self, ray: PupilRay, t_s: float, lambda_nm: FloatVector) -> FloatVector:
            assert t_s not in self.time_breaks.times_s
            assert not 2 <= t_s < 3
            return np.full_like(lambda_nm, 1 + 2 * (t_s >= 0.25) + 4 * (t_s >= 2.5))

    timing, instrument, pose = schedule(), camera(), Pose()
    scene = Switching()
    acquisition = instrument.acquisition(
        timing, pose, optical_frame=FRAME, time_samples_per_exposure=1
    )
    baseline = acquisition.charge(LinearField()).electrons
    pose.times.clear()
    target = baseline * f64([2.75, 2.5, 2.5, 0, 7])
    np.testing.assert_allclose(acquisition.charge(scene).electrons, target, rtol=1e-13)
    assert sorted(pose.times) == [0.125, 0.125, 0.625, 0.625, 1.5, 3.5]
    rows = [4, 0, 2]
    op = response(timing, instrument, 1.0)
    np.testing.assert_allclose(op.predict(scene, rows)[0], target[rows], rtol=1e-13)
    rng = NoiselessDraws()
    raw = simulate_reads(
        timing,
        instrument,
        Pose(),
        scene,
        ReadoutLaw(1, 0, 0, 0, 1e30, adc_max_dn_override=100),
        cast(Any, rng),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert raw.received.all() and rng.means is not None
    np.testing.assert_allclose(
        rng.means, [target[1], target[0] - target[1], 0, target[4], target[2]]
    )
    scene.time_breaks = PupilTimeBreaks(EPOCH + timedelta(seconds=1))
    with pytest.raises(ValueError, match="UTC epoch"):
        acquisition.charge(scene)


class RasterScanPose(Pose):
    def __init__(self, *, velocity=0.0):
        super().__init__()
        self.velocity = velocity

    def at(self, t_s):
        return f64([WGS84_SEMIAXES_M[0] + 10, self.velocity * (t_s**2 - 0.35), 0]), f64(
            [[0, 0, -1], [1, 0, 0], [0, -1, 0]]
        )


def _raster_acquisition(pose, *, time_samples=1, step=None):
    detector = Detector("chip", (1, 1), (0.008, 0.008), 0.9)
    instrument = finite_band_camera(FocalPlaneArray.single(detector))
    timing = uniform_plan(detector, epoch=EPOCH, first_start_s=0, duration_s=1).resolve()
    return instrument.acquisition(
        timing,
        pose,
        optical_frame=FRAME,
        time_samples_per_exposure=time_samples,
        max_ray_slope_step=step,
    )


def _flat_raster_spectrum(value):
    return TabulatedRadianceSpectrum(NM, (RadianceSegment(f64([450, 550]), f64([value, value])),))


def _raster_reference(u0, u1):
    # For this camera, the y slope runs from -0.02 to 0.02 independently of x.
    projected_sr, _ = dblquad(lambda v, u: (1 + u * u + v * v) ** -2, u0, u1, -0.02, 0.02)
    return projected_sr * 0.03 * 0.9 * (500 * 100 * 1e-9) / (PLANCK_J_S * LIGHT_SPEED_M_S)


def test_native_scans_a_static_road_field_boundary_on_the_native_grid():
    grid = RasterGrid("EPSG:3857", (1.0, 0, -1, 0, -2, 1), (1, 2))
    scene = raster_radiance(
        grid, ((_flat_raster_spectrum(1), _flat_raster_spectrum(4)),), surface="ellipsoid"
    )
    velocity = 0.27
    pose = RasterScanPose(velocity=velocity)
    acquisition = _raster_acquisition(pose, time_samples=3, step=0.001)
    # The border is y=0 in ITRF. Ground curvature changes the 10 m distance to
    # the intersection at this border by less than 4 nm across the field.
    excess = quad(lambda t: _raster_reference(-velocity * (t**2 - 0.35) / 10, 0.02), 0, 1)[0]
    expected = _raster_reference(-0.02, 0.02) + 3 * excess
    charge = acquisition.charge(scene)
    assert charge.valid[0]
    np.testing.assert_allclose(charge.electrons[0], expected, rtol=0.012)
    single_sample = _raster_acquisition(pose, step=0.001).charge(scene).electrons[0]
    assert abs(single_sample / expected - 1) > 0.04


@pytest.mark.parametrize("left_m", [0.053, 0.054, 0.057])
def test_explicit_slope_sampling_detects_a_narrow_band_between_adaptive_nodes(left_m):
    width_m = 0.020
    # A single bright cell and a dark background cover the optically active area.
    n = 30
    grid = RasterGrid("EPSG:3857", (width_m, 0, left_m - 15 * width_m, 0, -2, 1), (1, n))
    zero: Literal["zero"] = "zero"
    cells = tuple(_flat_raster_spectrum(1) if i == 15 else zero for i in range(n))
    scene = raster_radiance(grid, (cells,), surface="ellipsoid")
    pose = RasterScanPose()
    expected = _raster_reference(left_m / 10, (left_m + width_m) / 10)
    assert _raster_acquisition(pose).charge(scene).electrons[0] == 0
    acquisition = _raster_acquisition(pose, step=0.001)
    np.testing.assert_allclose(acquisition.charge(scene).electrons[0], expected, rtol=4e-5)
    rng = NoiselessDraws()
    law = ReadoutLaw(1, 0, 0, 0, 1e30, adc_max_dn_override=100)
    assert acquisition.simulate_reads(scene, law, cast(Any, rng)).received[0]
    assert rng.means is not None
    np.testing.assert_allclose(rng.means, [expected], rtol=4e-5)


@pytest.mark.parametrize("step", [0, -1, np.inf, np.nan, True])
def test_slope_step_must_be_finite_and_positive(step):
    with pytest.raises(ValueError, match="finite and positive"):
        _raster_acquisition(RasterScanPose(), step=step)


@pytest.mark.parametrize("step", [1e-5, 1e-9])
def test_slope_step_rejects_an_excessive_number_of_rays(step):
    acquisition = _raster_acquisition(Pose(), step=step)
    with pytest.raises(ValueError, match="one million rays"):
        acquisition.charge(LinearField())


@pytest.mark.parametrize("count", [0, 1.5, True, np.bool_(True)])
def test_time_count_is_explicit_and_integer(count):
    with pytest.raises(ValueError, match="positive integer"):
        camera().acquisition(
            schedule(), Pose(), optical_frame=FRAME, time_samples_per_exposure=count
        )


def test_contract_checks_and_unavailable_prefixes():
    timing, instrument = schedule(), camera()
    with pytest.raises(ValueError, match="optical frame"):
        instrument.acquisition(
            timing,
            Pose(),
            optical_frame=OpticalFrame(FRAME.axes),
            time_samples_per_exposure=1,
        )
    late_epoch = TimeInterval(EPOCH + timedelta(seconds=1), 0, 4)
    with pytest.raises(ValueError, match="epoch"):
        predict(timing, LinearField(), pose=Pose(late_epoch))
    with pytest.raises(ValueError, match="epoch"):
        response(timing, instrument, 1.0, validity=late_epoch)
    with pytest.raises(ValueError, match="convention"):
        response(timing, instrument, 1.0, convention="")
    short = Pose(TimeInterval(EPOCH, 1, 4))
    partial = predict(timing, LinearField(), pose=short)
    np.testing.assert_array_equal(partial.status, [2, 2, 2, 0, 0])
    invalid = response(timing, instrument, lambda _, i: None if i == 4 else 0.0)
    assert not invalid.domain.any()
    np.testing.assert_array_equal(invalid.predict(LinearField(), [4, 3, 1])[1], [3, 1, 3])
    with pytest.raises(ValueError, match="distinct"):
        invalid.predict(LinearField(), [1, 1])
    r = response(timing, instrument, 1.0, pose=short, validity=TimeInterval(EPOCH, 2, 3))
    assert not r.domain.any() and r.predict(LinearField(), [1, 4])[1].tolist() == [2, 1]

    class Gap(LinearField):
        def spectrum(self, ray, t_s, lambda_nm):
            return (
                RadianceStatus.MISSING_ATMOSPHERE
                if t_s < 1
                else super().spectrum(ray, t_s, lambda_nm)
            )

    lost = predict(timing, Gap())
    np.testing.assert_array_equal(lost.status, [4, 4, 4, 0, 0])
    assert np.isnan(lost.electrons[:3]).all()
    raw = simulate_reads(
        timing,
        instrument,
        Pose(),
        Gap(),
        ReadoutLaw(1, 0, 0, 0, 1e9, adc_max_dn_override=100),
        np.random.default_rng(1),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert (raw.flags[:3] == ReadFlag.MODEL_UNAVAILABLE).all() and not raw.received[:3].any()


def test_missing_dated_optics_reject_only_dependent_reads(monkeypatch):
    t, c, field = schedule(), camera(), LinearField()
    model = type(c.instrument)
    original = model.transmittance

    def with_gap(self, entrance, placement, pixel_rc, directions, times, waves, **options):
        if pixel_rc == (0, 0) and np.any(times < 0.75):
            raise OpticalCoverageError("no optical state at this time")
        return original(self, entrance, placement, pixel_rc, directions, times, waves, **options)

    monkeypatch.setattr(model, "transmittance", with_gap)
    expected = [PredictionStatus.MISSING_CHARACTERIZATION] * 2 + [PredictionStatus.VALID] * 3
    result = predict(t, field, instrument=c)
    np.testing.assert_array_equal(result.status, expected)
    np.testing.assert_array_equal(np.isfinite(result.electrons), [False, False, True, True, True])
    raw = simulate_reads(
        t,
        c,
        Pose(),
        field,
        ReadoutLaw(1, 0, 0, 0, 1e9, adc_max_dn_override=100),
        np.random.default_rng(42),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    np.testing.assert_array_equal(raw.received, [False, False, True, True, True])
    prediction = response(t, c, 1.0).predict(field, [2, 0, 4, 1])
    np.testing.assert_array_equal(prediction[1], [expected[i] for i in [2, 0, 4, 1]])
    monkeypatch.setattr(model, "transmittance", lambda *_args, **_kw: f64([]))
    with pytest.raises(ValueError, match="photon fractions"):
        predict(t, field, instrument=c)


def table(coordinate, *segments):
    return TabulatedRadianceSpectrum(
        coordinate, tuple(RadianceSegment(f64(points), f64(values)) for points, values in segments)
    )


@dataclass(frozen=True)
class Table:
    result: Any

    def tabulated_spectrum(self, ray, t_s):
        return self.result

    def spectrum(self, *_):
        raise AssertionError("table must take precedence, without fallback")


def test_spectral_table_one_sided_edges_and_coverage():
    t = schedule().select(slice(1, 2))
    base = predict(t, LinearField()).electrons[0]
    # The band is [450, 550]; the profile has a jump at 475 and missing support outside it.
    field = Table(table(NM, ([430, 475], [1, 1]), ([475, 550], [2, 2]), ([590, 600], [8, 8])))
    ratio = (475**2 - 450**2 + 2 * (550**2 - 475**2)) / (550**2 - 450**2)
    np.testing.assert_allclose(predict(t, field).electrons, [base * ratio], rtol=1e-12)
    gap = Table(table(NM, ([450, 474], [0, 0]), ([475, 550], [1, 1])))
    assert predict(t, gap).status[0] == PredictionStatus.OUTSIDE_MODEL
    assert predict(t, Table("zero")).electrons[0] == 0
    assert predict(t, Table(RadianceStatus.UNKNOWN)).status[0] == PredictionStatus.MISSING_FIELD
    # A constant density per inverse centimetre becomes 10^7/lambda^2 per nm.
    cm_field = Table(table(CM1, ([1e7 / 560, 1e7 / 440], [1, 1])))
    energy_ratio = 2e7 * np.log(550 / 450) / (550**2 - 450**2)
    np.testing.assert_allclose(predict(t, cm_field).electrons, [base * energy_ratio], rtol=1e-12)


def test_pointwise_counts_refuse_invalid_density_or_unbounded_characterization():
    t = schedule().select(slice(1, 2))

    class Wrong:
        def spectrum(self, *_):
            return f64([np.nan])

    with pytest.raises(ValueError, match="finite and aligned"):
        predict(t, Wrong())
    with pytest.raises(ValueError, match="nonnegative"):
        predict(t, LinearField(-1))
    c = camera()
    unbounded = replace(c, instrument=replace(c.instrument, filter=OpticalFilter(1.0)))
    predicted = predict(t, LinearField(), instrument=unbounded)
    assert predicted.status[0] == PredictionStatus.MISSING_CHARACTERIZATION


@pytest.mark.parametrize("centre", [500.0, 399.998])
@pytest.mark.parametrize("tabulated", [False, True])
def test_narrow_lorentzian_charge_matches_the_finite_band_moment(centre, tabulated):
    t = schedule().select(slice(1, 2))
    lo, hi, width = 400, 600, 0.001
    band = SpectralCurve(f64([lo, hi]), f64([1, 1]))
    base = camera()
    flat = replace(
        base,
        entrance=replace(base.entrance, transmission=band),
        instrument=FixedFilterImager(OpticalFilter(1), IdealPointImage()),
    )
    law = lorentzian_transmission(centre_nm=centre, fwhm_nm=width)
    filtered = replace(flat, instrument=replace(flat.instrument, filter=OpticalFilter(law)))
    field = Table(table(NM, ([lo, hi], [1, 1]))) if tabulated else LinearField()
    # Integral of lambda / (1 + ((lambda-centre)/hwhm)**2); no tail truncation.
    hwhm = width / 2
    a, b = (lo - centre) / hwhm, (hi - centre) / hwhm
    moment = centre * hwhm * (atan(b) - atan(a)) + hwhm**2 / 2 * (log1p(b**2) - log1p(a**2))
    charge = predict(t, field, instrument=filtered)
    expected = predict(t, field, instrument=flat).electrons[0] * moment / ((hi**2 - lo**2) / 2)
    assert charge.status.tolist() == [PredictionStatus.VALID]
    assert charge.electrons[0] == pytest.approx(expected, rel=1e-8)


def test_exposure_rejects_an_unresolved_lorentzian_width():
    c = camera()
    law = lorentzian_transmission(centre_nm=500, fwhm_nm=1e-15)
    c = replace(c, instrument=replace(c.instrument, filter=OpticalFilter(law)))
    with pytest.raises(ValueError, match="Lorentzian filter width is not resolved"):
        predict(schedule(), LinearField(), instrument=c)


class NoiselessDraws:
    def __init__(self):
        self.means = None

    def poisson(self, means):
        self.means = means.copy()
        return np.rint(means)

    def normal(self, loc, scale):
        assert loc == 0
        return np.zeros_like(scale)


def test_simulation_draws_physical_increments_and_preserves_distinct_flags():
    t, c = schedule(), camera()
    law = ReadoutLaw(
        2,
        lambda _, i: [-2, 0, 0, -4, 0][i],
        lambda _, i: [7, 7, 23, 3, 5][i],
        0,
        lambda _, i: [10, 10, 30, 20, 200][i],
        adc_max_dn_override=10,
    )
    for count in (1, 3):
        rng = NoiselessDraws()
        raw = simulate_reads(
            t,
            c,
            Pose(),
            Table("zero"),
            law,
            cast(Any, rng),
            optical_frame=FRAME,
            time_samples_per_exposure=count,
        )
        assert raw.received.all()
        np.testing.assert_array_equal(rng.means, [7, 7, 3, 5, 23])
        np.testing.assert_array_equal(raw.dn, [3, 4, 10, 0, 2])
        np.testing.assert_array_equal(raw.flags, [1, 0, 4, 2, 0])
    with pytest.raises(ValueError, match="constant"):
        simulate_reads(
            t,
            c,
            Pose(),
            Table("zero"),
            replace(law, full_well_e=lambda _, i: i + 1.0),
            np.random.default_rng(7),
            optical_frame=FRAME,
            time_samples_per_exposure=1,
        )
    unknown = simulate_reads(
        t,
        c,
        Pose(),
        Table("zero"),
        replace(law, dark_rate_e_s=lambda _, i: None if i == 1 else 0),
        np.random.default_rng(7),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    np.testing.assert_array_equal(unknown.received, [False, False, True, True, True])


def test_simulation_uses_each_installed_adc_unless_explicitly_overridden():
    detector = Detector("a", (1, 1), (0.008, 0.008), 0.9)
    a = DetectorPlacement(detector, (0, 0), adc_max_dn=4095)
    b = DetectorPlacement(replace(detector, detector_id="b"), (0.008, 0), adc_max_dn=8191)
    c = finite_band_camera(FocalPlaneArray((a, b)))
    t = ReadSchedule(
        epoch=EPOCH,
        read_ids=np.arange(3, dtype=np.int64),
        pixels=PixelAddresses(
            np.zeros((3, 2), dtype=np.intp),
            ("a", "b"),
            np.array([1, 0, 0], dtype=np.intp),
            (),
            np.full(3, -1, dtype=np.intp),
        ),
        accumulation_bounds_s=f64([[0, 1], [0, 1], [1, 2]]),
        windows=OpticalWindows(np.empty((3, 0, 2), dtype=np.float64)),
    )
    law = ReadoutLaw(1, lambda _, i: (5000, 4095, 4095.25)[i], 0, 0, 1e9)

    def run(electronics, camera=c, timing=t):
        return simulate_reads(
            timing,
            camera,
            Pose(),
            Table("zero"),
            electronics,
            np.random.default_rng(7),
            optical_frame=FRAME,
            time_samples_per_exposure=1,
        )

    installed = run(law)
    np.testing.assert_array_equal(installed.dn, [5000, 4095, 4095])
    np.testing.assert_array_equal(installed.flags, [0, 0, ReadFlag.ADC_HIGH_CLIP])
    variant = run(replace(law, adc_max_dn_override=5000))
    np.testing.assert_array_equal(variant.dn, [5000, 4095, 4095])
    assert not variant.flags.any() and c.fpa.placement("a").adc_max_dn == 4095

    optical_only_b = replace(c, fpa=FocalPlaneArray((a, replace(b, adc_max_dn=None))))
    with pytest.raises(ValueError, match="unspecified for detector 'b'"):
        run(law, camera=optical_only_b)
    assert run(law, camera=optical_only_b, timing=t.select(slice(1, 2))).received[0]


def test_response_attachment_requires_the_calibrated_axis_and_normalization():
    t, c = schedule().select(slice(1, 3)), camera()
    coefficients = f64([2, 4])
    scale = ReadSensitivity(t, VALIDITY, "radiance", "unit", "flat nm", coefficients)
    coefficients[:] = 1
    raw = DetectorReads(
        t,
        np.array([6, 12], dtype=np.uint32),
        np.ones(2, dtype=np.bool_),
        np.zeros(2, dtype=np.uint32),
    )
    cal = RadiometricCalibration(scale, 1, 0, 0)
    measured = calibrate(raw, cal)
    np.testing.assert_array_equal(measured.values, [3, 3])
    assert not scale.electrons_per_unit.flags.writeable

    def model(sensitivity):
        acquisition = c.acquisition(
            sensitivity.timing, Pose(), optical_frame=FRAME, time_samples_per_exposure=1
        )
        return acquisition.read_response(sensitivity)

    reordered = t.select(slice(None, None, -1))
    reversed_scale = replace(scale, timing=reordered, electrons_per_unit=f64([4, 2]))
    with pytest.raises(ValueError, match="same read schedule"):
        calibrate(raw, replace(cal, sensitivity=reversed_scale))
    for wrong in (reversed_scale, replace(scale, electrons_per_unit=f64([1, 2]))):
        with pytest.raises(ValueError, match="share the sensitivity"):
            replace(measured, response=model(wrong))

    joined = replace(measured, response=model(scale))
    selected = select_measurements(joined, [1, 0])
    assert isinstance(selected, MeasurementSelection) and selected.response is not None
    values, status = selected.response.predict(LinearField())
    reference = predict(t, LinearField(), instrument=c).electrons
    np.testing.assert_array_equal(values, (reference / f64([2, 4]))[[1, 0]])
    assert not status.any()


def test_filter_uniform_simulated_and_decoded_to_fit_with_missing_read():
    t, c, pose = schedule(), camera(), Pose()
    # Choose the detector-area scale so a unit field gives exactly 10^5 counts in
    # one open second. The decoded and simulated paths then have distinct tolerances.
    k = predict(t, LinearField(), instrument=c).electrons
    c = replace(
        c, entrance=replace(c.entrance, pupil_area_m2=c.entrance.pupil_area_m2 * 1e5 / k[1])
    )
    k = predict(t, LinearField(), instrument=c).electrons

    def scale(_, i):
        return float(k[i])

    model = response(t, c, scale, pose=pose)
    parameters = (StateParameter("relative radiance", 1),)

    def error_model(_, values, valid, background):
        return np.zeros_like(values), lambda positions: Covariance.from_variances(
            np.full(len(positions), 1e-5, dtype=np.float64)
        )

    cal = RadiometricCalibration(model.sensitivity, 1, 10, 0, error_model)
    generated = simulate_reads(
        t,
        c,
        pose,
        LinearField(1.25),
        ReadoutLaw(1, 10, 0, 0, 1e9, adc_max_dn_override=1_000_000),
        np.random.default_rng(29),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    accepted = np.array([True, False, True, True, True])
    decoded = DetectorReads(
        t, np.rint(10 + 1.25 * k).astype(np.uint32), accepted, np.zeros(5, dtype=np.uint32)
    )
    jac, status = model.predict(LinearField(), [4, 0, 2])
    assert (status == PredictionStatus.VALID).all()
    # Preflight uses the physical response and predicted covariance, not simulated DN.
    covariance = Covariance.from_variances(f64([1e-5, 1e-5, 1e-5]))
    info = local_information(
        jac[:, None], covariance, parameters, min_correlation_eigenvalue_ratio=0
    )
    assert isinstance(info, LocalInformation) and info.rank == 1
    for raw, tolerance in ((decoded, 1e-5), (replace(generated, received=accepted), 0.01)):
        aligned = replace(calibrate(raw, cal), response=model)
        selection = select_measurements(aligned, [4, 1, 0, 2, 3])
        assert isinstance(selection, MeasurementSelection)
        np.testing.assert_array_equal(selection.positions, [4, 0, 2])
        assert selection.response is not None and selection.covariance is not None
        operator = selection.response

        def forward(state, operator=operator):
            y, codes = operator.predict(LinearField(float(state[0])))
            return (y, jac[:, None]) if (codes == PredictionStatus.VALID).all() else None

        result = fit_state(
            selection.y,
            forward,
            selection.covariance,
            parameters,
            f64([0.75]),
            state_step_tolerance=1e-10,
            cost_change_tolerance=1e-10,
            gradient_tolerance=1e-10,
            max_evaluations=12,
            min_correlation_eigenvalue_ratio=0,
        )
        assert isinstance(result, FitSolution)
        assert abs(result.state[0] - 1.25) < tolerance


def test_uniform_and_mosaic_footprint_unions_without_a_radiance_or_raster():
    t, uniform = schedule(), camera()
    bands = tuple(
        OpticalFilter(SpectralCurve(f64(b), f64([1, 1]))) for b in ((450, 480), (520, 550))
    )
    mosaic = replace(
        uniform,
        instrument=replace(
            uniform.instrument, filter=FilterMosaic((bands,), pixels_per_block_rc=(1, 1))
        ),
    )

    class Nadir(Pose):
        def at(self, t_s):
            return f64([6378137 + 100_000, 0, 0]), f64([[0, 0, -1], [1, 0, 0], [0, -1, 0]])

    class Viewing:
        optical_frame = FRAME

        def __init__(self, camera):
            self.camera = camera

        def center_los(self, pixel, t_s):
            direction = self.field_boundary(pixel, t_s)[0].mean(axis=0)
            return direction / np.linalg.norm(direction)

        def field_boundary(self, pixel, t_s):
            c = self.camera
            support = c.instrument.optical_support(
                c.entrance,
                c.fpa.placement(pixel.detector),
                (pixel.row, pixel.col),
                exposure=TimeInterval(EPOCH, t_s, t_s),
                working_dtype=np.dtype(np.float64),
            )
            rings = []
            for window in support.field_windows:
                x0, x1 = window.x_bounds_m
                y0, y1 = window.y_bounds_m
                z = window.distance_m
                corners = f64([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
                assert window.spread_xy_m == (0, 0)
                rings.append(corners / np.linalg.norm(corners, axis=1, keepdims=True))
            return tuple(rings)

    def trace(c, selection):
        return locate_footprints(
            t.pixels,
            t.windows,
            Viewing(c),
            Nadir(),
            Wgs84Terrain("ellipsoid"),
            FootprintDiscretization(0.01, 0.5, 0.1),
            epoch_utc=t.epoch,
            positions=np.array(selection, dtype=np.intp),
        )

    first, second = trace(uniform, [1, 2]), trace(mosaic, [2])
    result = compare_footprints(first, second, area_crs="EPSG:32631")
    a, b = result.fractions_a_b
    assert a == pytest.approx(0.5, abs=1e-3) and b == pytest.approx(1.0, abs=1e-12)


def test_mosaic_preflight_uses_its_own_spectral_support_and_rows():
    # Two bands on the same field separate level from slope, while the uniform
    # camera provides only one independent spectral direction.
    t, uniform = schedule(), camera()
    bands = tuple(
        OpticalFilter(SpectralCurve(f64(b), f64([1, 1]))) for b in ((450, 480), (520, 550))
    )
    mosaic = replace(
        uniform,
        instrument=replace(
            uniform.instrument, filter=FilterMosaic((bands,), pixels_per_block_rc=(1, 1))
        ),
    )
    state = (StateParameter("radiance", 1), StateParameter("spectral slope", 1))
    for c, rows, rank in ((uniform, [1, 2, 4], 1), (mosaic, [2, 0], 2)):
        charge = predict(t, LinearField(), instrument=c).electrons
        r = response(t, c, lambda _, i, charge=charge: float(charge[i]))
        left, ls = r.predict(LinearField(1, -0.5), rows)
        right, rs = r.predict(LinearField(1, 0.5), rows)
        assert not ls.any() and not rs.any()
        jacobian = np.column_stack(((left + right) / 2, right - left))
        info = local_information(
            jacobian,
            Covariance.from_variances(f64(1 / charge[rows])),
            state,
            min_correlation_eigenvalue_ratio=0,
            rank_relative=1e-8,
        )
        assert isinstance(info, LocalInformation) and info.rank == rank


def shs_camera(*, both=False, stacked=False, two_rows=False, support=(495, 500)):
    fields = (FieldWindow((-0.01, 0.01), (-0.01, 0.01)),)
    if two_rows:
        fields += (FieldWindow((-0.01, 0.01), (0.02, 0.04)),)
    rows = len(fields)
    plus = SHSPortRegion(row_bounds=(1, rows + 1), column_bounds=(1, 4))
    minus = None
    if both:
        minus = (
            SHSPortRegion(row_bounds=(rows + 2, 2 * rows + 2), column_bounds=(2, 5))
            if stacked
            else SHSPortRegion(row_bounds=plus.row_bounds, column_bounds=(5, 8))
        )
    detector = Detector(
        "shs",
        (2 * rows + 3 if stacked else rows + 2, 9),
        (0.001, 0.001),
        1.0,
        active_size_xy_m=(0.0004, 0.001),
    )
    instrument = SpatialHeterodyneSpectrometer(
        2e6,
        atan(0.25),
        1,
        fields,
        SpectralCurve(f64(support), f64([0.75, 0.75])),
        plus_region=plus,
        minus_region=minus,
    )
    return GenericCamera(
        EntranceOptics(1, 4e-11, 0.8), instrument, FocalPlaneArray.single(detector)
    )


@pytest.mark.parametrize("stacked", [False, True])
def test_shs_optical_fringe_alias_pixel_mean_port_budget_and_row_field(stacked):
    base = shs_camera(both=True, stacked=stacked, two_rows=True, support=(495, 505))
    c = replace(base, instrument=replace(base.instrument, internal_transmission=0.6))
    ray = f64([[0, 0, 1], [0, 0.03, (1 - 0.03**2) ** 0.5]])
    f = f64([0, 250, -250, 1250, 100000])
    waves = 1e9 / (2e6 + f)
    outputs = []
    for r0, c0 in ((1, 1), (4, 2) if stacked else (1, 5)):
        for row in (0, 1):
            data = [
                c.instrument.transmittance(
                    c.entrance,
                    c.fpa.placement("shs"),
                    (r0 + row, c0 + col),
                    ray,
                    f64([0, 0]),
                    waves,
                    epoch=EPOCH,
                    working_dtype=np.float64,
                )
                for col in range(3)
            ]
            stacked = np.stack(data)
            assert not stacked[:, 1 - row].any()
            if row == 0:
                outputs.append(stacked[:, row])
    plus, minus = outputs
    expected = 0.8 * 0.75 * 0.6 * 0.4 / 3
    np.testing.assert_allclose(plus[:, 0], expected)
    np.testing.assert_allclose(minus[:, 0], 0, atol=1e-14)
    np.testing.assert_allclose(plus[:, 1], plus[:, 2], atol=1e-14)
    np.testing.assert_allclose((plus + minus)[:, :4], expected, atol=1e-14)
    assert np.sum((plus + minus)[:, 0]) == pytest.approx(0.144)
    np.testing.assert_array_equal(plus[:, 4], 0)
    # The two frequencies separated by the sampling frequency give identical phases
    # at column centres, but different means because the active width is finite.
    averaged = plus[1, 1:4] * 2 / expected - 1
    np.testing.assert_allclose(averaged, np.sinc(f[1:4] * 0.0004), atol=1e-14)
    x = f64([-1, 0, 1]) * 0.001
    np.testing.assert_allclose(np.cos(2 * pi * f[1] * x), np.cos(2 * pi * f[3] * x), atol=1e-14)
    assert averaged[0] != averaged[2]


def test_shs_native_response_tabulated_agreement_and_hole_in_port_samples():
    base = shs_camera(both=True)
    c = replace(base, instrument=replace(base.instrument, magnification=-1))
    t = ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([5, 6, 8], dtype=np.int64),
        pixels=PixelAddresses(
            np.array([[1, 2], [1, 1], [1, 7]], dtype=np.intp),
            ("shs",),
            np.zeros(3, dtype=np.intp),
            ("+", "-"),
            np.array([0, 0, 1], dtype=np.intp),
        ),
        accumulation_bounds_s=f64([[0, 1]] * 3),
        windows=OpticalWindows(f64([[[0, 1]]] * 3)),
    )
    k = predict(t, LinearField(), instrument=c).electrons
    np.testing.assert_allclose(
        predict(t, Table(table(NM, ([495, 500], [1, 1]))), instrument=c).electrons, k, rtol=2e-10
    )
    assert k[0] > k[1] > 0 and k[2] > 0
    assert predict(t, Table(table(NM, ([495, 499.9], [1, 1]))), instrument=c).status.tolist() == [
        5,
        5,
        5,
    ]
    wrong = replace(t, pixels=replace(t.pixels, port_index=np.ones(3, dtype=np.intp)))
    with pytest.raises(ValueError, match="scheduled port"):
        predict(wrong, LinearField(), instrument=c)
    raw = simulate_reads(
        t,
        c,
        Pose(),
        LinearField(1.05),
        ReadoutLaw(1, 0, 0, 0, 1e9, adc_max_dn_override=1_000_000),
        np.random.default_rng(44),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert raw.received.all()

    def sensitivity(_, i):
        return float(k[i])

    model = response(t, c, sensitivity)
    cal = RadiometricCalibration(model.sensitivity, 1, 0, 0)
    measured = calibrate(replace(raw, received=np.array([True, False, True])), cal)
    pixels = [t.pixels.at(i) for i in range(3)]
    positions = [
        c.instrument.fringe_pixel(c.fpa.placement(p.detector), (p.row, p.col)) for p in pixels
    ]
    np.testing.assert_array_equal(f64(positions)[:, 1], 0.0004)
    spectra = ReadSpectralMetadata(
        t,
        phase=PhaseConventions(
            (("first grating", "second grating"),),
            np.zeros(3, dtype=np.intp),
            np.array(
                [1 if c.instrument.port_at((p.row, p.col)) == "+" else 2 for p in pixels],
                dtype=np.uint8,
            ),
            f64([0, 0, 0]),
        ),
        fringe_position_m=f64(positions)[:, 0],
        littrow_wavenumber_m_inv=np.full(
            3, c.instrument.littrow_wavenumber_m_inv, dtype=np.float64
        ),
    )
    selected = select_measurements(
        replace(measured, response=model), [2, 1, 0], spectral_metadata=spectra
    )
    assert isinstance(selected, MeasurementSelection) and selected.response is not None
    np.testing.assert_array_equal(selected.positions, [2, 0])
    np.testing.assert_array_equal(selected.excluded_positions, [1])
    assert selected.spectral_metadata is spectra and spectra.phase is not None
    assert spectra.fringe_position_m is not None and spectra.littrow_wavenumber_m_inv is not None
    np.testing.assert_array_equal(spectra.fringe_position_m[selected.positions], [-0.001, 0])
    np.testing.assert_array_equal(spectra.fringe_position_m[selected.excluded_positions], [0.001])
    np.testing.assert_array_equal(spectra.littrow_wavenumber_m_inv[selected.positions], [2e6, 2e6])
    np.testing.assert_array_equal(spectra.phase.port[selected.positions], [2, 1])
    values, status = selected.response.predict(LinearField(1.05))
    np.testing.assert_allclose(values, [1.05, 1.05], rtol=2e-12)
    assert not status.any()


@dataclass(frozen=True)
class AbsorptionField(LinearField):
    def spectrum(self, ray, t_s, lambda_nm):
        super().spectrum(ray, t_s, lambda_nm)
        return self.amplitude - self.tilt * np.exp(-0.5 * ((lambda_nm - 497.6) / 0.3) ** 2)


def _spectrometer_schedule(*, shs):
    return ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([5, 6, 8], dtype=np.int64),
        pixels=PixelAddresses(
            np.array([[1, 1], [1, 2], [1, 3]] if shs else [[0, 0], [0, 1], [0, 2]], dtype=np.intp),
            ("shs",) if shs else ("slit",),
            np.zeros(3, dtype=np.intp),
            ("+",) if shs else (),
            np.full(3, 0 if shs else -1, dtype=np.intp),
        ),
        accumulation_bounds_s=f64([[0, 1]] * 3),
        windows=OpticalWindows(f64([[[0, 1]]] * 3)),
    )


def _slit_for_shs_comparison(shs):
    return GenericCamera(
        replace(shs.entrance, transmission=SpectralCurve(f64([495, 500]), f64([0.8, 0.8]))),
        SlitSpectrometer(
            slit_x_bounds_m=(-0.00015, 0.00015),
            slit_y_bounds_m=(-0.01, 0.01),
            reference_detector_rc=(0, 1),
            reference_wavelength_nm=497.5,
            magnification_xy=(1, 1),
            dispersion_m_per_nm=0.001,
            optical_psf=IdealPointImage(),
        ),
        FocalPlaneArray.single(Detector("slit", (1, 3), (0.0015, 0.02), 1.0)),
    )


def _shs_reference_charge(field):
    # Independent quadrature over the projected angular window and, for each
    # column, the pixel-averaged sinusoid times the full photon spectrum.
    projected_sr, _ = dblquad(lambda y, x: (1 + x * x + y * y) ** -2, -0.01, 0.01, -0.01, 0.01)

    def integrand(wave, x_m):
        frequency = 1e9 / wave - 2e6
        fringe = np.cos(2 * pi * frequency * x_m) * np.sinc(frequency * 0.0004)
        profile = np.exp(-0.5 * ((wave - 497.6) / 0.3) ** 2)
        return (field.amplitude - field.tilt * profile) * wave * (1 + fringe) / 2

    integrated = f64([quad(integrand, 495, 500, args=(x,))[0] for x in (-0.001, 0, 0.001)])
    photon_scale = 1e-9 * 4e-11 * projected_sr / (PLANCK_J_S * LIGHT_SPEED_M_S)
    return integrated * photon_scale * (0.8 * 0.75 * 0.4 / 3)


def _spectrometer_estimation_case(timing, camera, field, rows):
    sensitivity = predict(timing, AbsorptionField(), instrument=camera).electrons
    charge = predict(timing, field, instrument=camera).electrons
    operator = response(timing, camera, lambda _, i: float(sensitivity[i]))
    continuum, s0 = operator.predict(AbsorptionField(), rows)
    absorption, s1 = operator.predict(AbsorptionField(1.0, 1.0), rows)
    assert not (s0.any() or s1.any())
    jacobian = np.column_stack((continuum, absorption - continuum))
    variances = charge / sensitivity**2  # Poisson charge variance in e⁻², converted to radiance².
    return operator, jacobian, variances, charge


def test_shs_absorption_fit_and_preflight_against_slit():
    # Equal entrance-pupil area, one second per native read, simultaneous columns
    # and identical incident field; each optical system has its own acceptance.
    shs = shs_camera()
    slit = _slit_for_shs_comparison(shs)
    truth = f64([1.2, 0.35])
    field = AbsorptionField(*truth)
    parameters = (StateParameter("continuum", 1), StateParameter("line depth", 0.2))
    rows = np.array([1, 0], dtype=np.intp)
    t = _spectrometer_schedule(shs=True)
    operator, jac, variances, charge = _spectrometer_estimation_case(t, shs, field, rows)
    ref = _shs_reference_charge(field)
    np.testing.assert_allclose(charge, ref, rtol=2e-10)
    for points in (51, 1001):
        wave = np.linspace(495, 500, points, dtype=np.float64)
        density = field.amplitude - field.tilt * np.exp(-0.5 * ((wave - 497.6) / 0.3) ** 2)
        tabulated_charge = predict(t, Table(table(NM, (wave, density))), instrument=shs).electrons
        tol = 2e-5 if points == 51 else 5e-8
        np.testing.assert_allclose(tabulated_charge, ref, rtol=tol)

    rng = NoiselessDraws()
    raw = simulate_reads(
        t,
        shs,
        Pose(),
        field,
        ReadoutLaw(1, 0, 0, 0, 1e9, adc_max_dn_override=1_000_000),
        cast(Any, rng),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert raw.received.all() and rng.means is not None
    np.testing.assert_allclose(rng.means, ref, rtol=2e-10)
    flat = _shs_reference_charge(AbsorptionField())
    np.testing.assert_allclose(operator.sensitivity.electrons_per_unit, flat, rtol=2e-10)
    cal = RadiometricCalibration(
        operator.sensitivity,
        1,
        0,
        0,
        lambda *_: (
            np.zeros_like(variances),
            lambda positions: Covariance.from_variances(variances[positions]),
        ),
    )
    measured = calibrate(replace(raw, received=np.array([True, True, False])), cal)
    selection = select_measurements(replace(measured, response=operator), [1, 2, 0])
    assert isinstance(selection, MeasurementSelection)
    np.testing.assert_array_equal(selection.positions, rows)
    np.testing.assert_array_equal(selection.excluded_positions, [2])
    selected_operator = selection.response
    assert selected_operator is not None and selection.covariance is not None

    def forward(state):
        y, status = selected_operator.predict(AbsorptionField(*state))
        return (y, jac) if not status.any() else None

    result = fit_state(
        selection.y,
        forward,
        selection.covariance,
        parameters,
        f64([1, 0.1]),
        state_step_tolerance=1e-10,
        cost_change_tolerance=1e-10,
        gradient_tolerance=1e-10,
        max_evaluations=12,
        min_correlation_eigenvalue_ratio=0,
    )
    assert isinstance(result, FitSolution)
    quantisation = np.abs(np.linalg.inv(jac)) @ (0.5 / flat[rows])
    assert np.all(np.abs(result.state - truth) <= quantisation + 1e-10)

    # Preflight uses the planned calendars and all rows, with predicted charge
    # setting each instrument's covariance. It never uses the simulated DN.
    precisions = []
    for instrument, timing in ((shs, t), (slit, _spectrometer_schedule(shs=False))):
        _, j, v, _ = _spectrometer_estimation_case(timing, instrument, field, None)
        info = local_information(
            j, Covariance.from_variances(v), parameters, min_correlation_eigenvalue_ratio=0
        )
        assert isinstance(info, LocalInformation) and info.rank == 2 and info.row_count == 3
        scaled = j * f64([1, 0.2])
        np.testing.assert_allclose(info.data_precision, scaled.T @ (scaled / v[:, None]))
        precisions.append(info.data_precision)
    assert not np.allclose(precisions[0], precisions[1])


def test_shs_unassigned_pixel_has_no_optical_signal_or_port_label():
    c = shs_camera(both=True)
    placement = c.fpa.placement()
    gap = (1, 4)
    assert c.instrument.port_at(gap) is None
    with pytest.raises(ValueError, match="not assigned"):
        c.instrument.fringe_pixel(placement, gap)
    fraction = c.instrument.transmittance(
        c.entrance,
        placement,
        gap,
        f64([[0, 0, 1]]),
        f64([0]),
        f64([500]),
        epoch=EPOCH,
        working_dtype=np.float64,
    )
    np.testing.assert_array_equal(fraction, [[0]])
    pixels = np.array([[1, 2], gap, [1, 6]], dtype=np.intp)
    labelled = _spectrometer_schedule(shs=True)
    labelled = replace(
        labelled,
        pixels=replace(labelled.pixels, rc=pixels, port_index=np.array([0, 0, -1], dtype=np.intp)),
    )
    with pytest.raises(ValueError, match="scheduled port"):
        predict(labelled, LinearField(), instrument=c)
    unlabelled = PixelAddresses(
        pixels, ("shs",), np.zeros(3, dtype=np.intp), (), np.full(3, -1, dtype=np.intp)
    )
    charge = predict(replace(labelled, pixels=unlabelled), LinearField(), instrument=c)
    assert not charge.status.any()
    plus, unused, minus = charge.electrons
    assert plus > minus > 0 and unused == 0


@pytest.mark.parametrize("shs", [True, False], ids=["shs", "two-beam"])
def test_repeat_reads_share_shot_noise_with_or_without_port_labels(shs):
    if shs:
        c, pixel = shs_camera(both=True), (1, 2)
    else:
        base = camera()
        port = InterferometerOutputPort(
            row_bounds=(0, 1), column_bounds=(0, 1), optical_axis_rc=(0, 0)
        )
        c = GenericCamera(
            replace(base.entrance, pupil_area_m2=2e-15),
            TwoBeamInterferometer(
                opd_m=0,
                plus_port=port,
                transmission=SpectralCurve(f64([450, 550]), f64([1, 1])),
            ),
            base.fpa,
        )
        pixel = (0, 0)
    t = ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([5, 6], dtype=np.int64),
        pixels=PixelAddresses(
            np.array([pixel, pixel], dtype=np.intp),
            (c.fpa.placement().detector.detector_id,),
            np.zeros(2, dtype=np.intp),
            ("+",),
            np.array([-1, 0], dtype=np.intp),
        ),
        accumulation_bounds_s=f64([[0, 1], [0, 2]]),
        windows=OpticalWindows(f64([[[0, 1]], [[0, 2]]])),
    )
    expected = predict(t, LinearField(), instrument=c).electrons
    np.testing.assert_allclose(expected[1], 2 * expected[0], rtol=1e-12)
    rng = NoiselessDraws()
    raw = simulate_reads(
        t,
        c,
        Pose(),
        LinearField(),
        ReadoutLaw(1, 0, 0, 0, 1e9, adc_max_dn_override=1_000_000),
        cast(Any, rng),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert rng.means is not None and not raw.flags.any()
    np.testing.assert_allclose(rng.means, [expected[0], expected[0]], rtol=1e-12)
    np.testing.assert_array_equal(raw.dn, np.rint(expected[0]) * np.array([1, 2]))


def test_shs_refuses_ambiguous_admission_and_incompatible_port_placement():
    c = shs_camera(both=True)
    shs = c.instrument
    with pytest.raises(ValueError, match="overlap"):
        replace(shs, row_fields=shs.row_fields * 2)
    with pytest.raises(ValueError, match="spectral support"):
        replace(shs, transmission=cast(Any, 0.8))
    with pytest.raises(ValueError, match="nonempty region"):
        SHSPortRegion(row_bounds=(0, 1), column_bounds=(3, 3))
    with pytest.raises(TypeError):
        SHSPortRegion(row_bounds=(0, 1), column_bounds=cast(Any, (0.5, 3)))
    with pytest.raises(ValueError, match="overlap"):
        replace(shs, minus_region=replace(shs.plus_region, column_bounds=(3, 6)))
    with pytest.raises(ValueError, match="same shape"):
        replace(shs, minus_region=replace(shs.plus_region, column_bounds=(5, 7)))
    with pytest.raises(ValueError, match="rows"):
        replace(shs, plus_region=replace(shs.plus_region, row_bounds=(0, 2)))
    with pytest.raises(ValueError, match="outside the detector"):
        replace(
            c, instrument=replace(shs, minus_region=replace(shs.plus_region, column_bounds=(7, 10)))
        )
    extra = DetectorPlacement(Detector("extra", (1, 1), (0.001, 0.001), 1.0), (1.0, 0.0))
    with pytest.raises(ValueError, match="exactly one detector"):
        replace(c, fpa=FocalPlaneArray((*c.fpa.placements, extra)))


@pytest.mark.parametrize(
    "window",
    [
        FieldWindow((0.01, -0.01), (-0.01, 0.01)),
        FieldWindow((-0.01, 0.01), (0.01, 0.01)),
        FieldWindow((-0.01, float("inf")), (-0.01, 0.01)),
        FieldWindow((-0.01, 0.01), (-0.01, 0.01), distance_m=1e-315),
    ],
)
def test_shs_rejects_unresolvable_angular_bounds_at_construction(window):
    with pytest.raises(ValueError, match="field window bounds"):
        replace(shs_camera().instrument, row_fields=(window,))


def _psi_camera(reference, band, paths_m):
    shape = reference.fpa.placement().detector.shape_rc
    rows, cols = (0, shape[0]), (0, shape[1])
    port = InterferometerOutputPort(
        row_bounds=rows, column_bounds=cols, optical_axis_rc=(0, (shape[1] - 1) / 2)
    )
    branch = TwoBeamInterferometer(
        opd_m=SteppedOPD(
            validity=VALIDITY, switch_times_s=(2, 3)[: len(paths_m) - 1], paths_m=paths_m
        ),
        plus_port=port,
        transmission=band,
    )
    channel = InterferometerChannel(
        instrument=branch, row_bounds=rows, column_bounds=cols, pupil_fraction=1
    )
    return replace(reference, instrument=PartiallySampledInterferometer(channels=(channel,)))


def _psi_branch(camera_):
    branch = camera_.instrument.channels[0].instrument
    assert isinstance(branch, TwoBeamInterferometer) and isinstance(branch.opd_m, SteppedOPD)
    return branch, branch.opd_m


def _psi_with_steps(camera_, **changes):
    branch, steps = _psi_branch(camera_)
    channel = replace(
        camera_.instrument.channels[0], instrument=replace(branch, opd_m=replace(steps, **changes))
    )
    return replace(camera_, instrument=replace(camera_.instrument, channels=(channel,)))


@pytest.mark.parametrize("model", ["two-beam", "fabry-perot"])
def test_fringed_charge_checks_for_known_zero_before_partitioning(model):
    t = schedule().select(slice(1, 2))
    base = camera()
    lo, hi = (450, 550) if model == "two-beam" else (400, 2500)
    band = SpectralCurve(f64([lo, hi]), f64([1, 1]))
    if model == "two-beam":
        branch, _ = _psi_branch(_psi_camera(base, band, (0.1,)))
        instrument = replace(branch, opd_m=0.1)
    else:
        instrument = FabryPerotImager(FabryPerotFilter(0.002, 1, 0.95, band), IdealPointImage())
    c = GenericCamera(base.entrance, instrument, base.fpa)

    # The required moving partition exceeds the numerical budget for a lit scene.
    lit = predict(t, Table(table(NM, ([lo, hi], [1, 1]))), instrument=c)
    assert lit.status.tolist() == [PredictionStatus.MISSING_CHARACTERIZATION]
    assert np.isnan(lit.electrons).all()
    for spectrum in ("zero", table(NM, ([lo, hi], [0, 0]))):
        dark = predict(t, Table(spectrum), instrument=c)
        assert dark.status.tolist() == [PredictionStatus.VALID]
        assert dark.electrons.tolist() == [0.0]
    incomplete = predict(t, Table(table(NM, ([lo, 500], [0, 0]))), instrument=c)
    assert incomplete.status.tolist() == [PredictionStatus.OUTSIDE_MODEL]
    assert np.isnan(incomplete.electrons).all()


@pytest.mark.parametrize("case", ["unmodulated", "opaque", "opaque-table", "opaque-entrance"])
def test_psi_does_not_require_a_step_when_its_path_cannot_affect_the_signal(case):
    t = schedule().select(slice(1, 2))
    band = SpectralCurve(f64([450, 550]), f64([1, 1]))
    c = _psi_camera(camera(), band, (250e-9,))
    branch, _ = _psi_branch(c)
    if case == "opaque-entrance":
        c = replace(c, entrance=replace(c.entrance, transmission=0))
    elif case == "unmodulated":
        branch = replace(branch, visibility=0)
    else:
        transmission = 0 if case == "opaque" else SpectralCurve(band.wavelength_nm, f64([0, 0]))
        branch = replace(branch, transmission=transmission)
    channel = replace(c.instrument.channels[0], instrument=branch)
    covered = replace(c, instrument=replace(c.instrument, channels=(channel,)))
    c = _psi_with_steps(covered, validity=TimeInterval(EPOCH, 2, 4))
    ray = f64([[-0.004 / c.entrance.focal_length_m, 0, 1]])
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    area = c.instrument.transmittance(
        c.entrance,
        c.fpa.placement(),
        (0, 0),
        ray,
        f64([0.5]),
        f64([500]),
        epoch=EPOCH,
        working_dtype=np.float64,
    )
    charge = predict(t, LinearField(), instrument=c)
    assert charge.status.tolist() == [PredictionStatus.VALID]
    if case == "unmodulated":
        assert area[0, 0] == pytest.approx(0.5)
        assert charge.electrons[0] > 0
        np.testing.assert_array_equal(
            charge.electrons, predict(t, LinearField(), instrument=covered).electrons
        )
    else:
        assert area[0, 0] == 0
        assert charge.electrons.tolist() == [0.0]


def test_psi_retained_read_uses_its_physical_optics_and_prefix_after_rescheduling():

    base = camera()
    filter_ = OpticalFilter(SpectralCurve(f64([499.99, 500.01]), f64([1, 1])))
    reference = replace(base, instrument=FixedFilterImager(filter_, base.instrument.optical_psf))
    c = _psi_camera(base, filter_.transmission, (0, 250e-9))
    t = schedule().select(np.array([1, 4], dtype=np.int64))
    flat = LinearField()
    truth = predict(t, flat, instrument=reference).electrons
    actual = predict(t, flat, instrument=c).electrons
    assert t.pixels.at(0) == t.pixels.at(1)
    np.testing.assert_allclose(actual[:1], truth[:1], rtol=1e-12)
    assert 0 < actual[1] < 2e-9 * truth[1]
    table_field = Table(table(NM, ([499.99, 500.01], [1, 1])))
    np.testing.assert_allclose(predict(t, table_field, instrument=c).electrons, actual, rtol=1e-6)
    changed = replace(
        t,
        accumulation_bounds_s=f64([[1, 2], [3, 4]]),
        windows=OpticalWindows(f64([[[1, 2]], [[3, 4]]])),
    )

    def unit_sensitivity(*_):
        return 1.0

    y, status = response(t, c, unit_sensitivity).predict(flat, [1])
    moved, moved_status = response(changed, c, unit_sensitivity).predict(flat, [1])
    np.testing.assert_array_equal(moved, y)
    assert moved_status.tolist() == status.tolist() == [0]


PSI_STATE = (StateParameter("continuum", 1), StateParameter("spectral slope", 0.5))
PSI_TRUTH = f64([1.25, 0.35])
PSI_READOUT = ReadoutLaw(2, 17, 10, 0, 1e9, adc_max_dn_override=10_000_000)


class FixedPose(Pose):
    def at(self, t_s):
        return f64([0, 3, 4]), np.eye(3, dtype=np.float64)


@dataclass(frozen=True)
class PsiField(LinearField):
    def spectrum(self, ray, t_s, lambda_nm):
        assert ray.earth_frame == "ITRF"
        np.testing.assert_array_equal(ray.origin_m, [0, 3, 4])
        return self.amplitude + self.tilt * (lambda_nm - 500) / 50


@pytest.fixture(scope="module")
def psi_setup():
    t = ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([90, 41, 22, 75], dtype=np.int64),
        pixels=PixelAddresses(
            np.zeros((4, 2), dtype=np.intp),
            ("chip",),
            np.zeros(4, dtype=np.intp),
            (),
            np.full(4, -1, dtype=np.intp),
        ),
        accumulation_bounds_s=f64([[0, 2], [2, 3], [0, 1], [3, 4]]),
        windows=OpticalWindows(f64([[[0, 2]], [[2, 3]], [[0, 1]], [[3, 4]]])),
    )
    base = camera()
    filter_ = base.instrument.filter
    assert isinstance(filter_, OpticalFilter)
    reference = replace(base, entrance=replace(base.entrance, pupil_area_m2=2.5e-12))
    c = _psi_camera(reference, filter_.transmission, (0, -200e-9))
    # Electrons per unit flat radiance in one unmodulated second, common to all reads.
    sensitivity = float(
        predict(
            t.select(slice(2, 3)), PsiField(), pose=FixedPose(), instrument=reference
        ).electrons[0]
    )
    return t, c, sensitivity


def _psi_spectral_moments(fraction):
    # Independent spectral integral: photon conversion contributes a factor lambda.
    def weighted_photons(wave):
        return wave * fraction(wave)

    return (
        f64(
            [
                quad(weighted_photons, 450, 550)[0],
                quad(lambda w: weighted_photons(w) * (w - 500) / 50, 450, 550)[0],
            ]
        )
        / 50_000
    )


def _psi_reference_jacobian(opd_nm):
    def moments(path_nm):
        return _psi_spectral_moments(lambda wave: np.cos(pi * path_nm / wave) ** 2)

    a, b = moments(0), moments(opd_nm)
    return np.stack((2 * a, b, a, b))


def _psi_predictor(operator):
    lo, ls = operator.predict(PsiField(1, -0.5))
    hi, hs = operator.predict(PsiField(1, 0.5))
    assert (ls == PredictionStatus.VALID).all() and (hs == PredictionStatus.VALID).all()
    jac = np.column_stack(((hi + lo) / 2, hi - lo))

    def forward(state):
        y, status = operator.predict(PsiField(*state))
        return (y, jac) if (status == PredictionStatus.VALID).all() else None

    return forward, jac


def _psi_covariance(y, sensitivity):
    # The later read shares the early read's shot noise. Other reads follow resets.
    mean_e = y * sensitivity + 10 * f64([2, 1, 1, 1])
    cov_e = np.diag(mean_e)
    cov_e[0, 2] = cov_e[2, 0] = mean_e[2]
    return cov_e / sensitivity**2


def test_psi_simulated_l0_and_decoded_dn_fit_on_reordered_native_rows(psi_setup):
    t, c, sensitivity = psi_setup
    oracle_jac = _psi_reference_jacobian(200)
    _, steps = _psi_branch(c)
    nominal_opd = f64([steps.at(t.epoch, s) for s in t.accumulation_bounds_s[:, 0]])
    spectra = ReadSpectralMetadata(t, signed_opd_m=nominal_opd)
    oracle_y = oracle_jac @ PSI_TRUTH
    np.testing.assert_allclose(
        predict(t, PsiField(*PSI_TRUTH), pose=FixedPose(), instrument=c).electrons,
        sensitivity * oracle_y,
        rtol=2e-8,
    )
    model = response(t, c, sensitivity, pose=FixedPose())
    covariance = _psi_covariance(oracle_y, sensitivity)

    def error_model(_, values, valid, background):
        return None, lambda rows: Covariance.from_matrix(covariance[np.ix_(rows, rows)])

    cal = RadiometricCalibration(model.sensitivity, 2, 17, 10, error_model)
    simulated = simulate_reads(
        t,
        c,
        FixedPose(),
        PsiField(*PSI_TRUTH),
        PSI_READOUT,
        np.random.default_rng(42),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert simulated.received.all() and not simulated.flags.any()
    # Independent, noise-free decoded L0 subject only to DN quantization.
    dn = np.rint(17 + (sensitivity * oracle_y + 10 * f64([2, 1, 1, 1])) / 2).astype(np.uint32)
    decoded = DetectorReads(t, dn, np.ones(4, dtype=np.bool_), np.zeros(4, dtype=np.uint32))

    rows = [1, 2, 0]
    # Neither second-march reading is scheduled here.
    omitted = t.select(np.array([2, 0], dtype=np.int64))
    omitted_spectra = ReadSpectralMetadata(omitted, signed_opd_m=nominal_opd[[2, 0]])
    np.testing.assert_array_equal(omitted_spectra.signed_opd_m, [0, 0])
    np.testing.assert_array_equal(omitted.read_ids, [22, 90])
    kept, kept_status = response(omitted, c, sensitivity, pose=FixedPose()).predict(
        PsiField(*PSI_TRUTH)
    )
    np.testing.assert_array_equal(kept_status, PredictionStatus.VALID)
    np.testing.assert_allclose(kept, oracle_y[[2, 0]], rtol=2e-8)

    zero_dn = dn.copy()
    zero_dn[3] = 0
    zero = calibrate(replace(decoded, dn=zero_dn), cal)
    assert zero.valid[3] and zero.status[3] == MeasurementStatus.VALID
    assert zero.values[3] == pytest.approx((-2 * 17 - 10) / sensitivity)

    for raw, noisy in ((decoded, False), (simulated, True)):
        payload = raw.dn.copy()
        payload[3] = 0  # Identical payload to received zero, but no measurement here.
        missing = replace(raw, dn=payload, received=np.array([True, True, True, False]))
        measured = replace(calibrate(missing, cal), response=model)
        assert measured.timing.read_ids[3] == 75
        assert not measured.valid[3] and np.isnan(measured.values[3])
        selected = select_measurements(measured, [1, 3, 2, 0], spectral_metadata=spectra)
        assert isinstance(selected, MeasurementSelection)
        np.testing.assert_array_equal(selected.excluded_positions, [3])
        np.testing.assert_array_equal(selected.excluded_status, [MeasurementStatus.MISSING_READ])
        np.testing.assert_array_equal(selected.positions, rows)
        assert selected.spectral_metadata is spectra and spectra.signed_opd_m is not None
        np.testing.assert_array_equal(spectra.signed_opd_m[selected.positions], [-200e-9, 0, 0])
        np.testing.assert_array_equal(spectra.signed_opd_m[selected.excluded_positions], [-200e-9])
        np.testing.assert_array_equal(t.read_ids[selected.positions], [41, 22, 90])
        np.testing.assert_array_equal(selected.y, measured.values[rows])
        assert selected.response is not None and selected.covariance is not None
        np.testing.assert_array_equal(
            selected.covariance.to_dense(max_bytes=1024), covariance[np.ix_(rows, rows)]
        )
        forward, jac = _psi_predictor(selected.response)
        np.testing.assert_allclose(jac, oracle_jac[rows], rtol=2e-8)
        result = fit_state(
            selected.y,
            forward,
            selected.covariance,
            PSI_STATE,
            f64([0.75, 0]),
            state_step_tolerance=1e-9,
            cost_change_tolerance=1e-9,
            gradient_tolerance=1e-9,
            max_evaluations=12,
            min_correlation_eigenvalue_ratio=0,
        )
        assert isinstance(result, FitSolution) and result.data_rank == 2
        assert result.gauss_newton_covariance is not None
        if noisy:
            sigma = np.sqrt(np.diag(result.gauss_newton_covariance.to_dense(max_bytes=1024)))
            assert (np.abs(result.state - PSI_TRUTH) < 6 * sigma).all()
        else:
            np.testing.assert_allclose(result.state, PSI_TRUTH, rtol=0, atol=1e-4)


def test_psi_local_information_compares_two_opd_choices_without_dn(psi_setup):
    t, c, sensitivity = psi_setup
    # Identical observing time, fixed pose, pupil, detector and state. Only the
    # second stage's OPD changes; each choice has its own shot-noise covariance.
    for path_nm, rank in ((200, 2), (0, 1)):
        option = _psi_with_steps(c, paths_m=(0, path_nm * 1e-9))
        model = response(t, option, sensitivity, pose=FixedPose())
        forward, jac = _psi_predictor(model)
        expected = forward(PSI_TRUTH)
        assert expected is not None
        cov = _psi_covariance(expected[0], sensitivity)
        info = local_information(
            jac,
            Covariance.from_matrix(cov),
            PSI_STATE,
            min_correlation_eigenvalue_ratio=0,
            rank_relative=1e-8,
        )
        assert isinstance(info, LocalInformation) and info.rank == rank and info.row_count == 4
        ref_jac = _psi_reference_jacobian(path_nm)
        ref_cov = _psi_covariance(ref_jac @ PSI_TRUTH, sensitivity)
        scaled = ref_jac * f64([p.scale for p in PSI_STATE])
        np.testing.assert_allclose(
            info.data_precision, scaled.T @ np.linalg.solve(ref_cov, scaled), rtol=2e-8
        )


def test_psi_integrates_each_step_inside_an_open_interval_and_flags_unknown_coverage(psi_setup):
    t, c, sensitivity = psi_setup
    # One midpoint on the unsplit exposure would miss the first step altogether.
    stepped = _psi_with_steps(c, switch_times_s=(0.25,))
    field = PsiField(*PSI_TRUTH)
    row = t.select(slice(2, 3))  # One full open second in the first reset cycle.
    expected = (f64([0.25, 0.75]) @ _psi_reference_jacobian(200)[[2, 1]]) @ PSI_TRUTH
    charge = predict(row, field, pose=FixedPose(), instrument=stepped)
    assert charge.status.tolist() == [PredictionStatus.VALID]
    np.testing.assert_allclose(charge.electrons, sensitivity * expected, rtol=2e-8)

    grid = SpectralGrid(NM, f64([450, 550]))
    acquisition = stepped.acquisition(
        row, FixedPose(), optical_frame=FRAME, time_samples_per_exposure=1
    )
    density = f64([PSI_TRUTH[0] - PSI_TRUTH[1], PSI_TRUTH[0] + PSI_TRUTH[1]])
    seen = []

    def early(t_s):
        seen.append(t_s)
        return density

    def late(t_s):
        seen.append(t_s)
        return 2 * density

    scene = SpectralTimeline(epoch=EPOCH, initial=early, changes=((0.25, early), (0.6, late)))
    prepared = acquisition.prepare_spectral_response(grid, scene=scene)
    charge = prepared.charge(scene)
    expected = (f64([0.25, 0.35 + 2 * 0.4]) @ _psi_reference_jacobian(200)[[2, 1]]) @ PSI_TRUTH
    np.testing.assert_allclose(seen, [0.125, 0.425, 0.8], atol=1e-14, rtol=0)
    np.testing.assert_allclose(charge.electrons, sensitivity * expected, rtol=2e-8)

    # The first midpoint alone would lie in this characterization interval. Coverage
    # of the whole open interval matters, independently of the quadrature nodes.
    unknown = _psi_with_steps(stepped, validity=TimeInterval(EPOCH, 0.1, 4))
    charge = predict(row, field, pose=FixedPose(), instrument=unknown)
    assert charge.status.tolist() == [PredictionStatus.MISSING_CHARACTERIZATION]
    assert np.isnan(charge.electrons).all()


def _three_opd_psi(layout):
    # A narrow field makes the on-axis etalon formula an independent reference to 1e-7.
    fpa = FocalPlaneArray.single(Detector("psi", (1, 3), (1e-5, 1e-5), 1))
    band = SpectralCurve(f64([450, 550]), f64([1, 1]))
    reference = GenericCamera(
        EntranceOptics(0.1, 2e-6, 1), FixedFilterImager(OpticalFilter(band), IdealPointImage()), fpa
    )
    if layout == "stepped":
        paths_nm = (0, 200, 350)
        c = _psi_camera(reference, band, tuple(x * 1e-9 for x in paths_nm))
        pixels = [(0, 1)] * 3
        bounds = f64([[1, 2], [2, 3], [3, 4]])
        oracle = [_psi_spectral_moments(lambda w, x=x: np.cos(pi * x / w) ** 2) for x in paths_nm]
    else:
        reflectivity = 0.45
        paths_nm = (625, 500, 380)  # Round-trip optical paths at normal incidence.
        fractions = (0.25, 0.30, 0.20)
        channels = tuple(
            InterferometerChannel(
                instrument=FabryPerotImager(
                    FabryPerotFilter(x * 0.5e-9, 1, reflectivity, band), IdealPointImage()
                ),
                row_bounds=(0, 1),
                column_bounds=(col, col + 1),
                pupil_fraction=fraction,
                optical_axis_rc=(0, col),
            )
            for col, (x, fraction) in enumerate(zip(paths_nm, fractions, strict=True))
        )
        c = GenericCamera(
            reference.entrance, PartiallySampledInterferometer(channels=channels), fpa
        )
        pixels = [(0, 0), (0, 1), (0, 2)]
        bounds = f64([[1, 2]] * 3)
        scale = 4 * reflectivity / (1 - reflectivity) ** 2
        oracle = [
            fraction
            * _psi_spectral_moments(lambda w, x=x: 1 / (1 + scale * np.sin(pi * x / w) ** 2))
            for x, fraction in zip(paths_nm, fractions, strict=True)
        ]
    t = ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([9, 3, 6], dtype=np.int64),
        pixels=PixelAddresses(
            np.array(pixels, dtype=np.intp),
            ("psi",),
            np.zeros(3, dtype=np.intp),
            ("+",) if layout == "stepped" else (),
            np.full(3, 0 if layout == "stepped" else -1, dtype=np.intp),
        ),
        accumulation_bounds_s=bounds,
        windows=OpticalWindows(bounds[:, None, :]),
    )
    # Use the middle pixel's unmodulated sensitivity at the same nominal field.
    flat = t.select(slice(1, 2))
    flat = replace(
        flat, pixels=replace(flat.pixels, ports=(), port_index=np.array([-1], dtype=np.intp))
    )
    sensitivity = float(
        predict(flat, PsiField(), pose=FixedPose(), instrument=reference).electrons[0]
    )
    return t, c, sensitivity, np.stack(oracle)


@pytest.mark.parametrize("layout", ["stepped", "static-etalons"])
def test_three_opds_on_the_same_field_fit_on_native_reads(layout):
    t, c, sensitivity, oracle = _three_opd_psi(layout)
    # The nominal fields must coincide, not just the spectra of a uniform scene.
    windows = [
        c.instrument.optical_support(
            c.entrance,
            c.fpa.placement(),
            (int(t.pixels.rc[i, 0]), int(t.pixels.rc[i, 1])),
            exposure=TimeInterval(EPOCH, *t.accumulation_bounds_s[i]),
            working_dtype=np.float64,
        ).field_windows
        for i in range(3)
    ]
    assert all(len(group) == 1 for group in windows)
    for (window,) in windows:
        np.testing.assert_allclose(
            (window.x_bounds_m, window.y_bounds_m), [[-5e-6, 5e-6]] * 2, rtol=1e-14, atol=0
        )
        assert window.distance_m == 0.1 and window.spread_xy_m == (0, 0)
    if layout == "stepped":
        mismatch = replace(t, pixels=replace(t.pixels, ports=("-",)))
        with pytest.raises(ValueError, match="scheduled port"):
            predict(mismatch, PsiField(), pose=FixedPose(), instrument=c)

    model = response(t, c, sensitivity, pose=FixedPose())
    raw = simulate_reads(
        t,
        c,
        FixedPose(),
        PsiField(*PSI_TRUTH),
        PSI_READOUT,
        cast(Any, NoiselessDraws()),
        optical_frame=FRAME,
        time_samples_per_exposure=1,
    )
    assert raw.received.all() and not raw.flags.any()
    variance = (sensitivity * (oracle @ PSI_TRUTH) + 10) / sensitivity**2

    def errors(_, values, valid, background):
        return None, lambda rows: Covariance.from_matrix(np.diag(variance[rows]))

    measured = calibrate(raw, RadiometricCalibration(model.sensitivity, 2, 17, 10, errors))
    rows = [2, 0, 1]
    selected = select_measurements(replace(measured, response=model), rows)
    assert isinstance(selected, MeasurementSelection)
    assert selected.response is not None and selected.covariance is not None
    np.testing.assert_array_equal(selected.positions, rows)
    forward, jac = _psi_predictor(selected.response)
    np.testing.assert_allclose(jac, oracle[rows], rtol=3e-7)
    result = fit_state(
        selected.y,
        forward,
        selected.covariance,
        PSI_STATE,
        f64([0.75, 0]),
        state_step_tolerance=1e-9,
        cost_change_tolerance=1e-9,
        gradient_tolerance=1e-9,
        max_evaluations=12,
        min_correlation_eigenvalue_ratio=0,
    )
    assert isinstance(result, FitSolution) and result.data_rank == 2
    np.testing.assert_allclose(result.state, PSI_TRUTH, rtol=0, atol=1e-4)


def test_column_scene_fields_reach_the_same_native_reads():
    from orsia_radiative.column import AtmosphericOptics
    from orsia_radiative.irradiance import SolarIrradianceSpectrum
    from orsia_radiative.solar import ScatteringDiscretization, SolarAngles
    from orsia_scene.radiance import (
        SolarSceneColumn,
        ThermalSceneColumn,
        solar_radiance,
        sum_radiance,
        thermal_radiance,
    )

    points = f64([440, 500, 560])
    optics = AtmosphericOptics(SpectralGrid(NM, points), absorption_depth=f64([[0, 0, 0]]))
    distance = 1.5e11
    column = SolarSceneColumn(optics, SolarAngles(0, 0, 0), distance, f64([0.3, 0.3, 0.3]))
    thermal = ThermalSceneColumn(optics, f64([270]), 2400, f64([1, 1, 1]), 1.0)

    def illuminated(ray, t_s, _waves):
        assert ray.origin_m[0] == t_s and ray.earth_frame == "ITRF"
        return column if t_s < 3 else "zero"

    visible = solar_radiance(
        illuminated,
        SolarIrradianceSpectrum(points, f64([2, 2, 2])),
        reference_distance_m=distance,
        controls=ScatteringDiscretization(max_order=0),
    )
    emission = thermal_radiance(lambda *_: thermal)
    timing = schedule()
    sunlight = predict(timing, visible).electrons
    heat = predict(timing, emission).electrons
    total = predict(timing, sum_radiance((visible, emission))).electrons
    np.testing.assert_allclose(total, sunlight + heat, rtol=2e-15)
    assert sunlight[0] > 0 and sunlight[-1] == 0 and heat[-1] > 0
    assert total[3] == 0
