"""Check centre sampling against native integration on complete and mixed reset cycles."""

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pytest
from instrument_acquisition_support import _StaticPose, _TabulatedField, finite_band_camera

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.image import PixelAddresses
from orsia_foundations.radiometry import (
    PredictionStatus,
    PupilTimeBreaks,
    RadianceSegment,
    RadianceStatus,
    TabulatedRadianceSpectrum,
)
from orsia_foundations.time import TimeInterval
from orsia_foundations.timebase import OpticalWindows
from orsia_instrument import (
    Detector,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    LinearVariableFilter,
    LinearVariableFilterImager,
    SlitSpectrometer,
)
from orsia_instrument.readout import ReadoutLaw
from orsia_instrument.scheduling import ReadSchedule

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
CAMERA = finite_band_camera(FocalPlaneArray.single(Detector("chip", (1, 2), (0.008, 0.008), 0.9)))


class Scan(_StaticPose):
    def at(self, t_s):
        return np.array([t_s, 3, 4], dtype=np.float64), np.array(
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64
        )


def schedule():
    # The first two reads share a reset, in reverse order and with different port labels.
    return ReadSchedule(
        epoch=EPOCH,
        read_ids=np.array([9, 6, 8, 10, 11], dtype=np.int64),
        pixels=PixelAddresses(
            np.array([[0, 1]] * 5, dtype=np.intp),
            ("chip",),
            np.zeros(5, dtype=np.intp),
            ("port",),
            np.array([0, -1, -1, -1, -1], dtype=np.intp),
        ),
        accumulation_bounds_s=np.array([[0, 2], [0, 1], [2, 6], [6, 9], [9, 10]], dtype=np.float64),
        windows=OpticalWindows(
            np.array(
                [
                    [[0, 2], [2, 2]],
                    [[0, 1], [1, 1]],
                    [[3, 3.5], [3.5, 5]],
                    [[6, 7], [8, 9]],
                    [[9, 9], [9, 9]],
                ],
                dtype=np.float64,
            ),
            np.array([[1, 0], [1, 0], [0.5, 0.5], [1, 1], [0, 0]], dtype=np.float64),
        ),
    )


def acquisition(timing, camera=CAMERA, *, stop=10, step=0.021):
    pose = Scan(TimeInterval(EPOCH, 0, stop))
    return camera.acquisition(
        timing,
        pose,
        optical_frame=pose.optical_frame,
        time_samples_per_exposure=2,
        max_ray_slope_step=step,
    )


class Dimming:
    time_breaks = PupilTimeBreaks(EPOCH, (0.25, 1.25, 3.5))

    def __init__(self):
        self.samples = []

    def spectrum(self, ray, t_s, lambda_nm):
        self.samples.append((ray, t_s))
        value = 10 if t_s < 0.25 else 2 if t_s < 1.25 else 1 if t_s < 3.5 else 0
        return np.full_like(lambda_nm, value * 1e-11)


def test_mixed_cycles_integrate_both_reads_of_dimming_scene_and_multiple_openings():
    acq = acquisition(schedule())
    scene = Dimming()
    reference = acq.charge(scene)
    expected_times = [t for _, t in scene.samples if t < 2 or t > 6]
    scene.samples.clear()
    result = acq.charge(scene, sampling="midpoint")
    assert result.valid.all()
    assert [t for _, t in scene.samples if t < 2 or t > 6] == expected_times
    np.testing.assert_array_equal(result.electrons[[0, 1, 3, 4]], reference.electrons[[0, 1, 3, 4]])
    late, early, single, _, closed = result.electrons
    assert late > early > 0 and closed == 0
    assert single == 0 < reference.electrons[2]
    # The single opening is [3, 5] despite the split in storage and the break at 3.5.
    [(ray, time)] = [(ray, t) for ray, t in scene.samples if 2 <= t <= 6]
    assert time == 4
    np.testing.assert_array_equal(ray.origin_m, [4, 3, 4])
    np.testing.assert_allclose(
        ray.unit_direction, np.array([0, 0.02, 1], dtype=np.float64) / np.hypot(1, 0.02)
    )

    scene.samples.clear()
    law = ReadoutLaw(1, 0, 0, 0, 1e7, adc_max_dn_override=65535)
    reads = acq.simulate_reads(scene, law, np.random.default_rng(7), sampling="midpoint")
    assert [t for _, t in scene.samples if 2 <= t <= 6] == [4]
    assert reads.dn[0] >= reads.dn[1] and reads.dn[2] == 0


def test_stationary_spectrum_matches_integral_and_prepared_response():
    acq = acquisition(schedule().select(slice(2, 3)), step=None)
    points = np.array([450, 480, 550], dtype=np.float32)
    density = np.array([1, 2, 3], dtype=np.float32) * np.float32(1e-11)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, points)
    table = TabulatedRadianceSpectrum(grid.coordinate, (RadianceSegment(points, density),))
    calls = []

    class Uniform:
        def tabulated_spectrum(self, ray, t_s):
            calls.append(t_s)
            return table

    result = acq.charge(Uniform(), sampling="midpoint")
    assert calls == [4] and result.electrons[0] > 0
    prepared = acq.prepare_spectral_response(grid).charge(density)
    np.testing.assert_allclose(result.electrons, prepared.electrons, rtol=1e-12)
    np.testing.assert_allclose(result.electrons, acq.charge(Uniform()).electrons, rtol=1e-6)


def test_midpoint_preserves_one_sided_edges_and_reports_missing_support():
    timing = schedule().select(slice(2, 3))
    acq = acquisition(timing)
    left = RadianceSegment(np.array([450, 500], dtype=np.float64), np.ones(2, dtype=np.float64))
    right = RadianceSegment(np.array([500, 550], dtype=np.float64), np.zeros(2, dtype=np.float64))
    table = TabulatedRadianceSpectrum(SpectralCoordinate.WAVELENGTH_NM, (left, right))
    scene = _TabulatedField(table)
    result = acq.charge(scene, sampling="midpoint")
    np.testing.assert_allclose(result.electrons, acq.charge(scene).electrons, rtol=1e-12)
    partial = acq.charge(_TabulatedField(replace(table, segments=(left,))), sampling="midpoint")
    assert partial.status[0] == PredictionStatus.OUTSIDE_MODEL and np.isnan(partial.electrons[0])
    # A valid midpoint pose cannot substitute for coverage of the full opening.
    unavailable = acquisition(timing, stop=4.5).charge(scene, sampling="midpoint")
    assert unavailable.status[0] == PredictionStatus.MISSING_POSE
    with pytest.raises(ValueError, match="sampling"):
        acq.charge(scene, sampling=cast(Any, "unknown"))


def test_transition_and_unavailable_centre():
    acq = acquisition(schedule().select(slice(2, 3)))

    class Step:
        time_breaks = PupilTimeBreaks(EPOCH, (3.5,))

        def spectrum(self, ray, t_s, lambda_nm):
            return np.full_like(lambda_nm, 1e-11 if t_s < 3.5 else 3e-11)

    class Missing:
        def tabulated_spectrum(self, ray, t_s):
            return RadianceStatus.MISSING_SURFACE

    reference = acq.charge(Step())
    midpoint = acq.charge(Step(), sampling="midpoint")
    assert reference.electrons[0] > 0
    # The first quarter is dim. The midpoint applies the bright spectrum throughout.
    np.testing.assert_allclose(midpoint.electrons, reference.electrons * 3 / 2.5, rtol=1e-12)
    assert acq.charge(Missing(), sampling="midpoint").status[0] == PredictionStatus.MISSING_FIELD


@pytest.mark.parametrize(
    "instrument",
    [
        SlitSpectrometer(
            slit_x_bounds_m=(-0.004, 0.004),
            slit_y_bounds_m=(-0.004, 0.004),
            reference_detector_rc=(0, 1),
            reference_wavelength_nm=500,
            magnification_xy=(1, 1),
            dispersion_m_per_nm=1e-4,
            optical_psf=IdealPointImage(),
        ),
        LinearVariableFilterImager(
            LinearVariableFilter(
                reference_transmission=SpectralCurve(
                    np.array([470, 530], dtype=np.float64), np.ones(2, dtype=np.float64)
                ),
                axis="x",
                gradient_nm_per_m=100,
            ),
            IdealPointImage(),
        ),
    ],
)
def test_dispersive_projection_or_moving_pointwise_knots_retain_integration(instrument):
    camera = GenericCamera(CAMERA.entrance, instrument, CAMERA.fpa)
    acq = acquisition(schedule().select(slice(2, 3)), camera)
    scene = Dimming()
    reference = acq.charge(scene)
    assert reference.electrons[0] > 0
    result = acq.charge(scene, sampling="midpoint")
    np.testing.assert_array_equal(result.electrons, reference.electrons)
