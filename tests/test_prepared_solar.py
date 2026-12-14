"""Exercise the same prepared solar model in acquisitions and a coupled retrieval."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from instrument_acquisition_support import _StaticPose, finite_band_camera, uniform_plan

from orsia_foundations.covariance import Covariance
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.radiometry import PupilRay, RadianceStatus
from orsia_foundations.time import TimeInterval
from orsia_geometry.geolocation.paths import LocalSceneFrame, LocalTerrain
from orsia_instrument import (
    Detector,
    FixedFilterImager,
    FocalPlaneArray,
    IdealPointImage,
    OpticalFilter,
)
from orsia_inverse.blocks import BlockFitSolution, BlockProblem, MeasurementBlock, fit_blocks
from orsia_inverse.model import StateParameter
from orsia_radiative.column import AtmosphericOptics
from orsia_radiative.irradiance import SolarIrradianceSpectrum
from orsia_scene.radiance import sample_table, sum_radiance
from orsia_scene.solar import Illumination, LayeredExtinction, PreparedSolarScene
from orsia_scene.surface import SyntheticSurface, lambertian


def _f(values):
    return np.array(values, dtype=np.float64)


_VALID = TimeInterval(datetime(2026, 1, 1, tzinfo=UTC), 0, 1)
_FRAME = LocalSceneFrame(_f([0, 0, 200]), np.diag(_f([1, -1, -1])))
_RAY = PupilRay(_f([0, 0, 0]), _f([0, 0, 1]), "ITRF")
_WAVES = _f([400, 500, 600])
_LAW = _f([0, 1, 2])


def _scene(rho, tau, *, excess=None, dtype=np.float64):
    waves = _WAVES.astype(dtype)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, waves)
    absorption = np.outer(_f([0.25, 0.75]), _LAW * tau).astype(dtype)
    optics = AtmosphericOptics(
        grid, absorption_depth=absorption, rayleigh_depth=np.full_like(absorption, 0.01)
    )
    air = LayeredExtinction(_f([0, 40, 100]), optics, excess=excess)
    table = SolarIrradianceSpectrum(waves, np.full_like(waves, 4 * np.pi))
    sun = Illumination(_f([0, 0, 1]), 2, table, 1)
    surface = SyntheticSurface(waves, np.full_like(waves, rho), lambertian)
    scene = PreparedSolarScene(_FRAME, _VALID, air, surface, sun, 2)
    table.irradiance_per_nm[:] = 0
    absorption[:] = 0
    grid.points[:] = 1
    return scene


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_two_paths_layer_snapshot_and_local_perturbation(dtype):
    def plume(points, time, grid):
        return np.full((len(points), 3), time * 0.001, dtype=grid.points.dtype)

    scene = _scene(0.3, 0.2, excess=plume, dtype=dtype)
    values = scene.spectrum(_RAY, 0.5, _f([600, 400, 600]))
    assert isinstance(values, np.ndarray) and values.dtype == dtype
    np.testing.assert_allclose(
        values, 0.3 * np.exp(-2 * (_f([0.4, 0, 0.4]) + 0.02 + 0.05)), rtol=3e-7
    )
    assert scene.spectrum(_RAY, 1.1, _WAVES) is RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
    assert scene.spectrum(_RAY, 0, _f([601])) is RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    missing = _scene(0.3, 0.2, excess=lambda *_: RadianceStatus.MISSING_ATMOSPHERE)
    assert missing.spectrum(_RAY, 0, _WAVES) is RadianceStatus.MISSING_ATMOSPHERE
    short = SyntheticSurface(
        _WAVES, np.ones_like(_WAVES), lambertian, TimeInterval(_VALID.epoch, 0, 0.1)
    )
    with pytest.raises(ValueError, match="validity"):
        replace(scene, surface=short)
    with pytest.raises(ValueError, match="solar irradiance"):
        replace(
            scene,
            sun=replace(scene.sun, spectrum=SolarIrradianceSpectrum(_f([440, 550]), _f([1, 1]))),
        )


def test_relief_support_and_direct_shadow():
    scene = _scene(0.2, 0)
    relief = LocalTerrain(_f([-2, 1]), _f([-1, 1]), _f([[0, 0], [0, 0]]), 1)
    terrain = replace(scene, terrain=relief)
    np.testing.assert_allclose(terrain.spectrum(_RAY, 0, _WAVES), 0.2 * np.exp(-0.04))
    miss = PupilRay(_f([10, 0, 0]), _RAY.unit_direction, "ITRF")
    assert terrain.spectrum(miss, 0, _WAVES) is RadianceStatus.MISSING_SURFACE
    dark = replace(scene, sun=replace(scene.sun, direction=_f([0, 0, -1])))
    np.testing.assert_array_equal(dark.spectrum(_RAY, 0, _WAVES), np.zeros_like(_WAVES))


def test_two_instruments_one_scene():
    scene = _scene(0.4, 0)
    detector = Detector("D", (1, 1), (12e-6, 12e-6), 0.9)
    camera = finite_band_camera(FocalPlaneArray.single(detector))
    timing = uniform_plan(detector, epoch=_VALID.epoch, first_start_s=0, duration_s=1).resolve()
    pose = _StaticPose(_VALID)

    def acquire(interval):
        band = SpectralCurve(_f(interval), _f([1, 1]))
        imager = FixedFilterImager(OpticalFilter(band), IdealPointImage())
        instrument = replace(camera, instrument=imager)
        acquisition = instrument.acquisition(
            timing, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1
        )
        return acquisition.charge(scene, sampling="midpoint").electrons[0]

    # Flat radiance, equal widths and QE: photon counts scale with the mean wavelength.
    blue, red = acquire([410, 470]), acquire([530, 590])
    assert blue > 0
    np.testing.assert_allclose(red / blue, 560 / 440, rtol=1e-10)


@pytest.mark.parametrize("sampling", ["integrated", "midpoint"])
def test_native_absorption_survives_integration_and_addition(sampling):
    detector = Detector("D", (1, 1), (12e-6, 12e-6), 0.9)
    camera = finite_band_camera(FocalPlaneArray.single(detector))
    band = SpectralCurve(_f([450, 550]), _f([1, 1]))
    camera = replace(camera, instrument=FixedFilterImager(OpticalFilter(band), IdealPointImage()))
    timing = uniform_plan(detector, epoch=_VALID.epoch, first_start_s=0, duration_s=1).resolve()
    pose = _StaticPose(_VALID)
    acquisition = camera.acquisition(
        timing, pose, optical_frame=pose.optical_frame, time_samples_per_exposure=1
    )

    def signal(field):
        charge = acquisition.charge(field, sampling=sampling)
        assert charge.valid[0]
        return charge.electrons[0]

    flat = _scene(0.4, 0)
    waves = _f([400, 496, 500, 504, 600])
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, waves)
    optics = AtmosphericOptics(grid, absorption_depth=np.full((1, 5), 0.02, dtype=np.float64))
    dip = SyntheticSurface(waves, _f([0.4, 0.4, 0, 0.4, 0.4]), lambertian)
    line = replace(flat, atmosphere=LayeredExtinction(_f([0, 100]), optics), surface=dip)
    # Symmetry about 500 nm cancels the slope of the photon conversion factor.
    reference = signal(flat)
    np.testing.assert_allclose(signal(line) / reference, 1 - 4 / 100, rtol=1e-10)
    combined = sum_radiance((sum_radiance((sample_table(line),)), flat))
    np.testing.assert_allclose(signal(combined) / reference, 1.96, rtol=1e-10)

    # The gap is narrower than the spacing of the optical quadrature nodes.
    segmented = SpectralGrid(grid.coordinate, waves, breaks=(2,))
    partial = AtmosphericOptics(segmented, absorption_depth=optics.absorption_depth)
    gap = replace(line, atmosphere=LayeredExtinction(_f([0, 100]), partial))
    assert not acquisition.charge(sum_radiance((flat, gap)), sampling=sampling).valid[0]


def test_retrieve_local_reflectances_and_shared_depth_with_simulation_model():
    def predict(x):
        rho, tau = x
        spectrum = _scene(rho, tau).spectrum(_RAY, 0, _WAVES)
        if isinstance(spectrum, RadianceStatus):
            return None
        return spectrum, np.column_stack((spectrum / rho, -2 * _LAW * spectrum))

    observations = [_scene(rho, 0.2).spectrum(_RAY, 0, _WAVES) for rho in (0.25, 0.5)]
    covariance = Covariance.from_variances(_f([1e-4] * 3))
    blocks = tuple(
        MeasurementBlock(str(i), y, covariance, (i, 2), predict)
        for i, y in enumerate(observations)
        if isinstance(y, np.ndarray)
    )
    assert len(blocks) == 2
    parameters = (StateParameter("1", 0.1, 0.01, 1),) * 3
    result = fit_blocks(BlockProblem(blocks, parameters, _f([0.2, 0.3, 0.1]), (2,)))
    assert isinstance(result, BlockFitSolution)
    np.testing.assert_allclose(result.state, [0.25, 0.5, 0.2], atol=1e-8)
