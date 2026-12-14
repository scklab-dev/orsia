"""Check central projection and the interface to Geometry on a synthetic pose."""

from dataclasses import replace
from datetime import UTC, datetime
from math import atan2, sqrt
from typing import Any, Literal, cast

import numpy as np
import pytest

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.detector_mapping import DetectorCoordinates, OpticalDirections
from orsia_foundations.pose import OpticalFrame
from orsia_foundations.time import TimeInterval
from orsia_geometry.earth.terrain import ElevationGrid, TerrainSurface
from orsia_geometry.geolocation.detector import (
    DetectorProjection,
    detector_to_ground,
    ground_to_detector,
)
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_geometry.geolocation.status import GeolocationStatus
from orsia_instrument import (
    AcquisitionPlan,
    CollectionCycle,
    Detector,
    DetectorSchedule,
    EntranceOptics,
    FabryPerotFilter,
    FabryPerotImager,
    FilterMosaic,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    LinearVariableFilter,
    LinearVariableFilterImager,
    OpticalFilter,
    ScheduledRead,
    SlitSpectrometer,
    detector_projection,
)

CAMERA = GenericCamera(
    EntranceOptics(0.8, 1.0, 1.0),
    FixedFilterImager(OpticalFilter(1.0), IdealPointImage()),
    FocalPlaneArray.single(
        Detector("detector", (3, 4), (0.2, 0.1), 1.0, active_size_xy_m=(0.1, 0.06)),
        optical_axis_rc=(1.0, 1.0),
    ),
)
SLIT_CAMERA = GenericCamera(
    CAMERA.entrance,
    SlitSpectrometer(
        slit_x_bounds_m=(-0.15, 0.15),
        slit_y_bounds_m=(-0.15, 0.15),
        reference_detector_rc=(1.0, 2.5),
        reference_wavelength_nm=500.0,
        magnification_xy=(-1.0, -1.0),
        dispersion_m_per_nm=-0.01,
        optical_psf=IdealPointImage(),
    ),
    CAMERA.fpa,
)


def active_bounds(camera: GenericCamera[FixedFilterImager], pixel_rc: tuple[int, int]):
    return camera.instrument.registered_footprint(camera.fpa.placement(), pixel_rc).bounds_m


def test_axial_off_axis_fractional_edge_and_outside_rays():
    pixels = np.array([[1, 1], [1.5, 2.5], [-0.5, 3.5], [0.5, 4.0], [np.nan, 1]], dtype=np.float64)
    times = np.arange(pixels.shape[0], dtype=np.float64)
    detector = detector_projection(CAMERA)
    projected = detector.pixels_to_directions(pixels, times)
    assert isinstance(projected, OpticalDirections)
    assert projected.valid.dtype == np.bool_
    assert np.array_equal(projected.valid, [True, True, True, False, False])
    rays = projected.directions_i
    assert rays.shape == (5, 3) and rays.dtype == np.float64
    assert np.isnan(rays[3:]).all()
    np.testing.assert_array_equal(rays[0], [0, 0, 1])
    np.testing.assert_allclose(
        rays[1], np.array([0.3, 0.05, 0.8], dtype=np.float64) / sqrt(0.3**2 + 0.05**2 + 0.8**2)
    )
    direction_samples = np.vstack([rays[:3], -rays[0], [1, 0, 0], [0.8, 0, 0.6], rays[0]])
    recovered = detector.directions_to_pixels(
        direction_samples, np.array([0, 1, 2, 3, 4, 5, np.nan], dtype=np.float64)
    )
    assert isinstance(recovered, DetectorCoordinates)
    assert recovered.valid.dtype == np.bool_
    assert np.array_equal(recovered.valid, [True, True, True, False, False, False, False])
    assert recovered.pixels_rc.shape == (7, 2) and recovered.pixels_rc.dtype == np.float64
    np.testing.assert_allclose(recovered.pixels_rc[:3], pixels[:3], atol=1e-14)
    assert np.isnan(recovered.pixels_rc[3:]).all()
    lo, hi = active_bounds(CAMERA, (1, 1))
    np.testing.assert_allclose(lo, [-0.05, -0.03])
    np.testing.assert_allclose(hi, [0.05, 0.03])


def test_projection_inputs_and_ranges():
    detector = detector_projection(CAMERA)
    with pytest.raises(ValueError, match="sample axes"):
        detector.pixels_to_directions(
            np.zeros((2, 2), dtype=np.float64), np.zeros(3, dtype=np.float64)
        )
    with pytest.raises(ValueError, match="sample axes"):
        detector.directions_to_pixels(
            np.zeros((2, 3), dtype=np.float64), cast(Any, np.zeros((2, 1), dtype=np.float64))
        )
    with pytest.raises(ValueError, match="outside the detector"):
        active_bounds(CAMERA, (3, 0))
    with pytest.raises(ValueError, match="cannot be resolved"):
        active_bounds(
            replace(
                CAMERA,
                fpa=FocalPlaneArray.single(
                    CAMERA.fpa.placement().detector, optical_axis_rc=(-1e20, -1e20)
                ),
            ),
            (0, 0),
        )
    with pytest.raises(ValueError, match="finite"):
        replace(
            CAMERA,
            fpa=FocalPlaneArray.single(
                CAMERA.fpa.placement().detector, optical_axis_rc=(0.0, np.inf)
            ),
        )
    with pytest.raises(ValueError, match="omit wavelength_nm"):
        detector_projection(CAMERA, wavelength_nm=510.0)


def test_all_filter_imagers_share_the_same_projection():
    curve = SpectralCurve(np.array([450, 650], dtype=np.float64), np.ones(2, dtype=np.float64))
    pixels = np.array([[1, 1.5]], dtype=np.float64)
    times = np.zeros(1, dtype=np.float64)
    expected = detector_projection(CAMERA).pixels_to_directions(pixels, times).directions_i
    fixed = CAMERA.instrument
    psf = fixed.optical_psf
    lvf = LinearVariableFilter(reference_transmission=curve, axis="x", gradient_nm_per_m=25.0)
    mosaic = FilterMosaic([[OpticalFilter(0.5)] * 2], pixels_per_block_rc=(3, 2))
    for imager in (
        LinearVariableFilterImager(lvf, psf),
        FabryPerotImager(FabryPerotFilter(2e-6, 1.5, 0.6, curve), psf),
        FixedFilterImager(mosaic, psf),
    ):
        camera = GenericCamera(CAMERA.entrance, imager, CAMERA.fpa)
        result = detector_projection(camera).pixels_to_directions(pixels, times)
        assert result.valid.item()
        np.testing.assert_array_equal(result.directions_i, expected)


@pytest.mark.parametrize(("camera", "wave"), [(CAMERA, None), (SLIT_CAMERA, 510.0)])
@pytest.mark.parametrize("terrain", [False, True])
def test_synthetic_equatorial_ground_intercept(monkeypatch, camera, wave, terrain):
    # Equatorial slice is a circle. Aim along [-1, u, 0] and solve the ray quadratic.
    a, height, time = 6378137.0, 400e3, 1.75
    detector: DetectorProjection = detector_projection(camera, wavelength_nm=wave)
    epoch = datetime(2025, 1, 1, tzinfo=UTC)
    calls = []

    optical_to_itrs = np.array([[0.0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)

    def pose_at(times):
        calls.append(times.tolist())
        return (
            np.tile(np.array([a + height, 0, 0], dtype=np.float64), (times.size, 1)),
            np.broadcast_to(optical_to_itrs, (times.size, 3, 3)),
        )

    pose = OpticalPoseModel(
        TimeInterval(epoch, 0, 3), pose_at, optical_frame=OpticalFrame(("x", "y", "z"))
    )
    pixel = np.array([1.0, 1.5], dtype=np.float64)
    u = 0.1 / 0.8
    r = a + height
    surface: TerrainSurface | Literal["ellipsoid"] = "ellipsoid"
    ground_height = 125.0 if terrain else 0.0
    if terrain:
        axis = np.array([-0.1, 0.1], dtype=np.float64)
        grid = ElevationGrid(
            axis,
            axis,
            np.full((2, 2), ground_height, dtype=np.float64),
            height_ceiling_m=ground_height,
        )
        surface = TerrainSurface(grid)
    radius = a + ground_height
    distance = (r - sqrt(r**2 - (1 + u**2) * (r**2 - radius**2))) / (1 + u**2)
    longitude = atan2(u * distance, r - distance)
    location = detector_to_ground(pixel, time, pose_model=pose, detector=detector, surface=surface)
    status = location.status
    coordinates = location.ground_llh
    assert status.item() == GeolocationStatus.OK
    np.testing.assert_allclose(coordinates[:2], [0, longitude], rtol=0, atol=1e-9)
    assert coordinates[2] == pytest.approx(ground_height, abs=0.005 if terrain else 0)
    projection = ground_to_detector(
        0.0, longitude, time, pose_model=pose, detector=detector, surface=surface
    )
    status = projection.status
    recovered = projection.pixels_rc
    assert status.item() == GeolocationStatus.OK
    np.testing.assert_allclose(recovered, pixel, atol=1e-12, rtol=0)
    assert calls == [[time]] * 2


def test_schedule_supplies_both_endpoints_for_ground_projection_of_a_moving_camera(monkeypatch):
    epoch = datetime(2025, 1, 1, tzinfo=UTC)

    def column_cycles(pixel):
        start = 1.0 + 0.25 * pixel.col
        return (
            CollectionCycle(
                pixel=pixel,
                reset_end_s=start,
                reads=(ScheduledRead(read_id=pixel.col, read_time_s=start + 0.5),),
            ),
        )

    timing = AcquisitionPlan(
        epoch=epoch,
        detector=DetectorSchedule.from_windows(
            [("detector", range(1, 2), range(2, -1, -2))],
            column_cycles,
        ),
    ).resolve()
    attitude = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)

    def pose_at(t):
        positions = np.zeros((t.size, 3), dtype=np.float64)
        positions[:, 0] = 6378137.0 + 400e3
        positions[:, 1] = 7000 * t
        return positions, np.broadcast_to(attitude, (t.size, 3, 3))

    pose = OpticalPoseModel(
        TimeInterval(timing.epoch, 0, 3), pose_at, optical_frame=OpticalFrame(("x", "y", "z"))
    )
    # Select physical pixels out of scan order and attach both bounds to each sample.
    pixels = timing.pixels.rc.astype(np.float64)
    options = dict(pose_model=pose, detector=detector_projection(CAMERA))
    location = detector_to_ground(
        pixels[:, None, :].repeat(2, axis=1),
        timing.windows.bounds_s[:, 0],
        surface="ellipsoid",
        **options,
    )
    status = location.status
    contacts = location.ground_llh
    np.testing.assert_array_equal(status, np.full((2, 2), GeolocationStatus.OK, dtype=np.int8))
    assert np.all(contacts[:, 1, 1] > contacts[:, 0, 1])
    for pixel, endpoints, actual in zip(pixels, [[1.5, 2.0], [1.0, 1.5]], contacts, strict=True):
        for instant, point in zip(endpoints, actual, strict=True):
            location = detector_to_ground(pixel, instant, surface="ellipsoid", **options)
            expected = location.ground_llh
            np.testing.assert_allclose(point, expected, rtol=0, atol=1e-9)
