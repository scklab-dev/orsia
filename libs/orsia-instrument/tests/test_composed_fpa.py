"""Verify detector placement and address identity through simulation and decoded L0."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.curves import SpectralCurve
from orsia_instrument import (
    Detector,
    DetectorPlacement,
    EntranceOptics,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    PixelAddress,
    detector_projection,
    optical_response,
)

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
WAVES = np.array([450, 550], dtype=np.float64)
LEFT = PixelAddress("left", 12, 34)
RIGHT = PixelAddress("right", 12, 34)


def _camera():
    left = Detector(
        "left",
        (13, 35),
        (0.001, 0.001),
        0.25,
        full_well_electrons=1e15,
        dark_current_electrons_per_s=1e10,
    )
    right_qe = SpectralCurve(WAVES, np.array([0.5, 0.5], dtype=np.float64))
    right = replace(
        left, detector_id="right", quantum_efficiency=right_qe, dark_current_electrons_per_s=4e10
    )
    fpa = FocalPlaneArray(
        (
            DetectorPlacement(left, (-0.060, -0.012), adc_max_dn=2**16 - 1),
            DetectorPlacement(right, (-0.008, -0.012), adc_max_dn=2**16 - 1),
        )
    )
    return GenericCamera(
        EntranceOptics(1.0, 0.01, 1.0),
        FixedFilterImager(OpticalFilter(1.0), IdealPointImage()),
        fpa,
    )


def test_common_focal_plane_interstice_and_detector_local_queries():
    camera = _camera()
    assert camera.fpa.pixel_at_xy((-0.026, 0)) == LEFT
    assert camera.fpa.pixel_at_xy((0.026, 0)) == RIGHT
    assert camera.fpa.pixel_at_xy((-0.017, 0)) is None
    rays = np.array([[-0.026, 0, 1], [-0.017, 0, 1], [0.026, 0, 1]], dtype=np.float64)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    samples = dict(
        epoch=EPOCH, directions_i=rays, times_s=np.zeros(3, dtype=np.float64), wavelength_nm=WAVES
    )
    left = optical_response(camera, pixel=LEFT, **samples)
    right = optical_response(camera, detector_id="right", **samples)
    assert left[0, 0] > 0 and not left[1:].any()
    assert right[12, 34, 2, 0] == pytest.approx(2 * left[0, 0])
    assert not right[:, :, 1].any()
    with pytest.raises(ValueError, match="detector_id is required"):
        optical_response(camera, **samples)
    with pytest.raises(ValueError, match="not both"):
        optical_response(camera, detector_id="right", pixel=RIGHT, **samples)
    projected = detector_projection(camera, detector_id="right").pixels_to_directions(
        np.array([[12, 34]], dtype=np.float64), np.zeros(1, dtype=np.float64)
    )
    assert projected.valid.item()
    np.testing.assert_allclose(projected.directions_i[0], rays[2])


def test_placement_rejects_overlap_and_resolves_touching_and_dead_edges():
    detector = Detector("a", (1, 2), (1, 1), 1)
    a = DetectorPlacement(detector, (0, 0))
    b = DetectorPlacement(replace(detector, detector_id="b", active_size_xy_m=(0.5, 1)), (2, 0))
    assert FocalPlaneArray((a, b)).pixel_at_xy((1.5, 0)) is None
    assert FocalPlaneArray((a, b)).pixel_at_xy((2.25, 0)) == PixelAddress("b", 0, 0)
    assert FocalPlaneArray((a, b)).pixel_at_xy((0.5, 0)) == PixelAddress("a", 0, 1)
    with pytest.raises(ValueError, match="must not overlap"):
        FocalPlaneArray((a, replace(b, origin_xy_m=(1, 0))))
    with pytest.raises(ValueError, match="unique detector IDs"):
        FocalPlaneArray((a, replace(b, detector=detector)))
    with pytest.raises(ValueError, match="unique detector IDs"):
        FocalPlaneArray(())
    with pytest.raises(ValueError, match="position must be finite"):
        FocalPlaneArray((a, b)).pixel_at_xy((np.nan, 0))
