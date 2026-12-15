"""Check frame products against known detector addresses, signal and geometry."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_foundations.covariance import Covariance
from orsia_foundations.curves import SpectralCurve
from orsia_foundations.pose import OpticalFrame
from orsia_foundations.time import TimeInterval
from orsia_geometry.geolocation.pose import OpticalPoseModel
from orsia_geometry.grids import CenterGrid
from orsia_geometry.sights import FootprintDiscretization
from orsia_geometry.terrain import GroundHitStatus
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FilterMosaic,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
)
from orsia_instrument.calibration import RadiometricCalibration
from orsia_instrument.frames import FrameAcquisition, FrameImager, FrameTelemetry
from orsia_instrument.readout import ReadoutLaw
from orsia_instrument.reads import DetectorReads, MeasurementStatus, ReadFlag, ReadSensitivity

INTERVAL = TimeInterval(datetime(2026, 1, 1, tzinfo=UTC), 0, 0.02)
FRAME = OpticalFrame(("x", "y", "z"))
A = OpticalFilter(1.0, band_id="clear")
B = OpticalFilter(0.25, band_id="dim")


def pose(offset_m=0.0):
    def positions(times):
        xyz = np.array([7e6, offset_m, 0], dtype=np.float64)
        rotation = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
        return np.tile(xyz, (times.size, 1)), np.tile(rotation, (times.size, 1, 1))

    return OpticalPoseModel(INTERVAL, positions, optical_frame=FRAME)


def imager(layout):
    stop = SpectralCurve(np.array([500, 501], dtype=np.float64), np.ones(2, dtype=np.float64))
    detector = Detector("chip", (2, 2), (10e-6, 10e-6), 0.5)
    camera = GenericCamera(
        EntranceOptics(1.0, 0.01, stop),
        FixedFilterImager(layout, IdealPointImage()),
        FocalPlaneArray.single(detector, adc_max_dn=2**24 - 1),
    )
    return FrameImager(camera=camera, optical_frame=FRAME, exposure_duration_s=0.01)


def calibration(timing):
    def errors(raw, values, valid, background):
        bias = np.arange(values.size, dtype=np.float64)
        return bias, lambda positions: Covariance.from_matrix(np.diag(bias[positions] + 1))

    sensitivity = ReadSensitivity.resolve(timing, 2.0, validity=INTERVAL, convention="flat per nm")
    return RadiometricCalibration(sensitivity, 1, 0, 0, error_model=errors)


class FlatField:
    def spectrum(self, ray, t_s, lambda_nm):
        return np.ones_like(lambda_nm)


def test_filter_permutation_moves_dn_and_band_placement_together():
    acquisition = FrameAcquisition(INTERVAL, pose(), ReadoutLaw(1, 0, 0, 0, 1e7))
    for first, second, column in ((A, B, 0), (B, A, 1)):
        mode = imager(FilterMosaic([[first, second]], pixels_per_block_rc=(2, 1)))
        raw = mode.simulate(FlatField(), acquisition, rng=np.random.default_rng(42))
        cal = calibration(raw.reads.timing)
        product = mode.to_l1b(raw, cal, pose(1000))
        assert product.frame_numbers == (0, 1)
        assert product.footprints is None
        assert np.all(product.centers.status == GroundHitStatus.HIT)
        bright = product.bands["clear"]
        dim = product.bands["dim"]
        indices = np.arange(column, 8, 2)
        assert bright.band_id == "clear" and bright.values_rc.shape == (4, 1)
        np.testing.assert_array_equal(bright.values_rc[:, 0], raw.reads.dn[indices] / 2)
        assert np.all(bright.values_rc > 3 * dim.values_rc)
        assert isinstance(bright.placement.grid, CenterGrid) and np.all(
            bright.placement.grid.lon > 0.005
        )
        assert bright.read_projection is not None and bright.response is not None
        np.testing.assert_array_equal(
            bright.read_projection.weights.toarray(), np.eye(8, dtype=np.float64)[indices]
        )
        expected, status = bright.response.predict(FlatField())
        assert not status.any()
        np.testing.assert_allclose(bright.values_rc[:, 0], expected, rtol=0.05)
        assert bright.errors is not None and bright.errors.covariance_provider is not None
        np.testing.assert_array_equal(bright.errors.signed_bias, indices)
        covariance = bright.errors.covariance_provider([3, 0])
        assert covariance is not None
        np.testing.assert_array_equal(
            covariance.to_dense(max_bytes=32), np.diag(indices[[3, 0]] + 1)
        )


def test_decoded_frames_keep_packet_loss_distinct_from_unscheduled_pixels():
    mode = replace(
        imager(A),
        pixels=lambda frame: [(frame, 0), (frame, 1)],
        footprint_sampling=FootprintDiscretization(1e-4, 0.01, 0.1),
    )
    timing = mode.schedule(INTERVAL)
    reads = DetectorReads(
        timing,
        np.array([10, 0, 0, 52], dtype=np.uint32),
        np.array([True, False, True, True]),
        np.array([0, 0, 0, ReadFlag.ADC_HIGH_CLIP], dtype=np.uint32),
    )
    raw = FrameTelemetry(INTERVAL, reads, mode.layout)
    product = mode.to_l1b(raw, calibration(timing), pose())
    image = product.bands["clear"]
    np.testing.assert_array_equal(
        image.values_rc, [[5, np.nan], [np.nan, np.nan], [np.nan, np.nan], [0, np.nan]]
    )
    assert image.status_rc[0, 1] == MeasurementStatus.MISSING_READ
    assert image.status_rc[1, 0] == MeasurementStatus.UNPLACED
    assert image.status_rc[3, 1] == MeasurementStatus.SATURATED
    assert image.flags_rc[3, 1] == ReadFlag.ADC_HIGH_CLIP
    assert image.placement.footprints is not None
    assert image.placement.footprints.contours_at(1)
    assert not image.placement.footprints.contours_at(2)


def test_wrong_mode_schedule_or_units_cannot_relabel_reads():
    def striped(left, right):
        return imager(FilterMosaic([[left, right]], pixels_per_block_rc=(2, 1)))

    with pytest.raises(ValueError, match="unique band_id"):
        striped(A, replace(B, band_id="clear"))
    mode = striped(A, B)
    timing = mode.schedule(INTERVAL)
    zeros = np.zeros(8, dtype=np.uint32)
    raw = FrameTelemetry(
        INTERVAL, DetectorReads(timing, zeros, np.ones(8, dtype=np.bool_), zeros), mode.layout
    )
    cal = calibration(timing)
    with pytest.raises(ValueError, match="mounted filters"):
        striped(B, A).to_l1b(raw, cal, pose())
    with pytest.raises(ValueError, match="frame schedule"):
        replace(mode, exposure_duration_s=0.009).to_l1b(raw, cal, pose())
    with pytest.raises(ValueError, match="radiance"):
        mode.to_l1b(raw, replace(cal, sensitivity=replace(cal.sensitivity, unit="wrong")), pose())
