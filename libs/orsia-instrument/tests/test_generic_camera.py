"""Exercise the camera response with optical transport that forms no focal image."""

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pytest

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray, FloatDType
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    DetectorPlacement,
    EntranceOptics,
    FieldWindow,
    FocalPlaneArray,
    GenericCamera,
    OpticalInstrument,
    PixelAddress,
    PixelOpticalSupport,
    detector_projection,
    optical_response,
)

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
ENTRANCE = EntranceOptics(1.0, 0.04, 0.2)
FPA = Detector("split", (1, 2), (0.4, 0.2), 0.5, active_size_xy_m=(0.3, 0.1))
RAYS = np.array([[0.8, 0.0, 0.6], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
TIMES = np.array([0, 1, 2], dtype=np.float64)
WAVES = np.array([500, 400], dtype=np.float64)


class SplitLight:
    """Route photons through a shared field window to two pixels."""

    field = FieldWindow((-2.0, 2.0), (-1.0, 1.0))

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        assert entrance is ENTRANCE
        if fpa.placement().detector.detector_id != "split" or fpa.placement().detector.shape_rc != (
            1,
            2,
        ):
            raise ValueError("optics are registered to the split detector")

    def optical_support(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        exposure: TimeInterval,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        def bands_at(direction_i: FloatArray[Float], epoch: datetime, time_s: float):
            if epoch != EPOCH or not 0 <= time_s <= 2:
                raise ValueError("outside the calibrated time range")
            return () if time_s == 2 else ((500.0, 600.0),)

        return PixelOpticalSupport((self.field,), bands_at)

    def transmittance(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        directions_i: FloatArray[Float],
        times_s: FloatArray[np.float64],
        wavelength_nm: FloatArray[Float],
        *,
        epoch: datetime,
        working_dtype: FloatDType[Float],
    ) -> FloatArray[np.float64]:
        assert epoch == EPOCH
        assert not any(a.flags.writeable for a in (directions_i, times_s, wavelength_nm))
        assert (directions_i[:, 2] > 0).all()
        if (wavelength_nm > 600).any():
            raise ValueError("optical calibration ends at 600 nm")
        assert entrance is ENTRANCE
        row, col = pixel_rc
        assert row == 0
        assert placement.detector.detector_id == "split"
        assert placement.detector.pitch_xy_m == (0.4, 0.2)
        assert placement.detector.active_size_xy_m == (0.3, 0.1)
        x, y, z = directions_i.T
        x0, x1 = self.field.x_bounds_m
        y0, y1 = self.field.y_bounds_m
        admitted = (x0 * z <= x) & (x <= x1 * z) & (y0 * z <= y) & (y <= y1 * z)
        fraction = (1 - 0.5 * times_s) * admitted * (0.25 + 0.25 * col)
        return fraction[:, None] * (wavelength_nm >= 500)


def sample(
    camera: GenericCamera[OpticalInstrument],
    *,
    directions_i: FloatArray[Float] = RAYS,
    wavelength_nm: FloatArray[Float] = WAVES,
    pixel_rc: tuple[int, int] | None = None,
    working_dtype: FloatDType[Float] = np.float64,
) -> FloatArray[np.float64]:
    return optical_response(
        camera,
        epoch=EPOCH,
        directions_i=directions_i,
        times_s=TIMES,
        wavelength_nm=wavelength_nm,
        pixel=None
        if pixel_rc is None
        else PixelAddress(camera.fpa.placement().detector.detector_id, *pixel_rc),
        working_dtype=working_dtype,
    )


def test_non_imaging_instrument_accounts_for_photons_independently_of_qe():
    instrument = SplitLight()
    camera = GenericCamera(
        entrance=ENTRANCE, instrument=instrument, fpa=FocalPlaneArray.single(FPA)
    )
    assert camera.instrument is instrument
    changed = replace(camera, fpa=FocalPlaneArray.single(replace(FPA, quantum_efficiency=1.0)))
    full = sample(changed)
    assert full.shape == (1, 2, 3, 2)
    # The off-axis ray delivers 1/4 and 1/2 of intercepted photons; the second
    # ray sees the same split at half throughput. The camera must not add the
    # objective transmission to this already absolute transport model.
    np.testing.assert_allclose(full[0, :, :, 0], [[0.006, 0.005, 0.0], [0.012, 0.01, 0.0]])
    assert not full[..., 1].any()
    np.testing.assert_allclose(sample(camera), 0.5 * full)
    one = sample(
        camera,
        directions_i=RAYS.astype(np.float32),
        wavelength_nm=WAVES.astype(np.float32),
        pixel_rc=(0, 1),
        working_dtype=np.float32,
    )
    assert one.shape == (3, 2) and one.dtype == np.float64
    np.testing.assert_allclose(one, 0.5 * full[0, 1])
    assert all(a.flags.writeable for a in (RAYS, TIMES, WAVES))


def test_attachment_rejects_uncalibrated_detector_even_with_same_shape():
    with pytest.raises(ValueError, match="registered to the split detector"):
        GenericCamera(
            ENTRANCE, SplitLight(), FocalPlaneArray.single(replace(FPA, detector_id="other"))
        )


def test_detector_projection_rejects_an_instrument_without_built_in_calibration():
    camera = GenericCamera(ENTRANCE, SplitLight(), FocalPlaneArray.single(FPA))
    with pytest.raises(TypeError, match="no built-in detector projection"):
        detector_projection(camera)


def test_unmodelled_wavelengths_are_not_implicit_zeros():
    qe = SpectralCurve(np.array([450, 550], dtype=np.float64), np.ones(2, dtype=np.float64))
    camera = GenericCamera(
        ENTRANCE, SplitLight(), FocalPlaneArray.single(replace(FPA, quantum_efficiency=qe))
    )
    # 400 nm is known dark from the instrument, so it does not need QE coverage.
    assert not sample(camera)[..., 1].any()
    with pytest.raises(ValueError, match="spectral curve support"):
        sample(camera, wavelength_nm=np.array([560], dtype=np.float64))
    with pytest.raises(ValueError, match="calibration ends"):
        sample(camera, wavelength_nm=np.array([610], dtype=np.float64))


@pytest.mark.parametrize(
    ("fraction", "error"),
    [
        (None, "shape.*dtype float64"),
        (np.zeros((1, 2), dtype=np.float64), "shape.*dtype float64"),
        (np.zeros((2, 2), dtype=np.float32), "shape.*dtype float64"),
        (np.full((2, 2), np.nan, dtype=np.float64), "between zero and one"),
        (np.full((2, 2), 1.1, dtype=np.float64), "between zero and one"),
    ],
)
def test_instrument_result_is_validated(fraction, error):
    class InvalidSplit(SplitLight):
        transmittance = cast(Any, lambda *args, **kwargs: fraction)

    with pytest.raises(ValueError, match=error):
        sample(GenericCamera(ENTRANCE, InvalidSplit(), FocalPlaneArray.single(FPA)))
