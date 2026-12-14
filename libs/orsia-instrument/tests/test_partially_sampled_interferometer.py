"""Verify pointwise PSI response, temporal support and characterization bounds."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FocalPlaneArray,
    GenericCamera,
    InterferometerChannel,
    InterferometerOutputPort,
    PartiallySampledInterferometer,
    SteppedOPD,
    TwoBeamInterferometer,
)
from orsia_instrument.instruments.optical_instrument import OpticalCoverageError

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
VALIDITY = TimeInterval(EPOCH, 0, 3)
STEPS = SteppedOPD(validity=VALIDITY, switch_times_s=(1, 2), paths_m=(0, -250e-9, 500e-9))
ENTRANCE = EntranceOptics(0.1, 0.04, 1)
FPA = FocalPlaneArray.single(Detector("psi", (1, 1), (0.001, 0.001), 1))
PLUS = InterferometerOutputPort(row_bounds=(0, 1), column_bounds=(0, 1), optical_axis_rc=(0, 0))
STEPPED = InterferometerChannel(
    instrument=TwoBeamInterferometer(opd_m=STEPS, plus_port=PLUS),
    row_bounds=(0, 1),
    column_bounds=(0, 1),
    pupil_fraction=1,
)


def test_pointwise_path_uses_query_time_and_new_state_at_switch():
    model = PartiallySampledInterferometer(channels=(STEPPED,))
    times = np.array([3, 1, 0, 2, 1, 0.9], dtype=np.float64)
    rays = np.broadcast_to(np.array([0, 0, 1], dtype=np.float64), (times.size, 3))

    def photon_fraction(epoch=EPOCH):
        return model.transmittance(
            ENTRANCE,
            FPA.placement(),
            (0, 0),
            rays,
            times,
            np.array([500], dtype=np.float64),
            epoch=epoch,
            working_dtype=np.float64,
        )

    np.testing.assert_array_equal(photon_fraction()[:, 0], [1, 0, 1, 1, 0, 1])
    assert STEPS.at(EPOCH, 1) == -250e-9
    with pytest.raises(OpticalCoverageError, match="not characterized"):
        photon_fraction(EPOCH + timedelta(days=1))
    with pytest.raises(OpticalCoverageError, match="not characterized"):
        STEPS.at(EPOCH, -0.1)
    with pytest.raises(ValueError, match="finite"):
        STEPS.at(EPOCH, np.nan)


def test_support_uses_only_interior_time_knots_and_path_specific_spectral_knots():
    model = PartiallySampledInterferometer(channels=(STEPPED,))
    support = model.optical_support(
        ENTRANCE,
        FPA.placement(),
        (0, 0),
        exposure=TimeInterval(EPOCH, 1, 3),
        working_dtype=np.float64,
    )
    assert support.time_knots_s == (2,)
    knots_at = support.spectral_knots_nm
    assert knots_at is not None
    ray = np.array([0, 0, 1], dtype=np.float64)
    bands = ((450.0, 550.0),)
    assert knots_at(ray, EPOCH, 0, bands).size == 0
    np.testing.assert_allclose(knots_at(ray, EPOCH, 2, bands), [500], rtol=1e-14)


def test_path_law_rejects_ambiguous_or_unusable_calibration():
    with pytest.raises(ValueError, match="initial path"):
        replace(STEPS, paths_m=(0,))
    with pytest.raises(ValueError, match="strictly increasing inside validity"):
        replace(STEPS, switch_times_s=(0, 2))
    with pytest.raises(ValueError, match="strictly increasing inside validity"):
        replace(STEPS, switch_times_s=(1, 1))
    with pytest.raises(ValueError, match="finite in nm"):
        replace(STEPS, paths_m=(0, 1e308, 0))


def test_channel_regions_and_entrance_flux_must_be_unambiguous():
    half = replace(STEPPED, pupil_fraction=0.5)
    with pytest.raises(ValueError, match="total pupil fraction"):
        PartiallySampledInterferometer(channels=(STEPPED, half))
    with pytest.raises(ValueError, match="must not overlap"):
        PartiallySampledInterferometer(channels=(half, half))
    outside = replace(half, column_bounds=(1, 2))
    with pytest.raises(ValueError, match="outside the detector"):
        GenericCamera(ENTRANCE, PartiallySampledInterferometer(channels=(half, outside)), FPA)


def test_gap_is_dark_and_has_no_port_or_support():
    fpa = FocalPlaneArray.single(Detector("psi", (1, 2), (0.001, 0.001), 1))
    model = GenericCamera(
        ENTRANCE, PartiallySampledInterferometer(channels=(STEPPED,)), fpa
    ).instrument
    assert model.port_at((0, 0)) == "+"
    assert model.port_at((0, 1)) is None
    support = model.optical_support(
        ENTRANCE, fpa.placement(), (0, 1), exposure=VALIDITY, working_dtype=np.float64
    )
    assert support.field_windows == () and support.spectral_bands_nm == ()
    result = model.transmittance(
        ENTRANCE,
        fpa.placement(),
        (0, 1),
        np.array([[0, 0, 1]], dtype=np.float64),
        np.array([4], dtype=np.float64),  # Outside the installed branch's characterization.
        np.array([500], dtype=np.float64),
        epoch=EPOCH,
        working_dtype=np.float64,
    )
    np.testing.assert_array_equal(result, [[0]])


def test_spectral_preparation_keeps_the_shared_objective_and_complementary_port_flux():
    def constant_band(lo, hi, fraction):
        return SpectralCurve(
            np.array([lo, hi], dtype=np.float64), np.full(2, fraction, dtype=np.float64)
        )

    entrance = replace(ENTRANCE, transmission=constant_band(460, 540, 0.8))
    fpa = FocalPlaneArray.single(Detector("psi", (1, 2), (0.001, 0.001), 1))
    minus = replace(PLUS, column_bounds=(1, 2), optical_axis_rc=(0, 1))
    branch = TwoBeamInterferometer(
        opd_m=STEPS, plus_port=PLUS, minus_port=minus, transmission=constant_band(450, 550, 0.5)
    )
    channel = replace(STEPPED, instrument=branch, column_bounds=(0, 2))
    model = PartiallySampledInterferometer(channels=(channel,))
    compiled_entrance, compiled, knots = model.spectral_calibration(
        entrance, working_dtype=np.float32
    )
    assert compiled is not model and compiled_entrance is not entrance
    assert all(group.dtype == np.float32 for group in knots)
    np.testing.assert_array_equal(np.unique(np.concatenate(knots)), [450, 460, 540, 550])
    assert isinstance(entrance.transmission, SpectralCurve)
    assert entrance.transmission.wavelength_nm.dtype == np.float64
    total = sum(
        compiled.transmittance(
            compiled_entrance,
            fpa.placement(),
            (0, col),
            np.array([[0, 0, 1]] * 3, dtype=np.float32),
            np.array([0, 1, 2], dtype=np.float64),
            np.array([450, 500, 550], dtype=np.float32),
            epoch=EPOCH,
            working_dtype=np.float32,
        )
        for col in range(2)
    )
    np.testing.assert_allclose(total, [[0, 0.4, 0]] * 3, rtol=1e-7, atol=0)
