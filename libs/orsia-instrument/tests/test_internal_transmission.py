"""Verify the shared internal transmission contract across the optical models that use it."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from instrument_acquisition_support import nominal_charge, uniform_plan

from orsia_foundations.curves import SpectralCurve
from orsia_instrument import (
    Detector,
    EntranceOptics,
    FabryPerotFilter,
    FabryPerotImager,
    FieldWindow,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    LinearVariableFilter,
    LinearVariableFilterImager,
    OpticalFilter,
    SlitSpectrometer,
    optical_response,
)
from orsia_instrument.instruments.spatial_heterodyne_spectrometer import (
    SHSPortRegion,
    SpatialHeterodyneSpectrometer,
)

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)


def curve(wavelengths, values):
    return SpectralCurve(
        np.array(wavelengths, dtype=np.float64), np.array(values, dtype=np.float64)
    )


@pytest.fixture(params=["fixed", "lvf", "fabry-perot", "slit", "shs"])
def instrument(request):
    flat = curve([490, 510], [0.75, 0.75])
    psf = IdealPointImage()
    match request.param:
        case "fixed":
            return FixedFilterImager(OpticalFilter(flat), psf)
        case "lvf":
            lvf = LinearVariableFilter(reference_transmission=flat, axis="x", gradient_nm_per_m=100)
            return LinearVariableFilterImager(lvf, psf)
        case "fabry-perot":
            return FabryPerotImager(FabryPerotFilter(4e-6, 1.25, 0.0, flat), psf)
        case "slit":
            return SlitSpectrometer(
                slit_x_bounds_m=(-0.00025, 0.00025),
                slit_y_bounds_m=(-0.001, 0.001),
                reference_detector_rc=(0, 0),
                reference_wavelength_nm=500,
                magnification_xy=(1, 1),
                dispersion_m_per_nm=1e-4,
                optical_psf=psf,
            )
        case "shs":
            return SpatialHeterodyneSpectrometer(
                2e6,
                0.25,
                1,
                (FieldWindow((-0.01, 0.01), (-0.01, 0.01)),),
                flat,
                SHSPortRegion(row_bounds=(0, 1), column_bounds=(0, 1)),
                visibility=0,
            )
        case _:
            raise AssertionError(request.param)


def test_internal_transmission_multiplies_pointwise_response(instrument):
    detector = Detector("native", (1, 1), (0.002, 0.002), 0.5)
    camera = GenericCamera(
        EntranceOptics(1, 0.04, 0.8), instrument, FocalPlaneArray.single(detector)
    )
    kwargs = {
        "epoch": EPOCH,
        "directions_i": np.array([[0, 0, 1]], dtype=np.float64),
        "times_s": np.zeros(1, dtype=np.float64),
        "wavelength_nm": np.array([502, 499.5, 500, 501], dtype=np.float64),
        "working_dtype": np.float32,
    }
    baseline = optical_response(camera, **kwargs)
    assert (baseline > 0).all()
    spectral = curve([499, 500, 501], [0, 1, 0.5])
    for value, expected in ((0.8, np.float32(0.8)), (spectral, [0, 0.5, 1, 0.5]), (0.0, 0.0)):
        configured = replace(camera, instrument=replace(instrument, internal_transmission=value))
        np.testing.assert_allclose(optical_response(configured, **kwargs), baseline * expected)


def test_internal_curve_bounds_and_knots_in_native_charge(instrument):
    detector = Detector("native", (1, 1), (0.002, 0.002), 0.5)
    camera = GenericCamera(
        EntranceOptics(1, 0.04, 0.8), instrument, FocalPlaneArray.single(detector)
    )
    plan = uniform_plan(detector, epoch=EPOCH, first_start_s=0, duration_s=1)
    # The scene covers only the internal transmission band. A symmetric tent has half
    # the charge of a flat unit curve here, including the linear photon conversion in wavelength.
    waves = np.array([499, 501], dtype=np.float64)
    scene = ((waves, np.ones((1, 2), dtype=np.float64)),)

    def charge(value):
        configured = replace(camera, instrument=replace(instrument, internal_transmission=value))
        return nominal_charge(configured, scene, plan).electrons[0]

    flat = charge(curve(waves, [1, 1]))
    assert flat > 0
    assert charge(curve([499, 500, 501], [0, 1, 0])) == pytest.approx(flat / 2, rel=1e-10)
    assert charge(0.0) == 0


@pytest.mark.parametrize("value", [-0.01, np.inf, curve([499, 501], [1.01, 0.5])])
def test_invalid_internal_transmission_is_rejected_at_construction(instrument, value):
    with pytest.raises(ValueError, match="internal transmission"):
        replace(instrument, internal_transmission=value)


def test_internal_table_prepares_knots_at_working_precision(instrument):
    table = curve([499, 500, 501], [0, 1, 0.5])
    configured = replace(instrument, internal_transmission=table)
    entrance = EntranceOptics(1, 0.04, 0.8)
    _, prepared, knots = configured.spectral_calibration(entrance, working_dtype=np.float32)
    prepared_table = prepared.internal_transmission
    assert isinstance(prepared_table, SpectralCurve)
    assert prepared_table.wavelength_nm.dtype == prepared_table.values.dtype == np.float32
    assert any(array is prepared_table.wavelength_nm for array in knots)
    assert configured.internal_transmission is table

    unresolved = replace(instrument, internal_transmission=curve([500, 500 + 1e-6], [0, 1]))
    with pytest.raises(ValueError, match="optical wavelength knots"):
        unresolved.spectral_calibration(entrance, working_dtype=np.float32)
