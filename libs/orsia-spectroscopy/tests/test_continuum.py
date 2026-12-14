"""Replay local MT_CKD coefficients with explicit modelling temperature support."""

import numpy as np
import pytest

from orsia_foundations import SpectralCoordinate, SpectralGrid
from orsia_foundations.constants import BOLTZMANN_J_K
from orsia_spectroscopy import WaterContinuumReference, evaluate_mt_ckd_water_continuum


def test_continuum_uses_temperature_scaled_native_knots_before_interpolation() -> None:
    knots = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float64)
    reference = WaterContinuumReference(
        knots,
        1e-24 * np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        np.full(4, 2e-24, dtype=np.float64),
        np.array([1.0, 2.0, -1.0, 3.0], dtype=np.float64),
        101300.0,
        296.0,
        (220.0, 296.0),
    )
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, np.array([200.0, 225.0, 300.0], dtype=np.float64)
    )
    temperatures = np.array([220.0, 296.0], dtype=np.float64)
    actual = evaluate_mt_ckd_water_continuum(reference, grid, temperature_k=temperatures)
    weights = np.array(
        [[0, 1, 0, 0], [-9 / 128, 111 / 128, 29 / 128, -3 / 128], [0, 0, 1, 0]], dtype=np.float64
    )
    inv_density = (1.380649e-23 * 296.0) / 101300.0
    for i, temperature in enumerate(temperatures):
        stimulated = np.exp(-1.4387752 * knots / temperature)
        conversion = 1e-4 * inv_density * knots * (1 - stimulated) / (1 + stimulated)
        self_knots = (
            conversion
            * reference.self_absco_ref
            * (296 / temperature) ** (reference.self_temperature_exponent)
        )
        np.testing.assert_allclose(actual[0][i], weights @ self_knots, rtol=3e-15, atol=0)
        np.testing.assert_allclose(actual[1][i], weights @ (conversion * 2e-24), rtol=3e-15, atol=0)


def test_continuum_preserves_xint_cancellation_and_stencil_alignment() -> None:
    step = 8192
    knots = step * np.arange(1, 7, dtype=np.float64)
    # Above the large-argument threshold R = nu. These values scale to 9, 1, 0, 0, 0, 0.
    reference = WaterContinuumReference(
        knots,
        np.array([90000.0, 10000.0, 0, 0, 0, 0], dtype=np.float64) / knots,
        np.zeros_like(knots),
        np.zeros_like(knots),
        BOLTZMANN_J_K * 296.0,
        296.0,
        (296.0, 296.0),
    )
    # At the first midpoint the contributions are -9/16 and +9/16.
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, step * np.array([2.0, 2.5, 3, 4.5, 5], dtype=np.float64)
    )
    self_coeff, foreign_coeff = evaluate_mt_ckd_water_continuum(
        reference, grid, temperature_k=np.array([296.0], dtype=np.float64)
    )
    np.testing.assert_array_equal(self_coeff, [[1.0, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(foreign_coeff, np.zeros((1, 5), dtype=np.float64))


@pytest.mark.parametrize("offset", [0.0, 6000.0])
def test_continuum_radiation_small_and_large_argument_limits(offset: float) -> None:
    knots = offset + np.arange(4.0, dtype=np.float64)
    reference = WaterContinuumReference(
        knots,
        np.ones(4, dtype=np.float64),
        np.ones(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        101300.0,
        296.0,
        (296.0, 296.0),
    )
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, knots[1:-1])
    self_coeff, foreign_coeff = evaluate_mt_ckd_water_continuum(
        reference, grid, temperature_k=np.array([296.0], dtype=np.float64)
    )
    rad = grid.points if offset else 1.4387752 * grid.points**2 / (2 * 296.0)
    np.testing.assert_allclose(self_coeff[0], rad * (1e-4 * 1.380649e-23 * 296 / 101300), atol=0)
    np.testing.assert_array_equal(self_coeff, foreign_coeff)


@pytest.mark.parametrize(
    ("coordinate", "points", "temperatures", "message"),
    [
        (SpectralCoordinate.WAVELENGTH_NM, [200, 300], [296], "vacuum wavenumber"),
        (SpectralCoordinate.WAVENUMBER_CM1, [100, 200], [296], "four-knot"),
        (SpectralCoordinate.WAVENUMBER_CM1, [300, 400], [296], "four-knot"),
        (SpectralCoordinate.WAVENUMBER_CM1, [200, 300], [], "nonempty"),
        (SpectralCoordinate.WAVENUMBER_CM1, [200, 300], [310], "declared support"),
        (SpectralCoordinate.WAVENUMBER_CM1, [200, 300], [np.nan], "declared support"),
        (SpectralCoordinate.WAVENUMBER_CM1, [225, 300], [296], "negative or nonfinite"),
    ],
)
def test_continuum_rejects_unsupported_evaluation(
    coordinate: SpectralCoordinate, points: list[float], temperatures: list[float], message: str
) -> None:
    reference = WaterContinuumReference(
        np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        101300.0,
        296.0,
        (285.0, 305.0),
    )
    with pytest.raises(ValueError, match=message):
        evaluate_mt_ckd_water_continuum(
            reference,
            SpectralGrid(coordinate, np.array(points, dtype=np.float64)),
            temperature_k=np.array(temperatures, dtype=np.float64),
        )
