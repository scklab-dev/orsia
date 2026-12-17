"""Check isolated line profiles, state scaling and shifted wing support."""

from math import exp, pi, sqrt
from typing import Any

import numpy as np
import pytest
from scipy.integrate import quad

from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralGrid
from orsia_radiative.absorption import layer_absorption_optical_depth
from orsia_spectroscopy.cross_sections import evaluate_line_cross_sections
from orsia_spectroscopy.references import (
    LineSpectroscopy,
    PartitionFunctionTable,
    SpectralLineTable,
)


def _reference(
    *, coverage: tuple[float, float] = (998.0, 1002.0), empty: bool = False, species: str = "CO2"
) -> LineSpectroscopy:
    columns = np.array([[1000.0, 2e-24, 120.0, 0.08, 0.16, 0.75, 0.125]], dtype=np.float64).T
    molecule_id = 1 if species == "H2O" else 2
    return LineSpectroscopy(
        GasSpecies(species),
        (SpectralLineTable(molecule_id, 1, coverage, *(columns[:, :0] if empty else columns)),),
        PartitionFunctionTable(
            molecule_id,
            1,
            np.array([250.0, 310.0], dtype=np.float64),
            np.array([4.0, 10.0], dtype=np.float64),
        ),
        7.3e-26,
    )


def test_lorentz_cross_sections_use_shifted_wings_and_explicit_layer_states() -> None:
    points = np.array([999.4, 999.625, 1000.125, 1000.625, 1000.8], dtype=np.float64)
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, points)
    actual = evaluate_line_cross_sections(
        _reference(),
        grid,
        pressure_pa=np.array([101325.0, 50662.5], dtype=np.float64),
        temperature_k=np.array([296.0, 270.0], dtype=np.float64),
        self_fraction=np.array([0.0, 0.25], dtype=np.float64),
        profile="lorentz",
        wing_cutoff_cm1=0.5,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    c2 = 1.4387768775  # cm K
    strength_ratio = (
        (8.6 / 6.0)
        * (exp(-c2 * 120 / 270) / exp(-c2 * 120 / 296))
        * ((1 - exp(-c2 * 1000 / 270)) / (1 - exp(-c2 * 1000 / 296)))
    )
    widths = np.array([0.08, (0.03 + 0.02) * (296 / 270) ** 0.75], dtype=np.float64)[:, None]
    offsets = points - np.array([[1000.125], [1000.0625]], dtype=np.float64)
    expected = (
        np.array([[2e-28], [2e-28 * strength_ratio]], dtype=np.float64)
        * widths
        / (pi * (offsets**2 + widths**2))
    )
    expected[np.abs(offsets) > 0.5] = 0.0
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=0)
    assert actual.shape == (2, 5)
    assert actual.dtype == np.float64


def test_rounded_window_does_not_extend_line_support() -> None:
    points = np.array([1000.125, 1000.625], dtype=np.float64)
    cutoff = float(np.nextafter(0.5, 0.0))
    assert points[0] + cutoff == points[1] and points[1] - points[0] > cutoff
    actual = evaluate_line_cross_sections(
        _reference(),
        SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, points),
        pressure_pa=np.array([101325.0], dtype=np.float64),
        temperature_k=np.array([296.0], dtype=np.float64),
        profile="lorentz",
        wing_cutoff_cm1=cutoff,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    assert actual[0, 0] > 0 and actual[0, 1] == 0


def test_doppler_is_gaussian_and_voigt_matches_an_independent_convolution() -> None:
    p = 1013.25
    centre = 1000.0 + 0.00125
    points = np.array([999.999, 1000.0, centre, 1000.003], dtype=np.float64)
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, points)
    state = dict(
        pressure_pa=np.array([0.0, p], dtype=np.float64),
        temperature_k=np.array([296.0, 296.0], dtype=np.float64),
        wing_cutoff_cm1=0.5,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    doppler = evaluate_line_cross_sections(_reference(), grid, profile="doppler", **state)
    voigt = evaluate_line_cross_sections(_reference(), grid, **state)
    sigma = 1000.0 / 299792458.0 * sqrt(1.380649e-23 * 296.0 / 7.3e-26)
    offsets = points - np.array([[1000.0], [centre]], dtype=np.float64)
    gaussian = np.exp(-0.5 * (offsets / sigma) ** 2) / (sigma * sqrt(2 * pi))
    np.testing.assert_allclose(doppler, 2e-28 * gaussian, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(voigt[0], doppler[0])
    gamma = 0.0008
    for point, actual in zip(offsets[1], voigt[1], strict=True):
        convolution, _ = quad(
            lambda z, point=point: (
                exp(-0.5 * z**2)
                / sqrt(2 * pi)
                * gamma
                / (pi * ((point - z * sigma) ** 2 + gamma**2))
            ),
            -10,
            10,
        )
        assert actual == pytest.approx(2e-28 * convolution, rel=1e-12, abs=0.0)


def test_shifted_wing_coverage_is_distinct_from_a_covered_empty_selection() -> None:
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, np.array([999.9, 1000.1], dtype=np.float64)
    )
    state = dict(
        pressure_pa=np.array([101325.0], dtype=np.float64),
        temperature_k=np.array([296.0], dtype=np.float64),
        wing_cutoff_cm1=0.5,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    with pytest.raises(ValueError, match="incomplete line-centre coverage"):
        evaluate_line_cross_sections(_reference(coverage=(999.4, 1000.6)), grid, **state)
    empty = evaluate_line_cross_sections(_reference(empty=True), grid, **state)
    np.testing.assert_array_equal(empty, np.zeros((1, 2), dtype=np.float64))


def test_local_water_lines_subtract_the_lorentz_pedestal_inside_the_shifted_cutoff() -> None:
    water = _reference(coverage=(940.0, 1060.0), species="H2O")
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1,
        np.array([975.1, 975.125, 999.0, 1000.125, 1001.0, 1025.125, 1025.15], dtype=np.float64),
    )
    state = dict(
        pressure_pa=np.array([101325.0], dtype=np.float64),
        temperature_k=np.array([296.0], dtype=np.float64),
        self_fraction=0.25,
        wing_cutoff_cm1=25.0,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    baseline = evaluate_line_cross_sections(water, grid, **state)[0]
    local = evaluate_line_cross_sections(water, grid, line_convention="mt_ckd_local", **state)[0]
    gamma = 0.10
    pedestal = 2e-28 * gamma / (pi * (25**2 + gamma**2))
    np.testing.assert_allclose(baseline[1:-1] - local[1:-1], pedestal, rtol=3e-11, atol=0)
    np.testing.assert_array_equal(local[[0, -1]], 0.0)
    # A Voigt centre-window boundary is slightly above the Lorentz pedestal.
    assert local[1] > 0 and local[-2] > 0


def test_local_lorentz_cutoff_is_exact_zero_and_composes_with_absorption() -> None:
    water = _reference(coverage=(940.0, 1060.0), species="H2O")
    left, centre, right = 975.125, 1000.125, 1025.125
    points = np.array(
        [
            np.nextafter(left, -np.inf),
            left,
            np.nextafter(left, centre),
            centre,
            np.nextafter(right, centre),
            right,
            np.nextafter(right, np.inf),
        ],
        dtype=np.float64,
    )
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, points)
    local = evaluate_line_cross_sections(
        water,
        grid,
        pressure_pa=np.array([101325.0], dtype=np.float64),
        temperature_k=np.array([296.0], dtype=np.float64),
        profile="lorentz",
        line_convention="mt_ckd_local",
        wing_cutoff_cm1=25.0,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    amount = 1e24
    depth = layer_absorption_optical_depth(
        np.array([[amount]], dtype=np.float64), local[:, None, :]
    )
    np.testing.assert_array_equal(depth[0, [0, 1, 5, 6]], 0.0)
    assert np.all(depth[0, [2, 3, 4]] > 0)
    gamma = 0.08
    expected_centre = amount * 2e-28 * (1 / (pi * gamma) - gamma / (pi * (625 + gamma**2)))
    assert depth[0, 3] == pytest.approx(expected_centre, rel=1e-13, abs=0)


@pytest.mark.parametrize(
    ("species", "change", "message"),
    [
        ("CO2", {}, "require H2O"),
        ("H2O", {"wing_cutoff_cm1": 50.0}, "25 cm"),
        ("H2O", {"profile": "doppler"}, "Voigt or Lorentz"),
        ("H2O", {"line_convention": "another"}, "unsupported line convention"),
    ],
)
def test_local_water_line_convention_rejects_incompatible_models(
    species: str, change: dict[str, Any], message: str
) -> None:
    reference = _reference(coverage=(940.0, 1060.0), species=species)
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, np.array([1000.0, 1001.0], dtype=np.float64)
    )
    state: dict[str, Any] = dict(
        pressure_pa=np.array([101325.0], dtype=np.float64),
        temperature_k=np.array([296.0], dtype=np.float64),
        wing_cutoff_cm1=25.0,
        max_abs_pressure_shift_ref_cm1=0.125,
        line_convention="mt_ckd_local",
    )
    with pytest.raises(ValueError, match=message):
        evaluate_line_cross_sections(reference, grid, **(state | change))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"pressure_pa": np.array([-1.0], dtype=np.float64)},
            "pressure must be finite and nonnegative",
        ),
        (
            {"pressure_pa": np.array([0.0], dtype=np.float64), "profile": "lorentz"},
            "positive layer pressures",
        ),
        (
            {"temperature_k": np.array([296.0, 300.0], dtype=np.float64)},
            "matching nonempty layer vectors",
        ),
        (
            {"temperature_k": np.array([float("nan")], dtype=np.float64)},
            "temperature must be positive and finite",
        ),
        ({"temperature_k": np.array([249.0], dtype=np.float64)}, "partition sums must cover"),
        ({"self_fraction": np.array([0.0, 0.2], dtype=np.float64)}, "match the layer shape"),
        ({"self_fraction": 1.1}, r"self fraction must lie in \[0, 1\]"),
        ({"wing_cutoff_cm1": 0.0}, "wing cutoff must be positive"),
        ({"max_abs_pressure_shift_ref_cm1": -0.01}, "shift bound must be finite and nonnegative"),
        ({"max_abs_pressure_shift_ref_cm1": 0.0}, "exceeds the declared reference pressure-shift"),
    ],
)
def test_invalid_physical_inputs_raise_value_error(change: dict[str, Any], message: str) -> None:
    grid = SpectralGrid(
        SpectralCoordinate.WAVENUMBER_CM1, np.array([999.9, 1000.1], dtype=np.float64)
    )
    state: dict[str, Any] = dict(
        pressure_pa=np.array([101325.0], dtype=np.float64),
        temperature_k=np.array([296.0], dtype=np.float64),
        wing_cutoff_cm1=0.5,
        max_abs_pressure_shift_ref_cm1=0.125,
    )
    with pytest.raises(ValueError, match=message):
        evaluate_line_cross_sections(_reference(), grid, **(state | change))
