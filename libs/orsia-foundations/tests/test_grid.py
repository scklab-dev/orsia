from typing import cast

import numpy as np
import pytest

from orsia_foundations import (
    SpectralCoordinate,
    SpectralCoverage,
    SpectralGrid,
    convert_density,
    convert_spectral_coverage,
    convert_spectral_grid,
    convert_transmission,
)

NM = SpectralCoordinate.WAVELENGTH_NM
CM1 = SpectralCoordinate.WAVENUMBER_CM1


def test_grid_integrates_an_affine_function_on_irregular_segments():
    points_nm = np.array([1020.0, 1030.0, 1050.0, 1100.0, 1140.0], dtype=np.float64)
    grid = SpectralGrid(NM, points_nm, breaks=(3,))
    affine = (points_nm - 1060) / 10

    assert grid.intervals == ((1020.0, 1050.0), (1100.0, 1140.0))
    np.testing.assert_array_equal(grid.integration_weights, [5.0, 15.0, 10.0, 20.0, 20.0])
    # Exact interval widths times endpoint averages: 30*(-2.5) + 40*6.
    assert grid.integrate(affine) == 165.0


def test_grid_keeps_its_points_when_the_input_buffer_is_reused():
    points = np.array([1000.0, 1050.0, 1200.0], dtype=np.float64)
    grid = SpectralGrid(NM, points)

    points[0] = 900.0
    np.testing.assert_array_equal(grid.points, [1000.0, 1050.0, 1200.0])


def test_physical_coverage_samples_and_quadrature_are_independent():
    points = np.array([1000.0, 1200.0, 1500.0, 2000.0], dtype=np.float64)
    coverage = SpectralCoverage(NM, ((900.0, 1100.0), (1400.0, 2100.0)))
    original = SpectralGrid(NM, points)
    declared = SpectralGrid(NM, points, coverage=coverage)
    split = SpectralGrid(NM, points, breaks=(2,), coverage=coverage)

    assert original.coverage == SpectralCoverage(NM, None)
    assert declared.coverage is coverage
    assert declared.intervals == ((1000, 2000),)
    assert original.has_same_points(declared) and original.has_same_points(split)
    assert not original.has_same_points(SpectralGrid(CM1, points))
    assert not original.has_same_points(SpectralGrid(NM, points + 1))
    np.testing.assert_array_equal(declared.integration_weights, original.integration_weights)
    assert split.integrate(np.ones(points.size, dtype=np.float64)) == 700.0


def test_coverage_requires_closed_containment_without_crossing_gaps():
    domain = SpectralCoverage(NM, ((1000, 1200), (1500, 2000)))
    assert domain.covers(domain)
    assert domain.covers(SpectralCoverage(NM, ((1010, 1200), (1500, 1600))))
    assert not domain.covers(SpectralCoverage(NM, ((1200, 1500),)))
    assert not domain.covers(SpectralCoverage(NM, ((999, 1200),)))
    unknown = SpectralCoverage(NM, None)
    assert not unknown.covers(domain) and not domain.covers(unknown)
    with pytest.raises(ValueError, match="coordinates must match"):
        domain.covers(SpectralCoverage(CM1, None))


@pytest.mark.parametrize(
    "intervals",
    [
        (),
        ((0, 10),),
        ((10, np.inf),),
        ((10, 10),),
        ((np.nan, 10),),
        ((20, 30), (10, 15)),
        ((10, 20), (19, 30)),
        ((10, 20), (20, 30)),
    ],
)
def test_coverage_requires_positive_finite_ordered_intervals(intervals):
    with pytest.raises(ValueError, match="coverage"):
        SpectralCoverage(NM, intervals)


def test_grid_requires_coverage_in_its_own_coordinate():
    with pytest.raises(ValueError, match="coverage coordinate must match"):
        SpectralGrid(
            NM, np.array([1000.0, 1200.0], dtype=np.float64), coverage=SpectralCoverage(CM1, None)
        )


def test_reciprocal_coverage_converts_its_own_endpoints_and_preserves_unknown():
    coverage = SpectralCoverage(NM, ((800, 1250), (2000, 4000)))
    points = np.array([1000.0, 1200.0, 2500.0, 3000.0], dtype=np.float64)
    actual = convert_spectral_grid(SpectralGrid(NM, points, coverage=coverage), CM1)
    assert actual.coverage == SpectralCoverage(CM1, ((2500, 5000), (8000, 12500)))
    assert actual.intervals != actual.coverage.intervals
    assert convert_spectral_coverage(actual.coverage, NM) == coverage
    assert convert_spectral_coverage(coverage, NM) is coverage
    unknown = convert_spectral_grid(SpectralGrid(NM, points), CM1)
    assert unknown.coverage == SpectralCoverage(CM1, None)


def test_reciprocal_grid_reverses_segments_and_recomputes_trapezoids():
    source = SpectralGrid(
        NM, np.array([1000.0, 1250.0, 2000.0, 2500.0, 4000.0], dtype=np.float64), breaks=(3,)
    )
    target = convert_spectral_grid(source, CM1)

    assert target.coordinate is CM1
    assert target.breaks == (2,)
    assert target.intervals == ((2500.0, 4000.0), (5000.0, 10000.0))
    np.testing.assert_array_equal(target.points, [2500.0, 4000.0, 5000.0, 8000.0, 10000.0])
    np.testing.assert_array_equal(
        target.integration_weights, [750.0, 750.0, 1500.0, 2500.0, 1000.0]
    )

    restored = convert_spectral_grid(target, NM)
    assert restored.coordinate is NM
    assert restored.breaks == source.breaks
    assert restored.intervals == source.intervals
    np.testing.assert_array_equal(restored.points, source.points)
    np.testing.assert_array_equal(restored.integration_weights, source.integration_weights)


def test_transmission_reverses_with_no_jacobian_or_normalisation():
    source = SpectralGrid(NM, np.array([1000.0, 1250.0, 2000.0], dtype=np.float64))
    # Measured values outside the ideal passive range still follow the sample order.
    values = np.array([-0.01, 1.01, 0.3], dtype=np.float64)
    target, converted = convert_transmission(source, values, CM1)

    assert target.coordinate is CM1
    np.testing.assert_array_equal(target.points, [5000.0, 8000.0, 10000.0])
    np.testing.assert_array_equal(converted, [0.3, 1.01, -0.01])
    assert converted.flags.writeable
    assert not np.shares_memory(values, converted)


@pytest.mark.parametrize(
    ("coordinate", "target_coordinate", "points", "values", "expected"),
    [
        (NM, CM1, [1000.0, 2000.0, 4000.0], [-5.0, 2.0, 4.0], [6.4, 0.8, -0.5]),
        (CM1, NM, [2500.0, 5000.0, 10000.0], [4.0, 2.0, -5.0], [-50.0, 5.0, 2.5]),
    ],
)
def test_density_conversion_applies_the_point_jacobian_in_both_directions(
    coordinate, target_coordinate, points, values, expected
):
    source = SpectralGrid(coordinate, np.array(points, dtype=np.float64))
    target, converted = convert_density(
        source, np.array(values, dtype=np.float64), target_coordinate
    )

    assert target.coordinate is target_coordinate
    np.testing.assert_allclose(converted, expected, rtol=1e-14, atol=0)


def test_density_conversion_conserves_a_known_integral_with_trapezoidal_accuracy():
    # Per-nm density λ/1000 has an exact integral of 540 on these two intervals.
    exact = 540.0
    errors = []
    for count in (51, 101):
        fraction = np.linspace(0.0, 1.0, count, dtype=np.float64) ** 2
        wavelength_nm = np.concatenate((1000 + 200 * fraction, 1500 + 200 * fraction))
        source = SpectralGrid(NM, wavelength_nm, breaks=(count,))
        density_per_nm = wavelength_nm / 1000
        target, density_per_cm1 = convert_density(source, density_per_nm, CM1)

        assert source.integrate(density_per_nm) == pytest.approx(exact, rel=1e-14)
        errors.append(abs(target.integrate(density_per_cm1) - exact))

    # Refinement halves the scale of the spacing; the trapezoidal error is second order.
    assert errors[1] / exact < 1e-5
    assert errors[1] < 0.3 * errors[0]


@pytest.mark.parametrize("convert", [convert_transmission, convert_density])
def test_same_coordinate_conversion_keeps_grid_and_copies_samples(convert):
    grid = SpectralGrid(CM1, np.array([1000.0, 1200.0], dtype=np.float64))
    values = np.array([0.2, 0.4], dtype=np.float64)
    target, converted = convert(grid, values, CM1)

    assert target is grid
    np.testing.assert_array_equal(converted, values)
    assert converted.flags.writeable
    assert not np.shares_memory(converted, values)


@pytest.mark.parametrize(
    ("points", "message"),
    [
        ([[1000.0, 1100.0]], "one-dimensional"),
        ([1000.0], "at least two points"),
        ([0.0, 1000.0], "finite, positive and strictly increasing"),
        ([1000.0, np.inf], "finite, positive and strictly increasing"),
        ([1100.0, 1100.0], "finite, positive and strictly increasing"),
        ([1100.0, 1000.0], "finite, positive and strictly increasing"),
    ],
)
def test_grid_rejects_invalid_points(points, message):
    with pytest.raises(ValueError, match=message):
        SpectralGrid(NM, np.array(points, dtype=np.float64))


@pytest.mark.parametrize("breaks", [(1,), (4,), (6,), (3, 2)])
def test_breaks_must_partition_ordered_points_into_nontrivial_segments(breaks):
    with pytest.raises(ValueError, match="at least two points"):
        SpectralGrid(
            NM, np.array([1000.0, 1100.0, 1200.0, 1500.0, 1600.0], dtype=np.float64), breaks=breaks
        )


def test_grid_requires_a_declared_coordinate():
    with pytest.raises(ValueError, match="coordinate must be a SpectralCoordinate"):
        SpectralGrid(cast(SpectralCoordinate, "nm"), np.array([1000.0, 1200.0], dtype=np.float64))


@pytest.mark.parametrize("values", [[[1.0, 2.0]], [1.0], [1.0, np.nan]])
def test_integration_and_conversion_require_finite_aligned_values(values):
    grid = SpectralGrid(NM, np.array([1000.0, 1200.0], dtype=np.float64))
    samples = np.array(values, dtype=np.float64)
    with pytest.raises(ValueError, match="finite vector matching the grid length"):
        grid.integrate(samples)
    with pytest.raises(ValueError, match="finite vector matching the grid length"):
        convert_density(grid, samples, CM1)
    with pytest.raises(ValueError, match="finite vector matching the grid length"):
        convert_transmission(grid, samples, CM1)
