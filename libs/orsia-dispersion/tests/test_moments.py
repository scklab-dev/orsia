"""Compare cell-layer moments to analytic normal integrals and volumetric quadrature."""

from dataclasses import replace
from math import erf, exp, pi, sqrt
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np
import pytest
from scipy.integrate import cubature, quad

from orsia_dispersion import evaluation
from orsia_dispersion.evaluation import pixel_layer_moments
from orsia_dispersion.puffs.population import GaussianPuffs
from orsia_dispersion.stationary import StationaryGaussianPlume, stationary_profile


def f64(x):
    return np.array(x, dtype=np.float64)


def moments(field, x=(-1, 1), y=(-1, 1), z=(-2, 0, 3), relief=None):
    return pixel_layer_moments(
        field,
        x_edges_m=f64(x),
        y_edges_m=f64(y),
        layer_interfaces_m=f64(z),
        relief_z_m=None if relief is None else f64(relief),
    )


def puffs(*, boundary: Literal["free", "reflecting"] = "free", center=(0, 0, 1), covariance=None):
    return GaussianPuffs(
        9.0,
        f64([2]),
        f64([center]),
        f64([np.eye(3, dtype=np.float64) if covariance is None else covariance]),
        boundary,
    )


def plume(**changes):
    return replace(
        StationaryGaussianPlume(
            emission_rate_kg_s=4,
            wind_speed_m_s=2,
            source_regularization_m=30,
            stack_height_m=5,
            stack_inside_diameter_m=2,
            stack_exit_velocity_m_s=7,
            stack_exit_temperature_k=300,
            ambient_temperature_k=300,
        ),
        **changes,
    )


def _prob(lo, hi):
    return (erf(hi / sqrt(2)) - erf(lo / sqrt(2))) / 2


def _density(z):
    return exp(-z * z / 2) / sqrt(2 * pi)


@pytest.mark.parametrize("boundary", ["free", "reflecting"])
def test_diagonal_puff_moments_keep_full_pixel_area_and_clip_relief(boundary):
    field = puffs(boundary=boundary)
    x, y = [-1, 0, 2], [-2, 2]
    mass, first = moments(field, x=x, y=y, z=[-2, 0, 1.5, 6], relief=[[-1, 0.5]])
    assert mass.shape == first.shape == (1, 2, 3)
    for i, ground in enumerate((-1, 0.5)):
        h = 2 * _prob(x[i], x[i + 1]) * _prob(-2, 2) / (4 * (x[i + 1] - x[i]))
        centers = (1,) if boundary == "free" else (1, -1)
        for k, (bottom, top) in enumerate(((-2, 0), (0, 1.5), (1.5, 6))):
            bottom = min(top, max(bottom, ground, 0 if boundary == "reflecting" else -np.inf))
            expected_mass = 0.0
            expected_first = 0.0
            for c in centers:
                probability = _prob(bottom - c, top - c)
                expected_mass += h * probability
                expected_first += h * (c * probability + _density(bottom - c) - _density(top - c))
            assert mass[0, i, k] == pytest.approx(expected_mass, abs=1e-14)
            assert first[0, i, k] == pytest.approx(expected_first, abs=1e-14)


@pytest.mark.parametrize(
    "covariance",
    [
        [[1, 0.4, 0], [0.4, 2, 0], [0, 0, 1.5]],
        [[1, 0.4, 0.15], [0.4, 2, -0.3], [0.15, -0.3, 1.5]],
    ],
)
def test_correlated_gaussian_matches_independent_quadrature(covariance):
    field = puffs(covariance=covariance)
    mass, first = moments(field, x=(-1, 1.5), y=(-2, 0.8), z=(-1.5, 1), relief=[[0.25]])
    matrix = field.covariances_m2[0]
    precision = np.linalg.inv(matrix)
    norm = 2 / ((2 * pi) ** 1.5 * np.sqrt(np.linalg.det(matrix)) * 2.5 * 2.8)

    def direct(points):
        delta = points - field.centres_m[0]
        density = norm * np.exp(-0.5 * np.einsum("ni,ij,nj->n", delta, precision, delta))
        return np.column_stack((density, density * points[:, 2]))

    expected = cubature(direct, (-1, -2, 0.25), (1.5, 0.8, 1), rule="gk15", rtol=1e-11).estimate
    np.testing.assert_allclose([mass.item(), first.item()], expected, rtol=2e-8)


def test_stationary_reference_conservation_and_translation_in_vertical_datum():
    field = plume()
    mass, first = moments(field, x=(-20, 0, 20, 40), y=(-1500, 1500), z=(0, 1500))
    np.testing.assert_allclose(mass.ravel(), [0, 2 / 3000, 2 / 3000], atol=1e-14)
    shifted, shifted_first = moments(
        replace(field, ground_altitude_m=50), x=(-20, 0, 20, 40), y=(-1500, 1500), z=(50, 1550)
    )
    np.testing.assert_allclose(shifted, mass, atol=1e-14)
    np.testing.assert_allclose(shifted_first, first + 50 * mass, atol=1e-14)
    warm = plume(stack_exit_temperature_k=440, removal_timescale_s=10)
    centers, _, _, amount = stationary_profile(warm, f64([30, 50, 4000]))
    assert centers[1] > warm.stack_height_m and amount[1] < amount[0]
    assert centers[-1] >= centers[1]


@pytest.mark.parametrize(
    ("source", "split"),
    [(0.0, False), (0.0, True), (1_234_567.25, False)],
)
def test_rapid_removal_conserves_tail_mass_in_wide_and_split_cells(source, split):
    field = plume(
        source_x_m=source, source_regularization_m=0.25, stack_height_m=15, removal_timescale_s=0.5
    )
    # The e-folding length is 1 m. Integrate only the attenuated region, on a
    # wide enough cross-section that missed Gaussian tails are negligible here.
    edge = field.source_regularization_m
    x = source + f64([edge, edge + 0.25, edge + 2, edge + 24, 50_000] if split else [edge, 50_000])
    mass, first = moments(field, x=x, y=(-100, 100), z=(0, 100))
    area = 200 * np.diff(x)
    decay = np.exp(-(x[:-1] - source - edge))
    expected_mass = 2 * decay * -np.expm1(-np.diff(x))
    np.testing.assert_allclose(mass.ravel() * area, expected_mass, rtol=1e-8, atol=1e-12)
    assert np.sum(first.ravel() * area) == pytest.approx(15 * expected_mass.sum(), rel=1e-8)


@pytest.mark.parametrize("lifetime", [None, 20.0])
def test_rising_plume_layer_crossing_is_invariant_to_cell_splits(lifetime):
    field = plume(
        wind_speed_m_s=0.7,
        source_regularization_m=1,
        stack_height_m=40,
        stack_exit_velocity_m_s=30,
        stack_exit_temperature_k=600,
        removal_timescale_s=lifetime,
    )

    def totals(x):
        mass, first = moments(field, x=x, y=(-10, 10), z=(64, 67))
        return np.stack((mass.ravel(), first.ravel())) @ (20 * np.diff(x))

    fine = totals(f64([1, 2, 3, 4, 5, 6, 10, 20, 100, 1000, 6001]))
    assert fine[0] > 1 and 64 < fine[1] / fine[0] < 67
    np.testing.assert_allclose(totals(f64([1, 6001])), fine, rtol=1e-7, atol=0)


def test_stationary_removal_matches_direct_quadrature_on_clipped_cross_section():
    field = plume(source_regularization_m=2, stack_height_m=3, removal_timescale_s=20)
    mass, first = moments(field, x=(12, 87), y=(1, 4), z=(1, 4), relief=[[1.5]])

    def integrand(x, first_moment):
        centre, sy, sz, amount = (v.item() for v in stationary_profile(field, f64([x])))
        cross = _prob(1 / sy, 4 / sy)
        vertical = 0.0
        for mean in (centre, -centre):
            a, b = (1.5 - mean) / sz, (4 - mean) / sz
            p = _prob(a, b)
            vertical += mean * p + sz * (_density(a) - _density(b)) if first_moment else p
        return amount * cross * vertical / (75 * 3)

    expected = [quad(integrand, 12, 87, args=(j,), epsabs=1e-12)[0] for j in (False, True)]
    np.testing.assert_allclose([mass.item(), first.item()], expected, rtol=2e-8, atol=0)


def test_unknown_relief_and_thin_layer_tails_do_not_hide_known_zero():
    plume_mass, plume_moment = moments(
        plume(), x=(-20, 0, 20), z=(-1, 0, 2), relief=[[np.nan, np.nan]]
    )
    np.testing.assert_array_equal(plume_mass, [[[0, 0], [0, np.nan]]])
    np.testing.assert_array_equal(plume_moment, plume_mass)
    zero = GaussianPuffs(0, f64([]), f64([]).reshape(0, 3), f64([]).reshape(0, 3, 3))
    empty_mass, _ = moments(zero, relief=[[np.nan]])
    np.testing.assert_array_equal(empty_mass, 0)
    assert not moments(plume(emission_rate_kg_s=0), relief=[[np.nan]])[0].any()
    mass, first = moments(puffs(center=(0, 0, 0)), z=(12.0, 12.00001, 40, 41))
    assert 0 < mass[0, 0, 0] and 12 < first[0, 0, 0] / mass[0, 0, 0] < 12.00001
    assert mass[0, 0, -1] == first[0, 0, -1] == 0


@pytest.mark.parametrize(
    "issue", ["boundary", "height", "tilt", "shape", "time", "symmetry", "spd", "mass"]
)
def test_invalid_population(issue):
    base = puffs()
    with pytest.raises(ValueError):
        match issue:
            case "boundary":
                replace(base, boundary=cast(Any, "terrain"))
            case "height":
                puffs(boundary="reflecting", center=(0, 0, -1))
            case "tilt":
                puffs(boundary="reflecting", covariance=[[1, 0, 0.1], [0, 1, 0], [0.1, 0, 1]])
            case "shape":
                replace(base, centres_m=f64([[0, 1]]))
            case "time":
                replace(base, time_s=np.nan)
            case "symmetry":
                puffs(covariance=[[1, 0, 0.1], [0, 1, 0], [0, 0, 1]])
            case "spd":
                puffs(covariance=[[1, 0, 0], [0, 1, 0], [0, 0, -1]])
            case _:
                replace(base, masses_kg=f64([0]))


def test_axis_relief_and_quadrature_failures(monkeypatch):
    field = plume()
    for args in (
        dict(x=(1, 0)),
        dict(y=(0,)),
        dict(z=(0, np.inf)),
        dict(relief=[[np.inf]]),
        dict(relief=[[0, 1]]),
        dict(x=(-1e300, 1e300), y=(-1e300, 1e300)),
    ):
        with pytest.raises(ValueError):
            moments(field, **cast(Any, args))
    with pytest.raises(ValueError, match="positive scales"):
        plume(wind_speed_m_s=0)
    with pytest.raises(ValueError, match="removal_timescale"):
        plume(removal_timescale_s=0)
    monkeypatch.setattr(
        evaluation,
        "quad_vec",
        lambda *_args, **_kwargs: (f64([0]), 1.0, SimpleNamespace(success=False, status=1)),
    )
    with pytest.raises(RuntimeError, match="integration failed"):
        moments(field)
