"""Check transported Gaussian moments, event semantics and limits of probing."""

from dataclasses import replace
from math import cos, erf, sin, sqrt
from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from orsia_dispersion.evaluation import pixel_layer_moments
from orsia_dispersion.puffs.population import PuffReleases
from orsia_dispersion.puffs.simulation import PuffTransportSettings, simulate_puffs

SETTINGS = PuffTransportSettings(
    rtol=1e-4,
    atol_position_m=1e-4,
    atol_covariance_m2=1e-4,
    min_step_s=0.001,
    max_step_s=1,
    max_steps=400,
    envelope_sigma=3,
    wind_tolerance_m_s=0.1,
    diffusivity_tolerance_m2_s=0.1,
    split_fraction=0.5,
    max_puffs=1000,
    max_split_rounds=20,
)


def f64(values):
    return np.array(values, dtype=np.float64)


def releases(times=(0,), centre=(0, 0, 2), cov=None):
    cov = np.eye(3, dtype=np.float64) if cov is None else cov
    n = len(times)
    return PuffReleases(
        f64(times),
        np.full(n, 2, dtype=np.float64),
        np.tile(f64(centre), (n, 1)),
        np.tile(cov, (n, 1, 1)),
    )


def no_wind(points, _time):
    return np.zeros_like(points), np.zeros((len(points), 3, 3), dtype=np.float64)


def no_diffusion(points, _time, _ages):
    return np.zeros((len(points), 3, 3), dtype=np.float64)


def test_release_events_and_reflected_cell_layer_mass():
    def wind(points, time):
        u, a = no_wind(points, time)
        u[:, 0] = 3 if time < 0.75 else -1
        return u, a

    def diffusion(points, time, ages):
        assert np.all(ages >= 0)
        return np.tile(np.diag(f64([0.5, 1, 1.5])), (len(points), 1, 1))

    history = releases((0, 1, 1, 10))
    cases = list(
        simulate_puffs(
            history,
            f64([-1, 0, 1, 2]),
            wind,
            diffusion,
            SETTINGS,
            discontinuities_s=(0.75,),
            boundary="reflecting",
        )
    )
    assert [field.time_s for field, _ in cases] == [-1, 0, 1, 2]
    assert [d.released_mass_kg for _, d in cases] == [0, 2, 6, 6]
    assert all(d.active_mass_kg == d.released_mass_kg and d.mass_residual_kg == 0 for _, d in cases)
    assert all(d.below_ground_mass_kg == 0 for _, d in cases)
    assert cases[0][1].attempted_steps == cases[1][1].attempted_steps == 0
    assert_array_equal(cases[1][0].centres_m, [[0, 0, 2]])
    field = cases[-1][0]
    assert field.boundary == "reflecting"
    assert_allclose(field.centres_m, [[1, 0, 2], [-1, 0, 2], [-1, 0, 2]])
    assert_allclose(
        field.covariances_m2, [np.diag([3, 5, 7]), np.diag([2, 3, 4]), np.diag([2, 3, 4])]
    )
    mass, moment = pixel_layer_moments(
        field,
        x_edges_m=f64([-30, 30]),
        y_edges_m=f64([-30, 30]),
        layer_interfaces_m=f64([-30, 0, 30]),
    )
    assert_allclose(mass.ravel() * 3600, [0, 6], atol=1e-10)
    expected = sum(
        2 * (2 * erf(2 / sqrt(2 * var)) + sqrt(2 * var / np.pi) * np.exp(-2 / var))
        for var in [7, 4, 4]
    )
    assert_allclose(moment.ravel() * 3600, [0, expected], atol=1e-10)
    assert not field.centres_m.flags.writeable
    assert not np.shares_memory(cases[1][0].masses_kg, field.masses_kg)


def test_affine_shear_and_original_puff_age():
    def wind(points, time):
        u, a = no_wind(points, time)
        u[:, 0] = 0.5 * points[:, 2]
        a[:, 0, 2] = 0.5
        return u, a

    def diffusion(points, _time, ages):
        k = no_diffusion(points, 0, ages)
        k[:, 2, 2] = 1
        k[:, 1, 1] = ages
        return k

    field, diag = next(simulate_puffs(releases((0, 1)), f64([2]), wind, diffusion, SETTINGS))
    for i, t in enumerate((2.0, 1.0)):
        h = 0.5
        cov = f64(
            [
                [1 + h**2 * t**2 + 2 / 3 * h**2 * t**3, 0, h * (t + t**2)],
                [0, 1 + t**2, 0],
                [h * (t + t**2), 0, 1 + 2 * t],
            ]
        )
        assert_allclose(field.covariances_m2[i], cov, rtol=1e-13)
        assert_allclose(field.centres_m[i], [t, 0, 2])
    assert diag.below_ground_mass_kg == pytest.approx(
        sum(erf(-2 / sqrt(2 * v)) + 1 for v in (5, 3))
    )
    assert diag.max_sampled_variation_ratio < 1e-12


def test_refine_step_and_compare_at_common_outputs():
    def wind(points, time):
        u, a = no_wind(points, time)
        u[:, 0] = sin(time)
        return u, a

    def run(h, times):
        return {
            field.time_s: field.centres_m[0, 0]
            for field, _ in simulate_puffs(
                releases(),
                f64(times),
                wind,
                no_diffusion,
                replace(SETTINGS, max_step_s=h, rtol=1, atol_position_m=1),
            )
        }

    errors, changes = [], []
    for h in (1, 0.5, 0.25, 0.125, 0.0625):
        sparse, dense = run(h, [1, 2]), run(h, [0.3, 1, 1.7, 2])
        errors.append(max(abs(value - (1 - cos(t))) for t, value in sparse.items()))
        changes.append(max(abs(value - dense[t]) for t, value in sparse.items()))
    assert all(a / b > 3.9 for a, b in zip(errors, errors[1:], strict=False))
    assert all(a > b for a, b in zip(changes, changes[1:], strict=False))
    assert changes[-1] < 2e-5


def test_blind_spot_and_moment_preserving_spatial_subdivision():
    def mixed_shear(points, time):
        u, a = no_wind(points, time)
        y, z = points[:, 1], points[:, 2]
        u[:, 0], a[:, 0, 1], a[:, 0, 2] = y * z, z, y
        return u, a

    field, diag = next(
        simulate_puffs(releases(centre=(0, 0, 0)), f64([1]), mixed_shear, no_diffusion, SETTINGS)
    )
    assert diag.max_sampled_variation_ratio == 0 and diag.split_count == 0
    assert mixed_shear(f64([[0, 1, 1]]), 0)[0][0, 0] == 1
    assert_array_equal(field.centres_m, [[0, 0, 0]])

    def quadratic(points, time):
        u, a = no_wind(points, time)
        y = points[:, 1]
        u[:, 0], a[:, 0, 1] = y**2, 2 * y
        return u, a

    initial = releases(centre=(0, 0, 2), cov=np.diag(f64([0.8, 2, 0.7])))
    options = replace(SETTINGS, wind_tolerance_m_s=6)
    field, diag = next(simulate_puffs(initial, f64([0]), quadratic, no_diffusion, options))
    assert diag.split_count == 3 and diag.max_sampled_variation_ratio == pytest.approx(3)
    assert field.masses_kg.sum() == 2
    mean = np.average(field.centres_m, weights=field.masses_kg, axis=0)
    delta = field.centres_m - mean
    cov = field.covariances_m2 + np.einsum("pi,pj->pij", delta, delta)
    assert_allclose(mean, initial.centres_m[0])
    assert_allclose(np.average(cov, weights=field.masses_kg, axis=0), initial.covariances_m2[0])
    with pytest.raises(RuntimeError, match="split budget"):
        next(
            simulate_puffs(
                initial, f64([0]), quadratic, no_diffusion, replace(options, max_puffs=1)
            )
        )


def test_subdivision_during_trial_preserves_release_age():
    def wind(points, time):
        u, a = no_wind(points, time)
        y = points[:, 1]
        u[:, 0], a[:, 0, 1] = time * y**2, 2 * time * y
        return u, a

    def diffusion(points, _time, ages):
        k = no_diffusion(points, 0, ages)
        k[:, 0, 0] = ages
        return k

    opts = replace(SETTINGS, max_step_s=1, wind_tolerance_m_s=5, rtol=1, atol_position_m=1)
    field, diag = next(
        simulate_puffs(releases(cov=np.diag(f64([0.8, 2, 0.7]))), f64([1]), wind, diffusion, opts)
    )
    assert diag.split_count > 0 and diag.max_sampled_variation_ratio > 1
    assert diag.active_mass_kg == 2
    assert np.all(field.covariances_m2[:, 0, 0] >= 1.8 - 1e-12)


@pytest.mark.parametrize(
    "issue",
    [
        "shape",
        "dtype",
        "nan",
        "compressible",
        "symmetric",
        "negative",
        "vertical wind",
        "height wind",
        "tilt",
        "nonuniform",
        "height diffusion",
    ],
)
def test_forcing_admission(issue):
    def wind(points, time):
        u, a = no_wind(points, time)
        if issue == "shape":
            u = u[:, :2]
        if issue == "dtype":
            u = u.astype(np.float32)
        if issue == "nan":
            u[0, 0] = np.nan
        if issue == "compressible":
            a[:, 1, 1] = 1
        if issue == "vertical wind":
            u[:, 2] = 1
        if issue == "height wind":
            u[:, 0] = points[:, 2] ** 2
        return u, a

    def diffusion(points, time, ages):
        k = no_diffusion(points, time, ages)
        if issue == "symmetric":
            k[:, 1, 0] = 1
        if issue == "negative":
            k[:, 1, 1] = -1
        if issue == "tilt":
            k[:, 1:, 1:] = 1
        if issue == "nonuniform":
            k[:, 2, 2] = points[:, 1] ** 2
        if issue == "height diffusion":
            k[:, 0, 0] = points[:, 2] ** 2
        return k

    with pytest.raises(ValueError):
        next(simulate_puffs(releases(), f64([0]), wind, diffusion, SETTINGS, boundary="reflecting"))


def test_invalid_history_schedule_settings_and_boundary():
    with pytest.raises(ValueError, match="one time per puff"):
        replace(releases(), release_times_s=f64([]))
    with pytest.raises(ValueError, match="nondecreasing"):
        releases((1, 0))
    for times in (f64([1, 1]), f64([np.nan]), np.array([1], dtype=np.float32)):
        with pytest.raises(ValueError, match="output times"):
            next(simulate_puffs(releases(), cast(Any, times), no_wind, no_diffusion, SETTINGS))
    for key in (dict(atol_position_m=np.nan), dict(min_step_s=10), dict(max_steps=0)):
        with pytest.raises(ValueError):
            replace(SETTINGS, **cast(Any, key))
    with pytest.raises(ValueError, match="reflection"):
        next(
            simulate_puffs(
                releases(centre=(0, 0, -1)),
                f64([0]),
                no_wind,
                no_diffusion,
                SETTINGS,
                boundary="reflecting",
            )
        )
    assert list(simulate_puffs(releases(), f64([]), no_wind, no_diffusion, SETTINGS)) == []
    field, diag = next(simulate_puffs(releases(()), f64([1]), no_wind, no_diffusion, SETTINGS))
    assert not field.masses_kg.size and diag.attempted_steps == 0


def test_temporal_and_population_budget_errors():
    def wind(points, time):
        u, a = no_wind(points, time)
        u[:, 0] = time * time
        return u, a

    common = (releases(), f64([1]), wind, no_diffusion)
    with pytest.raises(RuntimeError, match="step budget"):
        next(simulate_puffs(*common, replace(SETTINGS, max_steps=1)))
    with pytest.raises(RuntimeError, match="minimum step"):
        next(simulate_puffs(*common, replace(SETTINGS, min_step_s=1)))
    with pytest.raises(RuntimeError, match="time resolution"):
        next(simulate_puffs(releases((1e16,)), f64([1e16 + 2]), no_wind, no_diffusion, SETTINGS))
    with pytest.raises(RuntimeError, match="release exceeds max_puffs"):
        next(
            simulate_puffs(
                releases((0, 0)), f64([1]), wind, no_diffusion, replace(SETTINGS, max_puffs=1)
            )
        )
    field, d = next(simulate_puffs(*common, replace(SETTINGS, atol_position_m=1e-5)))
    assert field.centres_m[0, 0] == pytest.approx(1 / 3, abs=1e-4)
    assert 0 < d.max_step_error_ratio < 1
