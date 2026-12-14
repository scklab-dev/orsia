import numpy as np
import pytest

from orsia_foundations.forwarddiff import Dual
from orsia_radiative.extinction import exposure_mean_radiance


def test_non_uniform_air_masses_are_averaged_after_attenuation():
    source = np.array([4, 5], dtype=np.float64)
    depth = np.array([0.25, 0.7], dtype=np.float64)
    masses = np.array([1, 3], dtype=np.float64)
    weights = np.array([1, 4], dtype=np.float64)
    result = exposure_mean_radiance(
        source, Dual(depth, np.ones((2, 1), dtype=np.float64)), masses, weights
    )
    transmission = np.exp(-masses[:, None] * depth)
    np.testing.assert_allclose(result.value, source * (weights @ transmission) / weights.sum())
    np.testing.assert_allclose(
        result.derivatives[:, 0], -source * ((weights * masses) @ transmission) / weights.sum()
    )
    assert not np.allclose(
        result.value, source * np.exp(-np.average(masses, weights=weights) * depth)
    )


def test_extinction_rejects_invalid_axes_and_weights():
    source = np.ones(2, dtype=np.float64)
    for params in (
        (source[:0], source, source, source),
        (source, source, source[:, None], source),
        (source, source, source, np.zeros_like(source)),
    ):
        with pytest.raises(ValueError):
            exposure_mean_radiance(*params)
