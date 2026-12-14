"""Exercise the altitude surface boundary used for amounts and water products."""

from datetime import UTC, datetime

import numpy as np
import pytest

from orsia_atmosphere.column import (
    LevelAtmosphere,
    SurfaceLevel,
    ground_level_profile,
    integrate_profile,
    integrate_water_density_products,
)
from orsia_foundations import GeographicPoint
from orsia_foundations.species import GasSpecies


def levels(dtype):
    return LevelAtmosphere(
        np.array([0, 100, 200], dtype=dtype),
        np.array([100_000, 81_000, 0], dtype=dtype),
        np.array([300, 290, 280], dtype=dtype),
        (GasSpecies("CO2"), GasSpecies("H2O")),
        np.array([[400e-6, 0.02], [420e-6, 0.01], [431e-6, 0]], dtype=dtype),
        abundance_convention="dry_air",
        valid_time=datetime(2026, 1, 1, tzinfo=UTC),
        location=GeographicPoint(4, 5),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_prepare_above_relief_preserves_point_and_aligned_quantities(dtype):
    original = levels(dtype)
    reconstructed = ground_level_profile(original, 50)
    assert reconstructed.valid_time == original.valid_time
    assert reconstructed.location == GeographicPoint(4, 5)
    for array in (reconstructed.altitude_m, reconstructed.pressure_pa, reconstructed.abundance):
        assert array.dtype == dtype
    np.testing.assert_array_equal(reconstructed.altitude_m, np.array([50, 100, 200], dtype=dtype))
    np.testing.assert_allclose(
        reconstructed.pressure_pa, np.array([90_000, 81_000, 0], dtype=dtype), rtol=2e-7
    )
    np.testing.assert_array_equal(
        reconstructed.temperature_k, np.array([295, 290, 280], dtype=dtype)
    )
    np.testing.assert_allclose(
        reconstructed.abundance[0], np.array([410e-6, 0.015], dtype=dtype), rtol=2e-7
    )
    exact = ground_level_profile(original, 100)
    np.testing.assert_array_equal(exact.abundance, original.abundance[1:])
    integrated = integrate_profile(reconstructed)
    above = integrate_profile(exact)
    assert integrated.gas_molecules_m2.shape == (2, 2)
    np.testing.assert_array_equal(integrated.gas_molecules_m2[-1:], above.gas_molecules_m2)
    np.testing.assert_array_equal(integrated.dry_air_molecules_m2[-1:], above.dry_air_molecules_m2)
    if dtype is np.float64:  # density products at these pressures overflow float32 in SI units
        for actual, expected in zip(
            integrate_water_density_products(reconstructed),
            integrate_water_density_products(exact),
            strict=True,
        ):
            assert actual.shape == integrated.pressure_pa.shape and actual[0] > 0
            np.testing.assert_array_equal(actual[-1:], expected)


def test_explicit_surface_required_outside_supported_interpolation():
    source = levels(np.float64)
    for unsupported in (-10, 170):
        with pytest.raises(ValueError, match="positive-pressure brackets"):
            ground_level_profile(source, unsupported)
    for invalid in (200, 201, np.nan, -np.inf):
        with pytest.raises(ValueError, match="below the profile top"):
            ground_level_profile(source, invalid)
    surface = SurfaceLevel(50000, 286, source.abundance[1])
    new = ground_level_profile(source, 170, surface=surface)
    np.testing.assert_array_equal(new.pressure_pa, [50000, 0])
    colder = SurfaceLevel(81000, 288, source.abundance[1])
    np.testing.assert_array_equal(
        ground_level_profile(source, 100, surface=colder).temperature_k, [288, 280]
    )
    with pytest.raises(ValueError, match="species axis"):
        ground_level_profile(source, 170, surface=SurfaceLevel(50000, 286, source.abundance[1, :1]))
    with pytest.raises(ValueError, match="strictly decrease"):
        ground_level_profile(source, -10, surface=surface)
    with pytest.raises(ValueError, match="representable"):
        ground_level_profile(levels(np.float32), 199.999999999)
