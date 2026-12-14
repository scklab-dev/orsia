"""Exercise dtype inference and composition across installed numerical libraries."""

from pathlib import Path
from typing import assert_type

import numpy as np
import pytest

from orsia_atmosphere import (
    LevelAtmosphere,
    PressureProfile,
    hydrostatic_atmosphere,
    integrate_profile,
    remap_uniform_in_altitude,
)
from orsia_data.products.atmosphere import read_rfm_profile
from orsia_data.products.lisird import read_lisird_solar_irradiance_spectrum
from orsia_foundations import (
    SpectralCoordinate,
    SpectralGrid,
    convert_density,
    convert_transmission,
)
from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray
from orsia_radiative.absorption import layer_absorption_optical_depth
from orsia_radiative.column import transmission as column_transmission


def infer_radiative_precision[P: Float](
    amounts: FloatArray[P], sections: FloatArray[P], dual: fd.Dual[P], grid: SpectralGrid[P]
) -> None:
    assert_type(layer_absorption_optical_depth(amounts, sections), FloatArray[P])
    assert_type(layer_absorption_optical_depth(dual, sections), fd.Dual[P])
    assert_type(
        column_transmission(grid, vertical_extinction_depth=amounts, zenith_cosine=1.0),
        FloatArray[P],
    )
    assert_type(
        column_transmission(grid, vertical_extinction_depth=dual, zenith_cosine=1.0), fd.Dual[P]
    )


def infer_reader_and_grid_precision(path: Path) -> None:
    _, p, _, _ = read_rfm_profile(path, dtype=np.float32)
    assert_type(p, FloatArray[np.float32])
    solar = read_lisird_solar_irradiance_spectrum(path, dtype=np.dtype(np.float32))
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, solar.wavelengths_nm)
    assert_type(grid, SpectralGrid[np.float32])
    assert_type(grid.integrate(solar.irradiance_per_nm), np.float32)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rfm_to_transmission_with_explicit_precision(tmp_path: Path, dtype):
    path = tmp_path / "column.atm"
    path.write_text("2\n*HGT\n0 1\n*PRE\n1000 800\n*TEM\n300 300\n*CO2\n400 400\n*END\n")
    z, p, t, gases = read_rfm_profile(path, dtype=dtype)
    levels = LevelAtmosphere(
        z,
        p,
        t,
        tuple(gases),
        np.column_stack(tuple(gases.values())),
        abundance_convention="dry_air",
    )
    layers = integrate_profile(levels)
    refined = remap_uniform_in_altitude(layers, np.array([0, 500, 1000], dtype=dtype))
    for array in (z, p, t, layers.gas_molecules_m2, refined.gas_molecules_m2):
        assert array.dtype == np.dtype(dtype)
    dry, gas = refined.column_amounts()
    assert isinstance(gas[0] / dry, dtype)
    np.testing.assert_allclose(refined.column_amounts()[1], layers.column_amounts()[1], rtol=1e-7)
    # This uniform absorber has one known optical depth, independent of the remap.
    sigma = np.full((2, 1, 2), dtype(0.5) / layers.gas_molecules_m2[0, 0], dtype=dtype)
    depth = layer_absorption_optical_depth(refined.gas_molecules_m2, sigma)
    grid = SpectralGrid(SpectralCoordinate.WAVELENGTH_NM, np.array([1600, 1610], dtype=dtype))
    transmission = column_transmission(grid, vertical_extinction_depth=depth, zenith_cosine=1.0)
    assert depth.dtype == transmission.dtype == np.dtype(dtype)
    np.testing.assert_allclose(transmission, [np.exp(dtype(-0.5))] * 2, rtol=2e-7)


def test_float32_hydrostatic_partition_conserves_molecules():
    p = np.array([100_000, 80_000], dtype=np.float32)
    t = np.full(2, 300, dtype=np.float32)
    q = np.zeros(2, dtype=np.float32)
    profile = PressureProfile(p, t, q)
    single = hydrostatic_atmosphere(profile, p, bottom_altitude_m=0, gravity_m_s2=10)
    split = hydrostatic_atmosphere(
        profile,
        np.array([100_000, 90_000, 80_000], dtype=np.float32),
        bottom_altitude_m=0,
        gravity_m_s2=10,
    )
    assert split.altitude_boundaries_m.dtype == split.dry_air_molecules_m2.dtype == np.float32
    dry, gases = split.column_amounts()
    assert isinstance(dry, np.float32) and gases.dtype == np.float32
    np.testing.assert_allclose(dry, single.column_amounts()[0], rtol=1e-7)
    np.testing.assert_array_equal(split.temperature_k, [300, 300])


def test_float32_grid_conversion_with_independent_transmission_dtype():
    source = SpectralGrid(
        SpectralCoordinate.WAVELENGTH_NM, np.array([1000, 1250, 2000], dtype=np.float32)
    )
    target = SpectralCoordinate.WAVENUMBER_CM1
    grid, spectrum = convert_density(source, np.ones(3, dtype=np.float32), target)
    assert grid.points.dtype == grid.integration_weights.dtype == spectrum.dtype == np.float32
    np.testing.assert_array_equal(grid.points, [5000, 8000, 10000])
    np.testing.assert_allclose(spectrum, np.array([0.4, 0.15625, 0.1], dtype=np.float32))
    _, transmission = convert_transmission(
        source, np.array([1.0, 0.5, 0.25], dtype=np.float64), target
    )
    assert transmission.dtype == np.float64
    np.testing.assert_array_equal(transmission, [0.25, 0.5, 1.0])
