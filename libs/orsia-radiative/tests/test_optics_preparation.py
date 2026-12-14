"""Exercise the shared optical preparation on synthetic aligned references."""

from dataclasses import replace

import numpy as np
import pytest

from orsia_atmosphere.column import (
    LayerAtmosphere,
    LevelAtmosphere,
    integrate_profile,
    integrate_water_density_products,
)
from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralCoverage, SpectralGrid
from orsia_radiative.absorption import fixed_table_absorption
from orsia_radiative.preparation import (
    LineAbsorption,
    MTCKDWater,
    WaterDensityProducts,
    prepare_optics,
)
from orsia_spectroscopy.continuum import evaluate_mt_ckd_water_continuum
from orsia_spectroscopy.cross_sections import LayerCrossSections, evaluate_line_cross_sections
from orsia_spectroscopy.references import (
    LineSpectroscopy,
    PartitionFunctionTable,
    SpectralLineTable,
    WaterContinuumReference,
)


def f64(values):
    return np.array(values, dtype=np.float64)


COORD = SpectralCoordinate.WAVENUMBER_CM1
WATER = GasSpecies("H2O")
GRID = SpectralGrid(COORD, f64([1000, 1002, 1005, 1008]))


def column(amount=0.01):
    levels = LevelAtmosphere(
        f64([0, 100, 300]),
        f64([100000, 90000, 70000]),
        f64([300, 290, 280]),
        (WATER,),
        f64([[amount], [amount / 2], [amount / 3]]),
        abundance_convention="dry_air",
    )
    atmosphere = integrate_profile(levels)
    return atmosphere, WaterDensityProducts(atmosphere, *integrate_water_density_products(levels))


def line(isotope=1, *, local=False, species=WATER):
    columns = f64([[1003, 1e-21 / isotope, 0, 0.1, 0.14, 0.5, 0]]).T
    reference = LineSpectroscopy(
        species,
        (SpectralLineTable(1, isotope, (900, 1100), *columns),),
        PartitionFunctionTable(1, isotope, f64([270, 310]), f64([2, 3])),
        3e-26,
    )
    return LineAbsorption(
        reference, 25, 0, 0.02, "lorentz", "mt_ckd_local" if local else "truncated"
    )


def continuum():
    knots = f64([980, 990, 1000, 1010, 1020, 1030])
    return WaterContinuumReference(
        knots,
        np.full_like(knots, 1e-22),
        np.full_like(knots, 5e-23),
        np.ones_like(knots),
        101325,
        296,
        (270, 310),
    )


def test_prepare_applies_water_continuum_once_after_two_isotopes():
    atmosphere, products = column()
    reference = continuum()
    water = MTCKDWater(reference, products)
    scattering = np.full((2, 4), 0.01, dtype=np.float64)
    lines = (line(local=True), line(2, local=True))
    optics = prepare_optics(atmosphere, GRID, lines=lines, water=water, rayleigh_depth=scattering)
    assert optics.grid is GRID and optics.rayleigh_depth is scattering
    quantities = atmosphere.gas_molecules_m2
    sigma = sum(
        evaluate_line_cross_sections(
            item.reference,
            GRID,
            pressure_pa=atmosphere.pressure_pa,
            temperature_k=atmosphere.temperature_k,
            wing_cutoff_cm1=25,
            max_abs_pressure_shift_ref_cm1=0,
            profile="lorentz",
            self_fraction=0.02,
            line_convention="mt_ckd_local",
        )
        for item in lines
    )
    a, b = evaluate_mt_ckd_water_continuum(reference, GRID, temperature_k=atmosphere.temperature_k)
    expected_continuum = a * products.self_product[:, None] + b * products.foreign_product[:, None]
    np.testing.assert_allclose(
        optics.absorption_depth, quantities * sigma + expected_continuum, rtol=2e-15
    )
    lines_only = prepare_optics(atmosphere, GRID, lines=(line(),), water="lines_only")
    # The same reference at a different pressure is evaluated again, not reused.
    shifted = LayerAtmosphere(
        atmosphere.altitude_boundaries_m,
        atmosphere.pressure_pa * 0.9,
        atmosphere.temperature_k,
        atmosphere.species,
        atmosphere.dry_air_molecules_m2,
        atmosphere.gas_molecules_m2,
    )
    recomputed = prepare_optics(shifted, GRID, lines=(line(),), water="lines_only")
    assert not np.array_equal(recomputed.absorption_depth, lines_only.absorption_depth)


def test_prepare_rejects_mixed_water_conventions_and_unestablished_inputs():
    wet, products = column()
    dry, _ = column(amount=0)
    water = MTCKDWater(continuum(), products)
    np.testing.assert_array_equal(
        prepare_optics(dry, GRID, lines=(line(local=True),), water=water).absorption_depth,
        np.zeros((2, 4), dtype=np.float64),
    )
    for wrong in (None, replace(products, column=dry)):
        with pytest.raises(ValueError, match="receiving column"):
            prepare_optics(
                wet, GRID, lines=(line(local=True),), water=replace(water, products=wrong)
            )
    with pytest.raises(ValueError, match="must be mt_ckd_local"):
        prepare_optics(wet, GRID, lines=(line(),), water=water)
    with pytest.raises(ValueError, match="must be truncated"):
        prepare_optics(wet, GRID, lines=(line(local=True),), water="lines_only")
    with pytest.raises(ValueError, match="wet column"):
        prepare_optics(wet, GRID, water="lines_only")
    with pytest.raises(ValueError, match="duplicate line isotope"):
        prepare_optics(wet, GRID, lines=(line(), line()), water="lines_only")
    with pytest.raises(ValueError, match="unknown line absorption species"):
        prepare_optics(dry, GRID, lines=(line(species=GasSpecies("CO2")),), water="lines_only")


def test_fixed_reuse_checks_grid_metadata_and_rejects_double_counting():
    wet, products = column()
    coefficients = np.full((2, 4), 5e-26, dtype=np.float64)
    fixed = LayerCrossSections(
        WATER,
        None,
        "cross_section",
        GRID,
        wet.temperature_k,
        wet.pressure_pa,
        coefficients,
        wet.altitude_boundaries_m,
    )
    np.testing.assert_allclose(
        prepare_optics(wet, GRID, fixed_tables=(fixed,), water="lines_only").absorption_depth,
        coefficients * wet.gas_molecules_m2,
    )
    with pytest.raises(ValueError, match="not a fixed water table"):
        prepare_optics(wet, GRID, fixed_tables=(fixed,), water=MTCKDWater(continuum(), products))
    with pytest.raises(ValueError, match="overlapping fixed and dynamic"):
        prepare_optics(wet, GRID, fixed_tables=(fixed,), lines=(line(),), water="lines_only")
    for grid in (
        SpectralGrid(COORD, GRID.points, breaks=(2,)),
        SpectralGrid(COORD, GRID.points, coverage=SpectralCoverage(COORD, ((1000, 1008),))),
    ):
        with pytest.raises(ValueError, match="breaks and coverage"):
            fixed_table_absorption(wet, grid, (fixed,))
