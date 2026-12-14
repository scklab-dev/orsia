"""Prepare layer optics before selecting a transfer solver."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from orsia_foundations.precision import FloatArray
from orsia_foundations.species import GasSpecies

from .absorption import (
    fixed_table_absorption,
    layer_absorption_optical_depth,
    layer_water_continuum_optical_depth,
)
from .column import AtmosphericOptics

if TYPE_CHECKING:
    from orsia_atmosphere.column import LayerAtmosphere
    from orsia_foundations.grid import SpectralGrid
    from orsia_spectroscopy.cross_sections import LayerCrossSections
    from orsia_spectroscopy.references import LineSpectroscopy, WaterContinuumReference

    from .aerosol import AerosolOptics

__all__ = ("LineAbsorption", "MTCKDWater", "WaterDensityProducts", "prepare_optics")
_WATER = GasSpecies("H2O")


@dataclass(frozen=True, eq=False)
class LineAbsorption:
    """One isotope's line convention and explicit broadening inputs.

    Cutoff and shift bound are in cm^-1 at the conventions of Spectroscopy.
    Self fractions are scalar or `(layer,)`, borrowed for evaluation.
    """

    reference: LineSpectroscopy
    wing_cutoff_cm1: float
    shift_bound_cm1: float
    self_fraction: float | FloatArray[np.float64] = 0.0
    profile: Literal["voigt", "doppler", "lorentz"] = "voigt"
    line_convention: Literal["truncated", "mt_ckd_local"] = "truncated"


@dataclass(frozen=True, eq=False)
class WaterDensityProducts:
    """Integrals of water squared and water times dry-air densities, in molecules² m^-5.

    Arrays are borrowed. The caller establishes the two integrals for the exact
    layers and molecular state identified by `column`, not just the same shape.
    """

    column: LayerAtmosphere[np.float64]
    self_product: FloatArray[np.float64]
    foreign_product: FloatArray[np.float64]


@dataclass(frozen=True, eq=False)
class MTCKDWater:
    """Pair the local water-line convention with one whole-species continuum reference."""

    reference: WaterContinuumReference
    products: WaterDensityProducts | None = None


def prepare_optics(
    atmosphere: LayerAtmosphere[np.float64],
    grid: SpectralGrid[np.float64],
    *,
    lines: tuple[LineAbsorption, ...] = (),
    fixed_tables: tuple[LayerCrossSections[np.float64], ...] = (),
    water: Literal["lines_only"] | MTCKDWater,
    rayleigh_depth: FloatArray[np.float64] | None = None,
    aerosol: AerosolOptics[np.float64] | None = None,
) -> AtmosphericOptics[np.float64]:
    """Assemble optical constituents in float64 without invoking a transfer solver.

    Evaluate dynamic line references at the receiving column's pressure and
    temperature. Each isotope contributes its natural weight, without further
    abundance normalization. Fixed tables must cover the same axes and states;
    their additional broadening metadata must be matched by the caller before
    reuse. They cannot overlap a species evaluated with dynamic lines. In a wet
    column the water model requires line coefficients. `MTCKDWater` requires
    MT_CKD local lines and density products for the receiving column; the
    continuum is added exactly once, after all water isotopes. Dry columns
    need no water density products or spectral water data.

    Returns:
        Vertical optical depths with the given scattering constituents on the same grid.

    Raises:
        ValueError: A spectral or physical input is missing, incompatible or outside its support.
    """
    if water != "lines_only" and not isinstance(water, MTCKDWater):
        raise ValueError("choose lines_only or an MT_CKD water model")
    water_present = _WATER in atmosphere.species and np.any(
        atmosphere.gas_molecules_m2[:, atmosphere.species.index(_WATER)] > 0
    )
    fixed = {table.species for table in fixed_tables}
    if isinstance(water, MTCKDWater) and _WATER in fixed:
        raise ValueError("MT_CKD requires local water-line references, not a fixed water table")
    depth = fixed_table_absorption(atmosphere, grid, fixed_tables).absorption_depth
    assert isinstance(depth, np.ndarray)
    indices, coefficients = _line_coefficients(
        atmosphere, grid, lines, fixed, isinstance(water, MTCKDWater), water_present
    )
    if water_present and _WATER not in fixed and atmosphere.species.index(_WATER) not in indices:
        raise ValueError("the wet column requires water line absorption")
    if coefficients:
        depth += layer_absorption_optical_depth(
            atmosphere.gas_molecules_m2[:, indices], np.stack(coefficients, axis=1)
        )
    if water_present and isinstance(water, MTCKDWater):
        depth += _continuum_depth(atmosphere, grid, water)
    return AtmosphericOptics(
        grid, absorption_depth=depth, rayleigh_depth=rayleigh_depth, aerosol=aerosol
    )


def _line_coefficients(
    atmosphere: LayerAtmosphere[np.float64],
    grid: SpectralGrid[np.float64],
    models: tuple[LineAbsorption, ...],
    fixed: set[GasSpecies],
    local_water: bool,
    water_present: bool,
) -> tuple[list[int], list[FloatArray[np.float64]]]:
    from orsia_spectroscopy.cross_sections import evaluate_line_cross_sections

    indices = []
    coefficients = []
    isotopes = set()
    for model in models:
        reference = model.reference
        species = reference.species
        partition = reference.partition_table
        key = (partition.molecule_id, partition.isotopologue_id)
        if species in fixed or key in isotopes:
            raise ValueError("duplicate line isotope or overlapping fixed and dynamic coefficients")
        isotopes.add(key)
        convention = "mt_ckd_local" if local_water and species == _WATER else "truncated"
        if model.line_convention != convention:
            raise ValueError(
                f"{species} line convention must be {convention} for the requested model"
            )
        if species == _WATER and not water_present:
            continue
        if species not in atmosphere.species:
            raise ValueError(f"unknown line absorption species: {species}")
        indices.append(atmosphere.species.index(species))
        coefficients.append(
            evaluate_line_cross_sections(
                reference,
                grid,
                pressure_pa=atmosphere.pressure_pa,
                temperature_k=atmosphere.temperature_k,
                wing_cutoff_cm1=model.wing_cutoff_cm1,
                max_abs_pressure_shift_ref_cm1=model.shift_bound_cm1,
                self_fraction=model.self_fraction,
                profile=model.profile,
                line_convention=model.line_convention,
            )
        )
    return indices, coefficients


def _continuum_depth(
    atmosphere: LayerAtmosphere[np.float64], grid: SpectralGrid[np.float64], water: MTCKDWater
) -> FloatArray[np.float64]:
    from orsia_spectroscopy.continuum import evaluate_mt_ckd_water_continuum

    products = water.products
    if products is None or products.column is not atmosphere:
        raise ValueError("MT_CKD needs water density products on the receiving column")
    self_coeff, foreign_coeff = evaluate_mt_ckd_water_continuum(
        water.reference, grid, temperature_k=atmosphere.temperature_k
    )
    return layer_water_continuum_optical_depth(
        self_coefficients_m5=self_coeff,
        foreign_coefficients_m5=foreign_coeff,
        self_density_product_m5_inv=products.self_product,
        foreign_density_product_m5_inv=products.foreign_product,
    )
