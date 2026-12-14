"""Compose molecular absorption depths for vertical layers."""

from typing import TYPE_CHECKING, overload

import numpy as np

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype

from . import _transfer
from .column import AtmosphericOptics
from .transfer_inputs import pack, primal, unpack

if TYPE_CHECKING:
    from collections.abc import Sequence

    from orsia_atmosphere.column import LayerAtmosphere
    from orsia_foundations.grid import SpectralGrid
    from orsia_spectroscopy.cross_sections import LayerCrossSections

__all__ = (
    "fixed_table_absorption",
    "layer_absorption_optical_depth",
    "layer_water_continuum_optical_depth",
)


def fixed_table_absorption[P: Float](
    atmosphere: LayerAtmosphere[P],
    grid: SpectralGrid[P],
    tables: Sequence[LayerCrossSections[P]],
) -> AtmosphericOptics[P]:
    """Compose absorption from fixed tables after checking physical alignment.

    Each selected table applies to one whole gas. The calculation matches by
    species and uses the receiving column's molecular amounts. Reusing fixed
    coefficients assumes unchanged broadening conditions, which the table does
    not record beyond pressure and temperature. The caller checks that assumption.

    Args:
        atmosphere: Integrated molecular amounts and their vertical layer state.
        grid: Destination grid. Each table must match points, breaks and declared coverage.
        tables: Whole-gas cross-section tables, one per selected species. Unselected
            species contribute zero. Empty selection gives transparent optics.
            Prepare isotopologue combinations or separate continuum explicitly.

    Returns:
        Vertical absorption on the supplied grid, with no scattering.

    Raises:
        ValueError: A table has an incompatible species, kind, layer or spectral
            support, dtype or coefficients, or the result is nonfinite.
    """
    amounts = atmosphere.gas_molecules_m2
    require_same_float_dtype(amounts, grid.points)
    selected = set()
    indices = []
    sections = []
    for table in tables:
        if table.kind != "cross_section" or table.isotopologue is not None:
            raise ValueError("fixed absorption requires whole-gas cross-section tables")
        if table.species not in atmosphere.species or table.species in selected:
            raise ValueError(f"unknown or duplicate absorption species: {table.species}")
        _check_table_alignment(atmosphere, grid, table)
        selected.add(table.species)
        indices.append(atmosphere.species.index(table.species))
        sections.append(table.cross_sections_m2_per_molecule)
    coefficients = (
        np.stack(sections, axis=1)
        if sections
        else np.empty((amounts.shape[0], 0, grid.points.size), dtype=amounts.dtype)
    )
    return AtmosphericOptics(
        grid, absorption_depth=layer_absorption_optical_depth(amounts[:, indices], coefficients)
    )


@overload
def layer_absorption_optical_depth[T: (FloatArray[np.float32], fd.Dual[np.float32])](
    gas_molecules_m2: T, cross_sections_m2_per_molecule: FloatArray[np.float32]
) -> T: ...
@overload
def layer_absorption_optical_depth[T: (FloatArray[np.float64], fd.Dual[np.float64])](
    gas_molecules_m2: T, cross_sections_m2_per_molecule: FloatArray[np.float64]
) -> T: ...
@overload
def layer_absorption_optical_depth[P: Float](
    gas_molecules_m2: FloatArray[P], cross_sections_m2_per_molecule: FloatArray[P]
) -> FloatArray[P]: ...
@overload
def layer_absorption_optical_depth[P: Float](
    gas_molecules_m2: fd.Dual[P], cross_sections_m2_per_molecule: FloatArray[P] | fd.Dual[P]
) -> fd.Dual[P]: ...
@overload
def layer_absorption_optical_depth[P: Float](
    gas_molecules_m2: FloatArray[P], cross_sections_m2_per_molecule: fd.Dual[P]
) -> fd.Dual[P]: ...
def layer_absorption_optical_depth[P: Float](
    gas_molecules_m2: FloatArray[P] | fd.Dual[P],
    cross_sections_m2_per_molecule: FloatArray[P] | fd.Dual[P],
) -> FloatArray[P] | fd.Dual[P]:
    """Sum the product of molecular amount and cross section over gases.

    Args:
        gas_molecules_m2: Nonnegative amounts in molecules per m², in (layer, gas)
            order, per unit horizontal area. May carry Dual directions.
        cross_sections_m2_per_molecule: Nonnegative cross sections in m² per
            molecule, in (layer, gas, spectral point) order. The caller aligns
            layers, species, and isotope abundance conventions with the amounts.
            May carry Dual directions.

    Returns:
        Dimensionless vertical absorption depths in (layer, spectral point) order,
        computed in the common float32 or float64 dtype. If either input is Dual,
        the result is Dual and propagates both product-rule terms. Two Dual inputs
        must share the direction count. An empty gas axis describes transparent layers.

    Raises:
        ValueError: Inputs have incompatible dtypes or axes, no spectral points,
            invalid values, or any depth or direction exceeds finite support in the input dtype.
    """
    amounts = primal(gas_molecules_m2)
    sigma = primal(cross_sections_m2_per_molecule)
    if (
        amounts.ndim != 2
        or sigma.ndim != 3
        or sigma.shape[:2] != amounts.shape
        or sigma.shape[2] == 0
    ):
        raise ValueError("expected matching (layer, gas) and (layer, gas, point) arrays")
    require_same_float_dtype(amounts, sigma)
    _require_nonnegative_finite(amounts)
    _require_nonnegative_finite(sigma)
    buffers, width = pack(gas_molecules_m2, cross_sections_m2_per_molecule)
    return unpack(_transfer.absorption(buffers, width, sigma.shape))


def layer_water_continuum_optical_depth[P: Float](
    *,
    self_coefficients_m5: FloatArray[P],
    foreign_coefficients_m5: FloatArray[P],
    self_density_product_m5_inv: FloatArray[P],
    foreign_density_product_m5_inv: FloatArray[P],
) -> FloatArray[P]:
    """Calculate the vertical water continuum depth for each layer and spectral point.

    Args:
        self_coefficients_m5: Water self continuum in m^5/molecule², (layer, point).
        foreign_coefficients_m5: Water foreign continuum in m^5/molecule², (layer, point).
        self_density_product_m5_inv: Integrals of squared H2O density in molecule²/m^5, (layer,).
        foreign_density_product_m5_inv: Integrals of H2O times dry-air density in
            molecule²/m^5, (layer,). Align layer order and spectral points across all inputs.

    Returns:
        New dimensionless (layer, point) depths. Within each layer the coefficients
        are held fixed, and each is multiplied by its corresponding density-product
        integral. The result keeps the common input dtype. For inputs outside the
        float32 range in these units, form the products in float64 before any
        conversion. Add these depths to separately calculated local-line depths.

    Raises:
        ValueError: Input dtypes differ or are unsupported, axes are incompatible
            or empty, input values are negative
            or nonfinite, or the depth is nonfinite.
    """
    shape = self_coefficients_m5.shape
    if (
        self_coefficients_m5.ndim != 2
        or not self_coefficients_m5.size
        or foreign_coefficients_m5.shape != shape
        or self_density_product_m5_inv.shape != shape[:1]
        or foreign_density_product_m5_inv.shape != shape[:1]
    ):
        raise ValueError("expected matching (layer, point) and (layer,) continuum arrays")
    require_same_float_dtype(
        self_coefficients_m5,
        foreign_coefficients_m5,
        self_density_product_m5_inv,
        foreign_density_product_m5_inv,
    )
    _require_nonnegative_finite(self_coefficients_m5)
    _require_nonnegative_finite(foreign_coefficients_m5)
    _require_nonnegative_finite(self_density_product_m5_inv)
    _require_nonnegative_finite(foreign_density_product_m5_inv)
    with np.errstate(over="ignore", invalid="ignore"):
        depth = (
            self_density_product_m5_inv[:, None] * self_coefficients_m5
            + foreign_density_product_m5_inv[:, None] * foreign_coefficients_m5
        )
    if not np.isfinite(depth).all():
        raise ValueError("water continuum depth must be finite")
    return depth


def _require_nonnegative_finite(values: FloatArray[Float]) -> None:
    """Check the physical domain of absorption and molecular amounts.

    Raises:
        ValueError: An input is nonfinite or negative.
    """
    if not np.all(np.isfinite(values) & (values >= 0)):
        raise ValueError("absorption inputs must be finite and nonnegative")


def _check_table_alignment[P: Float](
    atmosphere: LayerAtmosphere[P], grid: SpectralGrid[P], table: LayerCrossSections[P]
) -> None:
    """Check recorded physical coordinates before coefficient contraction.

    Raises:
        ValueError: Table grids, state, axis lengths or precision do not match.
    """
    require_same_float_dtype(
        grid.points,
        table.grid.points,
        table.height_edges_m,
        table.pressure_pa,
        table.temperature_k,
        table.cross_sections_m2_per_molecule,
    )
    if not grid.has_same_points(table.grid):
        raise ValueError("cross-section samples must match the destination spectral grid")
    if grid.breaks != table.grid.breaks or grid.coverage.intervals != table.grid.coverage.intervals:
        raise ValueError("cross-section breaks and coverage must match the destination grid")
    for expected, actual in (
        (atmosphere.altitude_boundaries_m, table.height_edges_m),
        (atmosphere.pressure_pa, table.pressure_pa),
        (atmosphere.temperature_k, table.temperature_k),
    ):
        if not np.array_equal(expected, actual):
            raise ValueError("cross-section layer interfaces and pressure/temperature must match")
    if table.cross_sections_m2_per_molecule.shape != (
        atmosphere.pressure_pa.size,
        grid.points.size,
    ):
        raise ValueError("cross-section values must match layers and spectral points")
