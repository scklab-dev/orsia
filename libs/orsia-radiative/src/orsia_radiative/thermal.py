"""Evaluate thermal emission from absorption-only LTE columns."""

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.forwarddiff import Dual
from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.precision import Float, FloatArray

from . import _transfer
from .radiance import SpectralRadiance
from .transfer_inputs import active, pack, primal, unpack, validate_transfer_values

if TYPE_CHECKING:
    from .column import AtmosphericOptics

__all__ = ("ThermalEmissionTerms", "radiance", "column_terms")


@dataclass(frozen=True, eq=False)
class ThermalEmissionTerms[P: Float]:
    """Components of thermal radiance on the same column grid.

    Attributes:
        surface: Direct surface emission reaching the observer.
        atmosphere: Direct atmospheric emission reaching the observer.
        reflected: Atmospheric emission reflected by the surface then transmitted.
    """

    surface: SpectralRadiance[P]
    atmosphere: SpectralRadiance[P]
    reflected: SpectralRadiance[P]


def radiance[P: Float](
    column: AtmosphericOptics[P],
    *,
    layer_temperatures_k: FloatArray[P] | Dual[P],
    surface_temperature_k: float | P | Dual[P],
    surface_emissivity: FloatArray[P] | Dual[P],
    view_zenith_cosine: float,
    angular_order: int = 32,
) -> SpectralRadiance[P]:
    """Return total thermal radiance at the top of an absorbing column in LTE.

    Args:
        column: Bottom-to-top optical depths, including purely absorbing aerosol.
        layer_temperatures_k: Positive (layer,) temperatures in K, optionally Dual.
        surface_temperature_k: Positive scalar temperature in K. Python scalars
            are rounded to the grid dtype; NumPy scalars and Duals must match it.
        surface_emissivity: Lambertian (point,) emissivity, optionally Dual.
        view_zenith_cosine: Fixed cosine toward the observer in (0, 1].
        angular_order: Gauss-Legendre order for downwelling integration, at least 2.

    Returns:
        Thermal spectrum including emission and surface-reflected downwelling flux.
        The top has no thermal illumination. At physical bounds, Dual directions
        describe admissible one-sided perturbations. The local Planck source and its
        directions use float64 intermediates and are rounded before transport in the grid dtype.

    Raises:
        ValueError: Invalid support, physical values or nonzero scattering/directions,
            or a local Planck source, result or direction exceeds finite support in the grid dtype.
    """
    return SpectralRadiance(
        column.grid,
        _column(
            column,
            layer_temperatures_k,
            surface_temperature_k,
            surface_emissivity,
            view_zenith_cosine,
            angular_order,
            False,
        ),
    )


def column_terms[P: Float](
    column: AtmosphericOptics[P],
    *,
    layer_temperatures_k: FloatArray[P] | Dual[P],
    surface_temperature_k: float | P | Dual[P],
    surface_emissivity: FloatArray[P] | Dual[P],
    view_zenith_cosine: float,
    angular_order: int = 32,
) -> ThermalEmissionTerms[P]:
    """Evaluate the three contributions separately using the total radiance solver.

    Args:
        column: Absorbing LTE column as in :func:`radiance`.
        layer_temperatures_k: Positive (layer,) temperatures in K, optionally Dual.
        surface_temperature_k: Positive scalar temperature in K, with the dtype
            rules of :func:`radiance`.
        surface_emissivity: Lambertian (point,) emissivity, optionally Dual.
        view_zenith_cosine: Fixed cosine toward the observer in (0, 1].
        angular_order: Gauss-Legendre order for downwelling integration, at least 2.

    Returns:
        Direct surface emission, atmosphere and reflected spectra at the observer.

    Raises:
        ValueError: Invalid support, physical values or nonzero scattering/directions.
    """
    result = _column(
        column,
        layer_temperatures_k,
        surface_temperature_k,
        surface_emissivity,
        view_zenith_cosine,
        angular_order,
        True,
    )
    grid = column.grid
    return ThermalEmissionTerms(
        SpectralRadiance(grid, result[0]),
        SpectralRadiance(grid, result[1]),
        SpectralRadiance(grid, result[2]),
    )


def _column[P: Float](
    column: AtmosphericOptics[P],
    temperatures: FloatArray[P] | Dual[P],
    surface_temperature: float | P | Dual[P],
    emissivity: FloatArray[P] | Dual[P],
    mu: float,
    angular_order: int,
    terms: bool,
) -> FloatArray[P] | Dual[P]:
    points = column.grid.points
    if isinstance(mu, Dual) or not 0 < mu <= 1:
        raise ValueError("view_zenith_cosine must be fixed and in (0, 1]")
    if type(angular_order) is not int or angular_order < 2:
        raise ValueError("angular_order must be an integer >= 2")
    aerosol = column.aerosol
    if active(column.rayleigh_depth) or (aerosol is not None and active(aerosol.scattering_depth)):
        raise ValueError("LTE column transfer does not support scattering or its directions")
    layers = _layer_temperatures(points, temperatures)
    if column.absorption_depth.shape[0] != layers:
        raise ValueError("layer_temperatures_k must match the column layers")
    temperature = _surface_temperature(points, surface_temperature)
    validate_transfer_values(points, emissivity, points.shape, "surface_emissivity", upper=1.0)
    buffers, width = pack(
        points,
        column.absorption_depth,
        temperatures,
        temperature,
        emissivity,
        None if aerosol is None else aerosol.extinction_depth,
    )
    return unpack(
        _transfer.thermal_column(
            buffers,
            width,
            layers,
            points.size,
            column.grid.coordinate is SpectralCoordinate.WAVENUMBER_CM1,
            mu,
            _quadrature(angular_order),
            terms,
        ),
    )


def _layer_temperatures[P: Float](points: FloatArray[P], field: FloatArray[P] | Dual[P]) -> int:
    values = primal(field)
    validate_transfer_values(points, field, (values.size,), "layer_temperatures_k")
    if np.any(values == 0):
        raise ValueError("layer_temperatures_k must be positive")
    return values.size


def _surface_temperature[P: Float](
    points: FloatArray[P], value: float | P | Dual[P]
) -> FloatArray[P] | Dual[P]:
    if isinstance(value, Dual):
        if validate_transfer_values(points, value, (), "surface_temperature_k").item() == 0:
            raise ValueError("surface_temperature_k must be positive")
        return value
    if isinstance(value, np.generic) and value.dtype != points.dtype:
        raise ValueError("surface_temperature_k must share the spectral dtype")
    if not isinstance(value, (float, int, np.floating)):
        raise ValueError("surface_temperature_k must be a Python or NumPy scalar or scalar Dual")
    with np.errstate(over="ignore", under="ignore"):
        sample = np.asarray(value, dtype=points.dtype)
    if not np.isfinite(sample) or sample <= 0:
        raise ValueError("surface_temperature_k must be scalar, positive and within finite support")
    return sample


@lru_cache(maxsize=8)
def _quadrature(order: int) -> FloatArray[np.float64]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    rule = np.column_stack(((nodes + 1) / 2, weights))
    rule.setflags(write=False)
    return rule
