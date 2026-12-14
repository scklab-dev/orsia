"""Integrate direct extinction and surface reflection on separate slant paths."""

from math import pi
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray

from .radiance import SpectralRadiance
from .transfer_inputs import validate_transfer_values

if TYPE_CHECKING:
    from orsia_foundations.grid import SpectralGrid

__all__ = ("direct_surface_radiance", "integrate_path_optical_depth")


def integrate_path_optical_depth[P: Float](
    grid: SpectralGrid[P], lengths_m: FloatArray[P], extinction_per_m: FloatArray[P] | fd.Dual[P]
) -> FloatArray[P] | fd.Dual[P]:
    """Integrate extinction against segment lengths or quadrature weights.

    `lengths_m` has shape `(segment,)` in metres. `extinction_per_m` has shape
    `(segment, point)` in m^-1 and includes scattering out of the direct beam.
    Both share the grid precision. Lengths are fixed; differentiation acts only
    on the supplied extinction. An empty path has established zero extinction.

    Returns:
        Dimensionless slant optical depth `(point,)` with optional directions.

    Raises:
        ValueError: Shapes, precision, bounds or finite arithmetic are invalid.
    """
    if lengths_m.ndim != 1:
        raise ValueError("lengths_m must be a segment vector")
    validate_transfer_values(grid.points, lengths_m, lengths_m.shape, "lengths_m")
    validate_transfer_values(
        grid.points, extinction_per_m, (lengths_m.size, grid.points.size), "extinction_per_m"
    )
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return fd.sum(fd.multiply(extinction_per_m, lengths_m[:, None]), axis=0)
    except FloatingPointError as error:
        raise ValueError("slant optical depth exceeds finite support") from error


def direct_surface_radiance[P: Float](
    grid: SpectralGrid[P],
    *,
    solar_optical_depth: FloatArray[P] | fd.Dual[P],
    viewing_optical_depth: FloatArray[P] | fd.Dual[P],
    reflectance: FloatArray[P] | fd.Dual[P],
    irradiance: FloatArray[P],
    incidence_cosine: float,
) -> SpectralRadiance[P]:
    """Apply both slant transmissions to the direct Lambertian reflection.

    The four spectra share `grid` in shape and precision; irradiance is beam
    normal at the local Sun distance in W m^-2 per grid unit. Depths already
    contain their path lengths; no additional air-mass factor is applied.
    A visibility decision belongs upstream. Incidence and irradiance are fixed.

    Returns:
        Spectral radiance in W m^-2 sr^-1 per grid unit, with optional directions.

    Raises:
        ValueError: Inputs, shared precision or direction counts are incompatible.
    """
    if isinstance(incidence_cosine, fd.Dual) or not 0 <= incidence_cosine <= 1:
        raise ValueError("incidence cosine must be fixed in [0, 1]")
    for name, value in (
        ("solar depth", solar_optical_depth),
        ("view depth", viewing_optical_depth),
        ("reflectance", reflectance),
        ("irradiance", irradiance),
    ):
        validate_transfer_values(
            grid.points,
            value,
            grid.points.shape,
            name,
            upper=1 if name == "reflectance" else np.inf,
        )
    if not isinstance(irradiance, np.ndarray):
        raise ValueError("irradiance must be fixed")
    dtype = grid.points.dtype
    try:
        result = fd.affine_exp_product(
            np.zeros((), dtype=dtype),
            (solar_optical_depth, viewing_optical_depth),
            (-1, -1),
            (
                irradiance,
                np.asarray(incidence_cosine, dtype=dtype),
                np.asarray(1 / pi, dtype=dtype),
                reflectance,
            ),
        )
    except FloatingPointError as error:
        raise ValueError("direct solar radiance exceeds finite support") from error
    return SpectralRadiance(grid, result)
