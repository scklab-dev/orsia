"""Specify vertical optical properties and evaluate direct column transmission."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, overload

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray

from . import _transfer
from .transfer_inputs import pack, primal, unpack, validate_transfer_values

if TYPE_CHECKING:
    from orsia_foundations.grid import SpectralGrid

    from .aerosol import AerosolOptics

__all__ = ("AtmosphericOptics", "transmission")


@dataclass(frozen=True, eq=False)
class AtmosphericOptics[P: Float]:
    """Vertical constituent depths on common layers, from the surface to the top.

    Attributes:
        grid: Shared spectral sampling and native precision.
        absorption_depth: Dimensionless (layer, point) absorption excluding aerosol.
        rayleigh_depth: Dimensionless Rayleigh scattering on the same support, or None.
        aerosol: Optional aerosol extinction, scattering and asymmetry on that support.

    Arrays and Duals are borrowed. Keep them stable and align their physical supports.
    """

    grid: SpectralGrid[P]
    absorption_depth: FloatArray[P] | fd.Dual[P] = field(kw_only=True)
    rayleigh_depth: FloatArray[P] | fd.Dual[P] | None = field(default=None, kw_only=True)
    aerosol: AerosolOptics[P] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        points = self.grid.points
        depth = primal(self.absorption_depth)
        if depth.ndim != 2 or depth.shape[0] == 0:
            raise ValueError("absorption_depth must describe at least one (layer, point)")
        shape = (depth.shape[0], points.size)
        validate_transfer_values(points, self.absorption_depth, shape, "absorption_depth")
        if self.rayleigh_depth is not None:
            validate_transfer_values(points, self.rayleigh_depth, shape, "rayleigh_depth")
        if self.aerosol is not None:
            validate_transfer_values(
                points, self.aerosol.extinction_depth, shape, "aerosol extinction_depth"
            )


@overload
def transmission[P: Float](
    grid: SpectralGrid[P], *, vertical_extinction_depth: FloatArray[P], zenith_cosine: float
) -> FloatArray[P]: ...
@overload
def transmission[P: Float](
    grid: SpectralGrid[P], *, vertical_extinction_depth: fd.Dual[P], zenith_cosine: float
) -> fd.Dual[P]: ...
def transmission[P: Float](
    grid: SpectralGrid[P],
    *,
    vertical_extinction_depth: FloatArray[P] | fd.Dual[P],
    zenith_cosine: float,
) -> FloatArray[P] | fd.Dual[P]:
    """Return direct-beam transmission including all specified extinction.

    Args:
        grid: Column spectral sampling.
        vertical_extinction_depth: Dimensionless (layer, point) extinction.
        zenith_cosine: Positive propagation cosine in (0, 1], held fixed.

    Returns:
        Dimensionless (point,) transmission computed in the input dtype, with directions
        if the depths are Dual. Scattered-in and emitted radiance are excluded.

    Raises:
        ValueError: A depth, shape, dtype or cosine is invalid.
    """
    if isinstance(zenith_cosine, fd.Dual) or not 0 < zenith_cosine <= 1:
        raise ValueError("zenith_cosine must be fixed and in (0, 1]")
    depth = primal(vertical_extinction_depth)
    if depth.ndim != 2:
        raise ValueError("vertical_extinction_depth must be (layer, point)")
    validate_transfer_values(
        grid.points,
        vertical_extinction_depth,
        (depth.shape[0], grid.points.size),
        "vertical_extinction_depth",
    )
    buffers, width = pack(vertical_extinction_depth)
    return unpack(
        _transfer.column_transmission(
            buffers, width, depth.shape[0], grid.points.size, zenith_cosine
        ),
    )
