"""Propagate known layer sources through a plane-parallel column."""

from typing import TYPE_CHECKING

from orsia_foundations.forwarddiff import Dual
from orsia_foundations.precision import Float, FloatArray

from . import _transfer
from .radiance import SpectralRadiance
from .transfer_inputs import pack, primal, unpack, validate_transfer_values

if TYPE_CHECKING:
    from orsia_foundations.grid import SpectralGrid


def schwarzschild[P: Float](
    grid: SpectralGrid[P],
    *,
    vertical_extinction_depth: FloatArray[P] | Dual[P],
    view_zenith_cosine: float,
    source_function: FloatArray[P] | Dual[P],
    incident_radiance: FloatArray[P] | Dual[P],
) -> SpectralRadiance[P]:
    """Integrate emission or a known scattering source toward the observer in C++.

    Layers run from the surface to the top. An empty column transmits the incident
    spectrum unchanged. The optical depths and radiance fields may carry Dual
    directions; the grid and viewing geometry are fixed. At physical bounds,
    derivatives describe admissible one-sided perturbations.

    Args:
        grid: Spectral sampling and density unit.
        vertical_extinction_depth: Finite nonnegative dimensionless (layer, point)
            vertical optical depths.
        view_zenith_cosine: Fixed cosine toward the observer in (0, 1]. The solver
            divides each vertical depth by this cosine.
        source_function: Nonnegative source constant within each layer, in
            radiance units, with the same shape as the optical depths.
        incident_radiance: Nonnegative (point,) upwelling radiance at the lower boundary.

    Returns:
        Spectral radiance at the observer, computed in the input dtype.

    Raises:
        ValueError: Incompatible shapes, precision, directions or physical values.
    """
    if isinstance(view_zenith_cosine, Dual) or not 0 < view_zenith_cosine <= 1:
        raise ValueError("view_zenith_cosine must be fixed and in (0, 1]")
    depth = primal(vertical_extinction_depth)
    if depth.ndim != 2:
        raise ValueError("vertical_extinction_depth must be (layer, point)")
    layers = depth.shape[0]
    points = grid.points
    shape = (layers, points.size)
    validate_transfer_values(points, vertical_extinction_depth, shape, "vertical_extinction_depth")
    validate_transfer_values(points, source_function, shape, "source_function")
    validate_transfer_values(points, incident_radiance, points.shape, "incident_radiance")
    buffers, width = pack(vertical_extinction_depth, source_function, incident_radiance)
    return SpectralRadiance(
        grid,
        unpack(_transfer.schwarzschild(buffers, width, layers, points.size, view_zenith_cosine)),
    )
