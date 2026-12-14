"""Associate spectral energy radiance with its coordinate and sampling."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations import forwarddiff as fd
from orsia_foundations.grid import convert_spectral_grid
from orsia_foundations.precision import Float, FloatArray

from .transfer_inputs import primal, validate_transfer_values

if TYPE_CHECKING:
    from orsia_foundations.grid import SpectralCoordinate, SpectralGrid


@dataclass(frozen=True, eq=False)
class SpectralRadiance[P: Float]:
    """Spectral energy radiance sampled on a fixed spectral grid.

    Attributes:
        grid: Vacuum wavelength in nm or wavenumber in cm-1, including any gaps.
        density: (point,) or (path, point) in W m-2 sr-1 per unit of the grid.
            A Dual appends an axis of directional derivatives. This record borrows
            the supplied density; transfer functions provide fresh results.
    """

    grid: SpectralGrid[P]
    density: FloatArray[P] | fd.Dual[P]

    def __post_init__(self) -> None:
        shape = primal(self.density).shape
        if len(shape) not in (1, 2) or shape[-1] != self.grid.points.size:
            raise ValueError("radiance density must be (point,) or (path, point) on its grid")
        validate_transfer_values(self.grid.points, self.density, shape, "radiance density")

    def to_coordinate(self, coordinate: SpectralCoordinate) -> SpectralRadiance[P]:
        """Convert to a reciprocal spectral coordinate without interpolating.

        Args:
            coordinate: Target coordinate for both values and directions.

        Returns:
            Radiance on the converted grid with densities scaled by the absolute
            coordinate Jacobian. Sampling gaps and the input dtype are preserved.
        """
        target = convert_spectral_grid(self.grid, coordinate)
        if target is self.grid:
            return self
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            factor = self.grid.points[::-1] / target.points
            return SpectralRadiance(target, self.density[..., ::-1] * factor)
