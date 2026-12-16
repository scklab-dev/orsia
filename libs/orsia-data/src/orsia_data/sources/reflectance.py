"""Describe native surface reflectance bands from products or simulations."""

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from orsia_data.errors import InconsistentProduct
from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.time import validate_utc_epoch
from orsia_geometry.remap.grids.affine import RasterGrid

if TYPE_CHECKING:
    from datetime import datetime

    from orsia_foundations.arrays import FloatDenseMatrix, MaskRC
    from orsia_foundations.bands import BandResponse


@dataclass(frozen=True, eq=False)
class BandMetadata:
    """Native band support and quality before spatial selection.

    Attributes:
        band: Source-local band identifier.
        grid: Full native raster.
        acquired_at: UTC acquisition instant if known.
        centre_nm: Declared centre in vacuum nm if known.
        quality: Scope of the validity mask and any quality notes.
        sun_deg: Mean (zenith, azimuth) in degrees if known.
        view_deg: Mean (zenith, azimuth) in degrees if known.
        cloud_percent: Whole-tile cloudy pixel percentage, not a screening rule.
        uncertainty: Dimensionless absolute standard uncertainty, uniform if known.
        tile: Source-local tile identifier, if applicable.
    """

    band: str
    grid: RasterGrid
    acquired_at: datetime | None
    centre_nm: float | None
    quality: str
    sun_deg: tuple[float, float] | None = None
    view_deg: tuple[float, float] | None = None
    cloud_percent: float | None = None
    uncertainty: float | None = None
    tile: str | None = None

    def __post_init__(self) -> None:
        if self.acquired_at is not None:
            validate_utc_epoch(self.acquired_at)
        if self.centre_nm is not None and not 0 < self.centre_nm < np.inf:
            raise InconsistentProduct("invalid central wavelength")
        if self.cloud_percent is not None and not 0 <= self.cloud_percent <= 100:
            raise InconsistentProduct("invalid cloud percentage")
        if self.uncertainty is not None and not 0 <= self.uncertainty < np.inf:
            raise InconsistentProduct("invalid standard uncertainty")
        for pair in (self.sun_deg, self.view_deg):
            if pair is not None and not (0 <= pair[0] <= 180 and 0 <= pair[1] <= 360):
                raise InconsistentProduct("invalid acquisition angles")


@dataclass(frozen=True, eq=False)
class SurfaceReflectanceBand:
    """Dimensionless band averages on a raster from a product or simulation.

    Attributes:
        reflectance: Float32 or float64 values in (row, column) order. Valid values
            must be finite and can fall outside [0, 1].
        valid: Boolean mask on the same grid. True selects a valid value.
        grid: Effective pixel-corner affine grid after selection.
        spectral_response: Independent read-only copy of the physical response on
            a vacuum wavelength grid in nm, or None if unknown.
        metadata: Native product support and quality, if available.

    Construction retains the supplied reflectance and mask arrays without copying.
    Product readers return writable arrays. Prepared surfaces keep read-only copies.

    Raises:
        ValueError: Invalid raster dtype, shape, mask or spectral coordinate.
    """

    reflectance: FloatDenseMatrix
    valid: MaskRC
    grid: RasterGrid
    spectral_response: BandResponse[np.float32] | BandResponse[np.float64] | None = None
    metadata: BandMetadata | None = None

    def __post_init__(self) -> None:
        require_float_dtype(self.reflectance.dtype)
        if self.reflectance.shape != self.grid.shape or self.valid.shape != self.grid.shape:
            raise InconsistentProduct("raster values and mask must match the effective grid")
        if self.valid.dtype != np.bool_ or np.any(self.valid & ~np.isfinite(self.reflectance)):
            raise InconsistentProduct("a boolean mask must select only finite values")
        if self.spectral_response is not None:
            object.__setattr__(self, "spectral_response", snapshot_response(self.spectral_response))

    @property
    def band(self) -> str | None:
        """Return the native band identifier, or None without product metadata."""
        return self.metadata.band if self.metadata is not None else None


def snapshot_response(
    response: BandResponse[np.float32] | BandResponse[np.float64],
) -> BandResponse[np.float32] | BandResponse[np.float64]:
    """Copy a physical response and mark its grid and response arrays read-only.

    Args:
        response: Response supplied for a reflectance band.

    Returns:
        An independent response in the original precision.

    Raises:
        ValueError: The grid does not use vacuum wavelengths in nm.
    """
    if response.grid.coordinate != SpectralCoordinate.WAVELENGTH_NM:
        raise ValueError("a response requires vacuum wavelengths in nm")
    retained = deepcopy(response)
    for array in (
        retained.grid.points,
        retained.grid.integration_weights,
        retained.normalised_shape,
        retained.coefficients,
    ):
        array.flags.writeable = False
    return retained
