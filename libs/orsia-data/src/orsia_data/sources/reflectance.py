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
        spectral_response: Independent read-only response on a vacuum wavelength grid in nm.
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
    spectral_response: BandResponse[np.float32] | BandResponse[np.float64] | None = None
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
        if self.spectral_response is None:
            return
        response = deepcopy(self.spectral_response)
        if response.grid.coordinate != SpectralCoordinate.WAVELENGTH_NM:
            raise ValueError("a response requires vacuum wavelengths in nm")
        for array in (
            response.grid.points,
            response.grid.integration_weights,
            response.normalised_shape,
            response.coefficients,
        ):
            array.flags.writeable = False
        object.__setattr__(self, "spectral_response", response)


@dataclass(frozen=True, eq=False)
class SurfaceReflectanceBand:
    """Native band or native cell window, without clipping valid reflectances.

    Attributes:
        reflectance: Owned writable dimensionless float32 or float64 values in
            (row, column) order.
        valid: Owned writable boolean mask on the same grid.
        grid: Effective pixel-corner affine grid after selection.
        metadata: Native band support and quality.
    """

    reflectance: FloatDenseMatrix
    valid: MaskRC
    grid: RasterGrid
    metadata: BandMetadata

    def __post_init__(self) -> None:
        require_float_dtype(self.reflectance.dtype)
        if self.reflectance.shape != self.grid.shape or self.valid.shape != self.grid.shape:
            raise InconsistentProduct("raster values and mask must match the effective grid")
        if self.valid.dtype != np.bool_ or np.any(self.valid & ~np.isfinite(self.reflectance)):
            raise InconsistentProduct("a boolean mask must select only finite values")

    @property
    def band(self) -> str:
        """Return the native band identifier."""
        return self.metadata.band
