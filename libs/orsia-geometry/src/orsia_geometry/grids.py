"""Represent raster cells or horizontal WGS84 sample centres."""

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .remap.grids.affine import RasterGrid, prepare_wgs84_transform, wgs84_centres

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix

__all__ = ["CenterGrid", "RasterGrid"]


@dataclass(frozen=True, slots=True, eq=False)
class CenterGrid:
    """Float64 latitude and longitude matrices in WGS84 degrees, in row/column order.

    Both matrices are independent C-order read-only snapshots. A pair of NaNs marks
    an unknown centre. The grid establishes neither pixel regions nor admission.
    """

    lat: FloatDenseMatrix[np.float64]
    lon: FloatDenseMatrix[np.float64]

    def __post_init__(self) -> None:
        lat, lon = self.lat, self.lon
        if (
            lat.dtype != np.float64
            or lon.dtype != np.float64
            or lat.ndim != 2
            or lat.shape != lon.shape
            or not lat.size
        ):
            raise ValueError("lat and lon must be nonempty aligned float64 matrices")
        physical = (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
        if not (physical | (np.isnan(lat) & np.isnan(lon))).all():
            raise ValueError("centres require paired WGS84 degrees or paired NaNs")
        for name, array in (("lat", lat), ("lon", lon)):
            retained = array.copy(order="C")
            retained.setflags(write=False)
            object.__setattr__(self, name, retained)

    @property
    def shape(self) -> tuple[int, int]:
        """Image shape in row/column order."""
        return self.lat.shape

    @classmethod
    def from_raster(cls, raster: RasterGrid) -> CenterGrid:
        """Transform affine half-pixel centres to WGS84 degrees.

        Returns:
            Centres in raster order, with longitudes wrapped to [-180, 180] degrees
            and paired NaNs for local transform failures.
        Raises:
            ValueError: No suitable horizontal CRS transformation is available.
        """
        flat = np.arange(prod(raster.shape), dtype=np.intp)
        lat, lon, valid = wgs84_centres(raster, prepare_wgs84_transform(raster), flat)
        latitude = np.rad2deg(np.where(valid, lat, np.nan))
        longitude = np.rad2deg(np.where(valid, lon, np.nan))
        wrap = np.abs(longitude) > 180
        longitude[wrap] = (longitude[wrap] + 180) % 360 - 180
        return cls(latitude.reshape(raster.shape), longitude.reshape(raster.shape))
