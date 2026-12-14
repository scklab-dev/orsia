"""Sample piecewise constant scene maps at first ground contacts."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

from orsia_foundations.radiometry import RadianceStatus
from orsia_geometry.geolocation.rays import pupil_ground_contact
from orsia_geometry.geolocation.status import GeolocationStatus
from orsia_geometry.remap.grids.affine import raster_cell_indexer

if TYPE_CHECKING:
    from orsia_foundations.radiometry import (
        PupilRay,
        TabulatedPupilRadiance,
        TabulatedRadianceSpectrum,
    )
    from orsia_geometry.earth.terrain import TerrainSurface
    from orsia_geometry.remap.grids.affine import RasterGrid


type _Cell = tuple[int, int] | RadianceStatus
type _Spectrum = TabulatedRadianceSpectrum | Literal["zero"] | RadianceStatus


def raster_cell_at(
    grid: RasterGrid, *, surface: TerrainSurface | Literal["ellipsoid"]
) -> Callable[[PupilRay], _Cell]:
    """Prepare native cell lookup for a surface map, for example in a column provider.

    `grid` provides the native affine and CRS. `surface` selects the first-contact
    geometry, using either prepared terrain or the WGS84 ellipsoid at zero height.

    Returns:
        A function from an ITRF pupil ray to the containing `(row, column)` (half-open
        index bounds), `OUTSIDE_SPATIOTEMPORAL_SUPPORT` for a miss or out-of-map hit,
        or `MISSING_SURFACE` for an indeterminate terrain contact.
    Raises:
        ValueError: A required CRS operation fails for reasons other than a point
            being outside its domain, or the supplied surface representation is invalid.
    """
    index_at = raster_cell_indexer(grid)

    def locate(ray: PupilRay) -> _Cell:
        ground = pupil_ground_contact(ray, surface=surface)
        status = ground.status.item()
        if status == GeolocationStatus.INDETERMINATE:
            return RadianceStatus.MISSING_SURFACE
        if status == GeolocationStatus.OK:
            lat, lon, _ = ground.ground_llh
            cell = index_at(float(lat), float(lon))
            if cell is not None:
                return cell
        return RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT

    return locate


def raster_radiance(
    grid: RasterGrid,
    cells: Sequence[Sequence[_Spectrum]],
    *,
    surface: TerrainSurface | Literal["ellipsoid"],
) -> TabulatedPupilRadiance:
    """Bind a static raster of piecewise constant entrance-pupil spectra.

    `cells` contains one table, established `"zero"`, or unavailable status per
    native `(row, column)` of `grid`. The field snapshots the two sequence axes
    and retains the immutable spectral tables. `surface` selects first-contact
    geometry as in `raster_cell_at`.

    Returns:
        A field returning only the spectrum or status at the hit cell, with no
        spatial interpolation. A ray outside the map is unavailable, not zero.
    Raises:
        ValueError: The table dimensions differ from the raster grid, or a CRS or
            surface error as described in `raster_cell_at` occurs.
    """
    spectra = tuple(tuple(row) for row in cells)
    rows, columns = grid.shape
    if len(spectra) != rows or any(len(row) != columns for row in spectra):
        raise ValueError("radiance cells must match the raster grid shape")
    return _RasterRadiance(raster_cell_at(grid, surface=surface), spectra)


@dataclass(frozen=True, slots=True, eq=False)
class _RasterRadiance:
    cell_at: Callable[[PupilRay], _Cell]
    cells: tuple[tuple[_Spectrum, ...], ...]

    def tabulated_spectrum(self, ray: PupilRay, t_s: float) -> _Spectrum:
        if not isfinite(t_s):
            raise ValueError("elapsed scene time must be finite")
        cell = self.cell_at(ray)
        if isinstance(cell, RadianceStatus):
            return cell
        row, column = cell
        return self.cells[row][column]
