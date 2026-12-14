"""Evaluate directional surface reflectance from native band rasters or a known spectrum."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Protocol

import numpy as np

from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.precision import Float, require_float_dtype
from orsia_foundations.radiometry import RadianceStatus
from orsia_geometry.earth.geodetic import from_geocentric
from orsia_geometry.remap.grids.affine import raster_cell_indexer

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, FloatVector, MaskRC
    from orsia_foundations.bands import BandResponse
    from orsia_foundations.pose import Vector3
    from orsia_foundations.time import TimeInterval
    from orsia_geometry.geolocation.paths import LocalSceneFrame, SolarPathGeometry
    from orsia_geometry.remap.grids.affine import RasterGrid


class ReflectanceMap(Protocol):
    """Provide dimensionless reflection factors in the scene frame and epoch."""

    def reflectance[P: Float](
        self, point: Vector3, t_s: float, geometry: SolarPathGeometry, lambda_nm: FloatVector[P]
    ) -> FloatVector[P] | RadianceStatus:
        """Evaluate at the local xyz impact in metres and elapsed SI time in seconds.

        Returns:
            Reflectance in [0, 1] for the path geometry, in the order and precision
            of the requested vacuum wavelengths in nm, or one status for the query.
        """
        ...


@dataclass(frozen=True, eq=False)
class BandInput:
    """A dimensionless band average with its own spatial and spectral support.

    Attributes:
        reflectance: Float32 or float64 native (row, column) values, finite where valid.
        valid: Boolean mask including any screening selected by the application.
        grid: Native pixel-corner affine grid in its own horizontal CRS.
        spectral_response: Physical response with quadrature on a vacuum nm grid.

    All arrays are independent read-only snapshots. Invalid cells need no fill value.
    Incompatible shapes, values or spectral coordinates raise ValueError.
    """

    reflectance: FloatDenseMatrix
    valid: MaskRC
    grid: RasterGrid
    spectral_response: BandResponse[np.float32] | BandResponse[np.float64]

    def __post_init__(self) -> None:
        require_float_dtype(self.reflectance.dtype)
        if self.reflectance.shape != self.grid.shape or self.valid.shape != self.grid.shape:
            raise ValueError("reflectance and mask must match the band grid")
        if self.valid.dtype != np.bool_ or np.any(self.valid & ~np.isfinite(self.reflectance)):
            raise ValueError("a boolean mask must select only finite band values")
        response = deepcopy(self.spectral_response)
        if response.grid.coordinate != SpectralCoordinate.WAVELENGTH_NM:
            raise ValueError("band response requires vacuum wavelengths in nm")
        for array in (
            response.grid.points,
            response.grid.integration_weights,
            response.normalised_shape,
            response.coefficients,
        ):
            array.flags.writeable = False
        object.__setattr__(self, "spectral_response", response)
        object.__setattr__(self, "reflectance", _snapshot(self.reflectance))
        object.__setattr__(self, "valid", _snapshot(self.valid))


class SpectralModel(Protocol):
    """Prepare a reconstruction from physical responses in band order."""

    def __call__(
        self, responses: tuple[BandResponse[np.float32] | BandResponse[np.float64], ...], /
    ) -> Callable[[FloatVector[np.float64], FloatVector], FloatVector | RadianceStatus]:
        """Bind responses once; return a function of aligned band samples and vacuum nm."""
        ...


def linear_at_centroids(
    responses: tuple[BandResponse[np.float32] | BandResponse[np.float64], ...],
) -> Callable[[FloatVector[np.float64], FloatVector], FloatVector | RadianceStatus]:
    """Approximate band averages as point samples at response-weighted mean wavelengths.

    Args:
        responses: Two or more independent physical responses on vacuum nm grids.

    Returns:
        A linear interpolator of band values (input order) at requested vacuum nm.
        Outside the closed range of centroids it reports OUTSIDE_SPECTRAL_SUPPORT.

    Raises:
        ValueError: Too few bands or coincident centroids.
    """
    centres = np.array(
        [np.average(r.grid.points.astype(np.float64), weights=r.coefficients) for r in responses],
        dtype=np.float64,
    )
    order = centres.argsort()
    centres = centres[order]
    if centres.size < 2 or not (np.diff(centres) > 0).all():
        raise ValueError("linear reconstruction requires at least two distinct centroids")

    def reconstruct(
        samples: FloatVector[np.float64], query: FloatVector
    ) -> FloatVector | RadianceStatus:
        return _interpolate(centres, samples[order], query)

    return reconstruct


def lambertian(spectrum: FloatVector, geometry: SolarPathGeometry) -> FloatVector:
    """Apply the angle-independent model to the supplied reflection factors.

    Returns:
        The unchanged spectrum for any illuminated path geometry.
    """
    return spectrum


@dataclass(frozen=True, eq=False)
class ReconstructedSurface:
    """Prepare native containing-cell sampling and response-dependent reconstruction.

    Attributes:
        bands: Nonempty tuple of independently gridded band snapshots.
        model: Spectral model prepared once with responses in band order.
        directional_model: Function of reconstructed spectrum and local paths.
        frame: Transform from local metres to terrestrial coordinates.
        validity: Closed elapsed-time interval, or None for a static, timeless map.

    Models are borrowed and must remain stable. Invalid model configuration or
    unavailable coordinate transforms raise ValueError at preparation.
    """

    bands: tuple[BandInput, ...]
    model: SpectralModel
    directional_model: Callable[[FloatVector, SolarPathGeometry], FloatVector | RadianceStatus]
    frame: LocalSceneFrame
    validity: TimeInterval | None = None
    _cells: tuple[Callable[[float, float], tuple[int, int] | None], ...] = field(
        init=False, repr=False
    )
    _reconstruct: Callable[[FloatVector[np.float64], FloatVector], FloatVector | RadianceStatus] = (
        field(init=False, repr=False)
    )

    def __post_init__(self) -> None:
        bands = tuple(self.bands)
        if not bands:
            raise ValueError("reconstruction requires at least one band")
        object.__setattr__(self, "bands", bands)
        object.__setattr__(self, "_cells", tuple(raster_cell_indexer(b.grid) for b in bands))
        object.__setattr__(
            self, "_reconstruct", self.model(tuple(b.spectral_response for b in bands))
        )

    def reflectance[P: Float](
        self, point: Vector3, t_s: float, geometry: SolarPathGeometry, lambda_nm: FloatVector[P]
    ) -> FloatVector[P] | RadianceStatus:
        """Sample each band at the local impact in metres at elapsed time `t_s` in s.

        Returns:
            Directional reflection factors in the order and precision of `lambda_nm`
            or a status for unavailable time, location, cell, wavelength or model.
        """
        _validate_query(point, t_s, geometry, lambda_nm)
        if self.validity is not None and not self.validity.contains_time(t_s):
            return RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
        xyz = self.frame.origin_itrf_m + self.frame.local_to_itrf @ point
        lat, lon, _ = from_geocentric(xyz)
        samples = np.empty(len(self.bands), dtype=np.float64)
        for i, (band, locate) in enumerate(zip(self.bands, self._cells, strict=True)):
            cell = locate(float(lat), float(lon))
            if cell is None:
                return RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
            if not band.valid[cell]:
                return RadianceStatus.MISSING_SURFACE
            samples[i] = band.reflectance[cell]
        spectrum = self._reconstruct(samples, lambda_nm)
        if isinstance(spectrum, RadianceStatus):
            return spectrum
        return _directional(self.directional_model(spectrum, geometry), lambda_nm)


@dataclass(frozen=True, eq=False)
class SyntheticSurface:
    """A spatially uniform spectrum with linear interpolation and no extrapolation.

    Attributes:
        lambda_nm: Increasing positive vacuum wavelengths in nm, at least two.
        spectrum: Aligned dimensionless reflectances in [0, 1]. Both vectors are
            independent read-only snapshots in their input precision.
        directional_model: Borrowed stable function of spectrum and local paths.
        validity: Closed elapsed-time interval, or None for all finite times.

    Raises:
        ValueError: Invalid wavelength axis, reflectances or alignment.
    """

    lambda_nm: FloatVector
    spectrum: FloatVector
    directional_model: Callable[[FloatVector, SolarPathGeometry], FloatVector | RadianceStatus]
    validity: TimeInterval | None = None

    def __post_init__(self) -> None:
        axis = self.lambda_nm
        _validate_wavelengths(axis)
        require_float_dtype(self.spectrum.dtype)
        if axis.size < 2 or np.any(np.diff(axis) <= 0):
            raise ValueError("synthetic wavelengths must be strictly increasing")
        if (
            self.spectrum.shape != axis.shape
            or not ((self.spectrum >= 0) & (self.spectrum <= 1)).all()
        ):
            raise ValueError("synthetic reflectance needs one value in [0, 1] per wavelength")
        object.__setattr__(self, "lambda_nm", _snapshot(axis))
        object.__setattr__(self, "spectrum", _snapshot(self.spectrum))

    def reflectance[P: Float](
        self, point: Vector3, t_s: float, geometry: SolarPathGeometry, lambda_nm: FloatVector[P]
    ) -> FloatVector[P] | RadianceStatus:
        """Evaluate the uniform surface at the local impact in metres and time in seconds.

        Returns:
            Directional reflection factors in the order and precision of `lambda_nm`
            or a status for a missing time, wavelength or model result.
        """
        _validate_query(point, t_s, geometry, lambda_nm)
        if self.validity is not None and not self.validity.contains_time(t_s):
            return RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT
        spectrum = _interpolate(self.lambda_nm, self.spectrum, lambda_nm)
        if isinstance(spectrum, RadianceStatus):
            return spectrum
        return _directional(self.directional_model(spectrum, geometry), lambda_nm)


def _snapshot[A: np.ndarray](array: A) -> A:
    retained = array.copy()
    retained.flags.writeable = False
    return retained


def _validate_query(
    point: Vector3, t_s: float, geometry: SolarPathGeometry, query: FloatVector
) -> None:
    if not isfinite(t_s) or not np.array_equal(point, geometry.sun_vertices_m[0]):
        raise ValueError("expected a finite elapsed time and the path impact point")
    _validate_wavelengths(query)


def _validate_wavelengths(axis: FloatVector) -> None:
    require_float_dtype(axis.dtype)
    if axis.ndim != 1 or not (np.isfinite(axis) & (axis > 0)).all():
        raise ValueError("expected a vector of positive finite vacuum wavelengths in nm")


def _interpolate(
    axis: FloatVector, values: FloatVector, query: FloatVector
) -> FloatVector | RadianceStatus:
    if np.any(query < np.float64(axis[0])) or np.any(query > np.float64(axis[-1])):
        return RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT
    return np.interp(query, axis, values)


def _directional[P: Float](
    result: FloatVector | RadianceStatus, query: FloatVector[P]
) -> FloatVector[P] | RadianceStatus:
    if isinstance(result, RadianceStatus):
        return result
    if result.shape != query.shape:
        raise ValueError("directional model must return one value per wavelength")
    if not ((result >= 0) & (result <= 1)).all():
        return RadianceStatus.MISSING_SURFACE
    return result.astype(query.dtype)
