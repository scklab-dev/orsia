"""Evaluate solar radiance for plane-parallel columns."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, pi, radians
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.forwarddiff import Dual
from orsia_foundations.precision import Float, FloatArray

from . import _transfer
from .radiance import SpectralRadiance
from .transfer_inputs import active, pack, unpack, validate_transfer_values

if TYPE_CHECKING:
    from .column import AtmosphericOptics

__all__ = (
    "SolarAngles",
    "ScatteringDiscretization",
    "radiance",
    "scattering_orders",
)


@dataclass(frozen=True)
class SolarAngles:
    """Specify local directions for a plane-parallel solar calculation.

    Attributes:
        sun_zenith_deg: Zenith angle toward the Sun, degrees in [0, 90).
        view_zenith_deg: Zenith angle toward the observer, degrees in [0, 90).
        relative_azimuth_deg: Horizontal angle from the outward Sun direction
            to the outward view direction, degrees. Zero means a common azimuth;
            the equivalent historical incoming-photon azimuth differs by 180 degrees.
    """

    sun_zenith_deg: float
    view_zenith_deg: float
    relative_azimuth_deg: float

    def __post_init__(self) -> None:
        if any(
            isinstance(a, Dual)
            for a in (self.sun_zenith_deg, self.view_zenith_deg, self.relative_azimuth_deg)
        ):
            raise ValueError("solar geometry must be fixed")
        if not (0 <= self.sun_zenith_deg < 90 and 0 <= self.view_zenith_deg < 90):
            raise ValueError("solar and viewing zenith angles must lie in [0, 90) degrees")
        if not isfinite(self.relative_azimuth_deg):
            raise ValueError("relative azimuth must be finite")


@dataclass(frozen=True)
class ScatteringDiscretization:
    """Control the order expansion and its angular and vertical discretization.

    Attributes:
        max_order: Highest returned scattering order (integer >= 0).
        angular_order: Number of Gauss ordinates per hemisphere (integer >= 2).
        layer_subdivisions: Equal optical subdivisions per input layer (integer >= 1).
        delta_m_moments: Optional number of retained moments for forward aerosol
            scattering. Use None for physical scattering orders. Otherwise the
            integer must lie between 2 and twice the angular order, inclusive.
    """

    max_order: int = 2
    angular_order: int = 8
    layer_subdivisions: int = 8
    delta_m_moments: int | None = None

    def __post_init__(self) -> None:
        if not all(
            type(n) is int and n >= minimum
            for n, minimum in (
                (self.max_order, 0),
                (self.angular_order, 2),
                (self.layer_subdivisions, 1),
            )
        ):
            raise ValueError(
                "scattering orders, angular order and subdivisions must be integers in range"
            )
        moments = self.delta_m_moments
        if moments is not None and (
            type(moments) is not int or not 2 <= moments <= 2 * self.angular_order
        ):
            raise ValueError("Delta-M needs 2 through 2*angular_order retained moments")


def radiance[P: Float](
    column: AtmosphericOptics[P],
    *,
    angles: SolarAngles,
    irradiance: FloatArray[P],
    surface_reflectance: FloatArray[P] | Dual[P],
    controls: ScatteringDiscretization | None = None,
) -> SpectralRadiance[P]:
    """Return total upwelling solar radiance from a Lambertian column.

    This scalar, plane-parallel experimental solver includes reflection of downward
    diffuse light at every retained atmospheric order. The last order does not bound
    omitted orders; refine the three sampling controls independently. With Delta-M,
    even order zero uses transformed extinction. At physical bounds, derivatives
    describe admissible one-sided changes; geometry and irradiance remain fixed.

    Args:
        column: Bottom-to-top optics. Constituent fields may carry Dual directions.
        angles: Fixed outward Sun and observer geometry.
        irradiance: Beam-normal spectrum at the scene distance in grid density units.
        surface_reflectance: Lambertian (point,) reflectance in [0, 1], optionally Dual.
        controls: Discretization; None is allowed only without active scattering.

    Returns:
        Total (point,) spectral radiance at the top. Transport and angular matrix
        products use the shared input dtype, for both values and directions.

    Raises:
        ValueError: Invalid input, missing controls for scattering, nonfinite output
            or negative residual Delta-M order.
    """
    if controls is None:
        if active(column.rayleigh_depth) or (
            column.aerosol and active(column.aerosol.scattering_depth)
        ):
            raise ValueError("controls are required for active scattering")
        controls = ScatteringDiscretization(max_order=0)
    return SpectralRadiance(
        column.grid, _evaluate(column, angles, irradiance, surface_reflectance, controls, False)
    )


def scattering_orders[P: Float](
    column: AtmosphericOptics[P],
    *,
    angles: SolarAngles,
    irradiance: FloatArray[P],
    surface_reflectance: FloatArray[P] | Dual[P],
    controls: ScatteringDiscretization,
) -> FloatArray[P] | Dual[P]:
    """Return per-order diagnostics from the same solver as :func:`radiance`.

    Args:
        column: Bottom-to-top optics on a common grid.
        angles: Fixed illumination and viewing angles.
        irradiance: Fixed beam-normal spectrum at scene distance.
        surface_reflectance: Lambertian reflectance in [0, 1], optionally Dual.
        controls: Required order and discretization settings.

    Returns:
        New (max_order + 1, point) spectral densities; row zero is the direct term.
        If an active input is Dual, directions are appended on the last axis.

    Raises:
        ValueError: An input or computed order is invalid.
    """
    if controls is None:
        raise ValueError("scattering_orders requires explicit controls")
    return _evaluate(column, angles, irradiance, surface_reflectance, controls, True)


def _evaluate[P: Float](
    column: AtmosphericOptics[P],
    angles: SolarAngles,
    irradiance: FloatArray[P],
    reflectance: FloatArray[P] | Dual[P],
    controls: ScatteringDiscretization,
    diagnostic: bool,
) -> FloatArray[P] | Dual[P]:
    points = column.grid.points
    if isinstance(irradiance, Dual):
        raise ValueError("irradiance must be fixed")
    validate_transfer_values(points, irradiance, points.shape, "irradiance")
    validate_transfer_values(points, reflectance, points.shape, "surface_reflectance", upper=1.0)
    aerosol = column.aerosol
    buffers, width = pack(
        column.absorption_depth,
        column.rayleigh_depth,
        None if aerosol is None else aerosol.extinction_depth,
        None if aerosol is None else aerosol.scattering_depth,
        None if aerosol is None else aerosol.asymmetry,
        irradiance,
        reflectance,
    )
    has_scattering = active(column.rayleigh_depth) or bool(
        aerosol and active(aerosol.scattering_depth)
    )
    quadrature = (
        _quadrature(controls.angular_order)
        if controls.max_order and has_scattering
        else np.empty((0, 4), dtype=np.float64)
    )
    geometry = (
        radians(angles.sun_zenith_deg),
        radians(angles.view_zenith_deg),
        radians(angles.relative_azimuth_deg % 360),
    )
    return unpack(
        _transfer.solar_column(
            buffers,
            width,
            column.absorption_depth.shape[0],
            points.size,
            geometry,
            quadrature,
            (controls.max_order, controls.layer_subdivisions, controls.delta_m_moments or 0),
            diagnostic,
        ),
    )


@lru_cache(maxsize=8)
def _quadrature(order: int) -> FloatArray[np.float64]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    hemisphere = (nodes + 1) / 2
    mu = np.repeat(np.concatenate((-hemisphere, hemisphere)), 2 * order)
    phi = np.tile(2 * pi * (np.arange(2 * order) + 0.5) / (2 * order), 2 * order)
    radial = np.sqrt(1 - mu**2)
    result = np.column_stack(
        (
            radial * np.cos(phi),
            radial * np.sin(phi),
            mu,
            np.repeat(np.tile(weights / (8 * order), 2), 2 * order),
        )
    )
    result.setflags(write=False)
    return result
