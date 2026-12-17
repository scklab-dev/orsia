"""Describe an +x stationary Gaussian plume and evaluate its physical profile."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector


@dataclass(frozen=True, kw_only=True)
class StationaryGaussianPlume:
    """Describe an +x class-D plume above a flat reflecting plane.

    Attributes:
        emission_rate_kg_s: Nonnegative continuous mass emission, kg/s.
        wind_speed_m_s: Positive +x wind speed, m/s.
        source_regularization_m: Positive minimum dispersion distance, m.
        stack_height_m: Release height above the reflecting plane, m, nonnegative.
        stack_inside_diameter_m: Positive stack diameter and minimum width scale, m.
        stack_exit_velocity_m_s: Positive exit speed, m/s.
        stack_exit_temperature_k: Positive exit temperature, K.
        ambient_temperature_k: Positive ambient temperature, K.
        source_x_m: Source downwind x coordinate in the caller's local chart, m.
        source_y_m: Source crosswind y coordinate in the same chart, m.
        ground_altitude_m: Flat reflection-plane altitude in that chart, m.
        removal_timescale_s: Optional positive first-order removal timescale, s.
            All fields are immutable scalars. Terrain clips this distribution;
            it does not alter its flat-ground reflection physics.
    """

    emission_rate_kg_s: float
    wind_speed_m_s: float
    source_regularization_m: float
    stack_height_m: float
    stack_inside_diameter_m: float
    stack_exit_velocity_m_s: float
    stack_exit_temperature_k: float
    ambient_temperature_k: float
    source_x_m: float = 0.0
    source_y_m: float = 0.0
    ground_altitude_m: float = 0.0
    removal_timescale_s: float | None = None

    def __post_init__(self) -> None:
        """Validate finite physical parameters.

        Raises:
            ValueError: Rates, coordinates or positive physical scales are invalid.
        """
        positive = (
            self.wind_speed_m_s,
            self.source_regularization_m,
            self.stack_inside_diameter_m,
            self.stack_exit_velocity_m_s,
            self.stack_exit_temperature_k,
            self.ambient_temperature_k,
        )
        other = (
            self.emission_rate_kg_s,
            self.stack_height_m,
            self.source_x_m,
            self.source_y_m,
            self.ground_altitude_m,
        )
        if (
            not np.isfinite((*positive, *other)).all()
            or min(positive) <= 0
            or self.emission_rate_kg_s < 0
            or self.stack_height_m < 0
        ):
            raise ValueError(
                "finite coordinates, nonnegative emission/height and positive scales required"
            )
        if self.removal_timescale_s is not None and (
            not np.isfinite(self.removal_timescale_s) or self.removal_timescale_s <= 0
        ):
            raise ValueError("removal_timescale_s must be positive and finite")


def stationary_profile(
    model: StationaryGaussianPlume, downwind_m: Float64Vector
) -> tuple[Float64Vector, Float64Vector, Float64Vector, Float64Vector]:
    """Evaluate reflected-plume Gaussian parameters on downwind coordinates.

    Args:
        model: Validated stationary physical declaration.
        downwind_m: Finite absolute downwind x coordinates, m, of any shape.

    Returns:
        Centre altitude, crosswind sigma, vertical sigma (m), and mass per
        downwind length (kg/m), with the input shape. Upwind mass is zero.
        The profile uses Briggs rise and class-D widths with source regularization.
    """
    x = downwind_m - model.source_x_m
    centre, sy, sz = stationary_shape(model, x)
    amount = np.where(x >= 0, model.emission_rate_kg_s / model.wind_speed_m_s, 0.0)
    if model.removal_timescale_s is not None:
        length = model.wind_speed_m_s * model.removal_timescale_s
        if length == 0:
            amount = np.where(x <= model.source_regularization_m, amount, 0.0)
        else:
            amount *= np.exp(-np.maximum(x - model.source_regularization_m, 0) / length)
    return centre, sy, sz, amount


def stationary_shape(
    model: StationaryGaussianPlume, distance_m: Float64Vector
) -> tuple[Float64Vector, Float64Vector, Float64Vector]:
    """Evaluate the Gaussian shape at source-relative distances in metres.

    Returns:
        Centre altitude, crosswind sigma and vertical sigma, all in metres.
    """
    d = np.maximum(distance_m, model.source_regularization_m)
    coefficient, final = _rise_parameters(model)
    rise = np.minimum(coefficient * d ** (2 / 3), final)
    centre = model.ground_altitude_m + model.stack_height_m + rise
    sy = 0.08 * d / np.sqrt(1 + 0.0001 * d)
    sz = np.maximum(0.06 * d / np.sqrt(1 + 0.0015 * d), model.stack_inside_diameter_m / 2)
    return centre, sy, sz


def _rise_parameters(model: StationaryGaussianPlume) -> tuple[float, float]:
    """Compute the Briggs rise parameters for the stack and wind.

    Returns:
        Coefficient of distance to the power 2/3 and the rise cap in metres.
    """
    buoyancy = (
        9.80665
        * model.stack_exit_velocity_m_s
        * model.stack_inside_diameter_m**2
        * max(model.stack_exit_temperature_k - model.ambient_temperature_k, 0)
        / (4 * model.stack_exit_temperature_k)
    )
    final = (
        21.425 * buoyancy**0.75 if buoyancy < 55 else 38.71 * buoyancy**0.6
    ) / model.wind_speed_m_s
    return 1.6 * buoyancy ** (1 / 3) / model.wind_speed_m_s, final
