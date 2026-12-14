"""Represent solar irradiance spectra and scale them for Sun distance."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from orsia_foundations.precision import (
    Float,
    FloatArray,
    require_same_float_dtype,
)

__all__ = (
    "SolarIrradianceSpectrum",
    "solar_distance_scale",
)


@dataclass(frozen=True, eq=False)
class SolarIrradianceSpectrum[P: Float]:
    """Wavelength points [nm], irradiance and optional supplied ancillary values.

    Irradiance/uncertainty are W m-2 nm-1; bandwidth is nm, not sample spacing.
    All arrays are independent writable copies of shape (n_points,) in the same
    float32 or float64 dtype.
    Uncertainty's statistical meaning is caller-supplied, not inferred here.
    No source identity or reference distance is attached to these physical values.

    Attributes:
        wavelengths_nm: Increasing sampled wavelengths in nanometres.
        irradiance_per_nm: (points,) beam-normal spectral density in W m-2 nm-1.
        uncertainty_per_nm: Optional supplied uncertainty density in the same units.
        bandwidth_nm: Optional supplied (points,) sample bandwidths in nanometres.
    """

    wavelengths_nm: FloatArray[P]
    irradiance_per_nm: FloatArray[P]
    uncertainty_per_nm: FloatArray[P] | None = None
    bandwidth_nm: FloatArray[P] | None = None
    __hash__ = None

    def __post_init__(self) -> None:
        wavelengths = self.wavelengths_nm
        irradiance = self.irradiance_per_nm
        require_same_float_dtype(wavelengths, irradiance)
        if wavelengths.ndim != 1 or wavelengths.size == 0 or not np.all(np.isfinite(wavelengths)):
            raise ValueError("wavelengths must be a nonempty finite vector")
        if np.any(wavelengths <= 0) or np.any(np.diff(wavelengths) <= 0):
            raise ValueError("wavelengths must be positive and strictly increasing")
        if (
            irradiance.shape != wavelengths.shape
            or not np.all(np.isfinite(irradiance))
            or np.any(irradiance < 0)
        ):
            raise ValueError("irradiance must be finite nonnegative and match wavelengths")
        object.__setattr__(self, "wavelengths_nm", np.copy(wavelengths))
        object.__setattr__(self, "irradiance_per_nm", np.copy(irradiance))
        for name in ("uncertainty_per_nm", "bandwidth_nm"):
            values = getattr(self, name)
            if values is None:
                continue
            require_same_float_dtype(wavelengths, values)
            if (
                values.shape != wavelengths.shape
                or not np.all(np.isfinite(values))
                or np.any(values < 0 if name == "uncertainty_per_nm" else values <= 0)
            ):
                raise ValueError(f"{name} must be valid and match wavelengths")
            object.__setattr__(self, name, np.copy(values))


def solar_distance_scale(*, reference_distance: float, sun_distance: float) -> float:
    """Compute the inverse-square multiplier for beam-normal solar irradiance.

    Args:
        reference_distance: Finite positive distance at which irradiance is specified.
        sun_distance: Finite positive distance at the scene, in the same length unit.

    Returns:
        The positive dimensionless squared ratio of reference to scene distance.

    Raises:
        ValueError: A distance is invalid or the multiplier exceeds finite positive support.
    """
    if not all(isfinite(d) and d > 0 for d in (reference_distance, sun_distance)):
        raise ValueError("solar distances must be finite and positive")
    ratio = reference_distance / sun_distance
    scale = ratio * ratio
    if not isfinite(scale) or scale <= 0:
        raise ValueError("solar distance scale must be finite and positive")
    return scale
