"""Select native solar spectral irradiance samples at a declared reference distance."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np

from orsia_data.errors import MissingCapability
from orsia_foundations.precision import Float
from orsia_radiative.irradiance import SolarIrradianceSpectrum


@dataclass(frozen=True, eq=False)
class SolarSelection[P: Float]:
    """Beam-normal solar irradiance at the declared reference distance.

    Attributes:
        spectrum: Owned writable samples and available uncertainties in W m-2 nm-1.
        reference_distance_au: Distance in astronomical units at which the spectrum applies.
    """

    spectrum: SolarIrradianceSpectrum[P]
    reference_distance_au: float


class SolarSource[P: Float](Protocol):
    """Provide native samples in a closed wavelength interval."""

    def solar_irradiance(
        self, interval_nm: tuple[float, float], *, require_uncertainty: bool = False
    ) -> SolarSelection[P]:
        """Select points in interval_nm and enforce any uncertainty requirement."""
        ...


@dataclass(frozen=True, eq=False)
class SolarSamples[P: Float]:
    """Inspect an opened table or borrow a spectrum that stays unchanged during use.

    Attributes:
        spectrum: Full native wavelength axis, density and optional uncertainty and bandwidth.
        reference_distance_au: Caller declaration. None means the distance is unknown.
    """

    spectrum: SolarIrradianceSpectrum[P]
    reference_distance_au: float | None = None

    def __post_init__(self) -> None:
        distance = self.reference_distance_au
        if distance is not None and not (isfinite(distance) and distance > 0):
            raise ValueError("reference_distance_au must be finite and positive")

    def solar_irradiance(
        self, interval_nm: tuple[float, float], *, require_uncertainty: bool = False
    ) -> SolarSelection[P]:
        """Select sample centres in the inclusive interval, allowing partial coverage.

        Args:
            interval_nm: Positive ordered wavelength bounds in nm.
            require_uncertainty: Reject spectra without a supplied uncertainty column.

        Returns:
            Independent native samples and ancillary columns at the declared distance.
            The wavelength axis gives the actual support. No distance scaling is applied.

        Raises:
            ValueError: Invalid interval.
            MissingCapability: Unknown distance, missing required uncertainty or no samples.
        """
        lo, hi = interval_nm
        if not (0 < lo <= hi and isfinite(hi)):
            raise ValueError("expected a finite positive wavelength interval in nm")
        if self.reference_distance_au is None:
            raise MissingCapability("solar reference distance in au is unknown")
        native = self.spectrum
        if require_uncertainty and native.uncertainty_per_nm is None:
            raise MissingCapability("solar irradiance uncertainty is unavailable")
        axis = native.wavelengths_nm
        start = int(np.searchsorted(axis, lo))
        stop = int(np.searchsorted(axis, hi, side="right"))
        if start == stop:
            raise MissingCapability("no solar samples in the wavelength interval")
        rows = slice(start, stop)
        spectrum = SolarIrradianceSpectrum(
            axis[rows],
            native.irradiance_per_nm[rows],
            None if native.uncertainty_per_nm is None else native.uncertainty_per_nm[rows],
            None if native.bandwidth_nm is None else native.bandwidth_nm[rows],
        )
        return SolarSelection(spectrum, self.reference_distance_au)
