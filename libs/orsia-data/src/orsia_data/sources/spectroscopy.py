"""Select spectral lines and water continuum coefficients on their native support."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from orsia_data.errors import MissingCapability
from orsia_spectroscopy.continuum import continuum_window
from orsia_spectroscopy.references import (
    SpectralLineTable,
    WaterContinuumReference,
    validate_line_selection,
)


@dataclass(frozen=True)
class LineRequest:
    """One isotope and its required complete line-centre coverage.

    Attributes:
        molecule_id: Positive HITRAN molecule identifier.
        isotopologue_id: Positive molecule-local identifier.
        interval_cm1: Closed nonnegative wavenumber interval in cm-1.
    """

    molecule_id: int
    isotopologue_id: int
    interval_cm1: tuple[float, float]

    def __post_init__(self) -> None:
        validate_line_selection(self.molecule_id, self.isotopologue_id, self.interval_cm1)


class LineSource(Protocol):
    """Provide complete line-centre coverage for one molecule-local isotope."""

    def spectral_lines(self, request: LineRequest) -> SpectralLineTable:
        """Select all centres for the isotope and closed interval in request."""
        ...


@dataclass(frozen=True, eq=False)
class LineCatalogue:
    """Inspect an opened or in-memory isotopologue reference.

    Attributes:
        table: Full declared coverage, identity and transitions.
    """

    table: SpectralLineTable

    def spectral_lines(self, request: LineRequest) -> SpectralLineTable:
        """Select all centres inside ``request``.

        Returns:
            A read-only table with the requested coverage, even if no centres match.
            Coincident transitions remain distinct.

        Raises:
            MissingCapability: Wrong isotope or incomplete coverage.
        """
        data = self.table
        lo, hi = request.interval_cm1
        if (request.molecule_id, request.isotopologue_id) != (
            data.molecule_id,
            data.isotopologue_id,
        ):
            raise MissingCapability("requested isotopologue is not covered")
        if lo < data.coverage_cm1[0] or hi > data.coverage_cm1[1]:
            raise MissingCapability("line interval exceeds declared coverage")
        keep = (lo <= data.centre_cm1) & (data.centre_cm1 <= hi)
        return SpectralLineTable(
            data.molecule_id,
            data.isotopologue_id,
            request.interval_cm1,
            data.centre_cm1[keep],
            data.strength_ref_cm_per_molecule[keep],
            data.lower_energy_cm1[keep],
            data.air_hwhm_ref_cm1[keep],
            data.self_hwhm_ref_cm1[keep],
            data.temperature_exponent[keep],
            data.pressure_shift_ref_cm1[keep],
        )


class WaterContinuumSource(Protocol):
    """Supply coefficients with complete interpolation support."""

    def water_continuum(self, interval_cm1: tuple[float, float]) -> WaterContinuumReference:
        """Select the native knots supporting the closed interval_cm1."""
        ...


@dataclass(frozen=True, eq=False)
class WaterContinuum:
    """Inspect a local or in-memory water reference before selecting a spectral range.

    Attributes:
        reference: Full reference and support. Keep the borrowed arrays unchanged during use.
    """

    reference: WaterContinuumReference

    def water_continuum(self, interval_cm1: tuple[float, float]) -> WaterContinuumReference:
        """Select water coefficients for a positive closed interval in cm-1.

        Returns:
            An independent reference including every knot required for interpolation.

        Raises:
            ValueError: Invalid interval.
            MissingCapability: Insufficient spectral support.
        """
        lo, hi = interval_cm1
        if not (0 < lo <= hi and isfinite(hi)):
            raise ValueError("expected a positive finite wavenumber interval")
        data = self.reference
        try:
            rows = continuum_window(data, interval_cm1)
        except ValueError as error:
            raise MissingCapability(str(error)) from error
        return WaterContinuumReference(
            data.wavenumbers_cm1[rows],
            data.self_absco_ref[rows],
            data.foreign_absco_ref[rows],
            data.self_temperature_exponent[rows],
            data.reference_pressure_pa,
            data.reference_temperature_k,
            data.temperature_range_k,
        )
