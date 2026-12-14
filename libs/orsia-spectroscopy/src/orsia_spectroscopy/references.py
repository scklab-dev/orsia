"""Validated snapshots of native molecular reference tables, without coefficient evaluation."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from orsia_foundations import GasSpecies


@dataclass(frozen=True, eq=False)
class SpectralLineTable:
    """One isotope's aligned float64 transition columns in declared centre coverage.

    At index j, the seven columns describe the same transition. Columns are
    equally sized one-dimensional snapshots backed by read-only storage. Empty
    columns are valid. Coverage is supplied independently of the observed centres.
    Intensities include natural isotope abundance relative to the whole species
    at 296 K. Widths and shifts refer to 101325 Pa.

    Attributes:
        molecule_id: Positive molecular catalogue identifier.
        isotopologue_id: Positive molecule-local isotope identifier.
        coverage_cm1: Declared inclusive complete line-centre interval in cm-1.
        centre_cm1: Unshifted transition centre, cm-1.
        strength_ref_cm_per_molecule: Reference intensity including isotope abundance.
        lower_energy_cm1: Lower-state term energy, cm-1.
        air_hwhm_ref_cm1: Air Lorentz half-width at reference pressure, cm-1.
        self_hwhm_ref_cm1: Self Lorentz half-width at reference pressure, cm-1.
        temperature_exponent: Signed dimensionless temperature scaling exponent.
        pressure_shift_ref_cm1: Signed centre shift at reference pressure, cm-1.
    """

    molecule_id: int
    isotopologue_id: int
    coverage_cm1: tuple[float, float]
    centre_cm1: NDArray[np.float64]
    strength_ref_cm_per_molecule: NDArray[np.float64]
    lower_energy_cm1: NDArray[np.float64]
    air_hwhm_ref_cm1: NDArray[np.float64]
    self_hwhm_ref_cm1: NDArray[np.float64]
    temperature_exponent: NDArray[np.float64]
    pressure_shift_ref_cm1: NDArray[np.float64]

    def __post_init__(self) -> None:
        validate_line_selection(self.molecule_id, self.isotopologue_id, self.coverage_cm1)
        shape = self.centre_cm1.shape
        for name in (
            "centre_cm1",
            "strength_ref_cm_per_molecule",
            "lower_energy_cm1",
            "air_hwhm_ref_cm1",
            "self_hwhm_ref_cm1",
            "temperature_exponent",
            "pressure_shift_ref_cm1",
        ):
            column = getattr(self, name)
            if column.dtype != np.float64 or column.ndim != 1 or column.shape != shape:
                raise ValueError("transition columns must be aligned float64 vectors")
            snapshot = np.frombuffer(column.tobytes(), dtype=np.float64)
            if not np.isfinite(snapshot).all():
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, snapshot)
        if any(
            np.any(a <= 0) for a in (self.centre_cm1, self.air_hwhm_ref_cm1, self.self_hwhm_ref_cm1)
        ):
            raise ValueError("transition centres and Lorentz widths must be positive")
        if np.any(self.strength_ref_cm_per_molecule < 0) or np.any(self.lower_energy_cm1 < 0):
            raise ValueError("transition strengths and lower energies must be nonnegative")
        lo, hi = self.coverage_cm1
        if np.any((self.centre_cm1 < lo) | (self.centre_cm1 > hi)):
            raise ValueError("line centre outside declared coverage")


def validate_line_selection(
    molecule_id: int, isotopologue_id: int, coverage_cm1: tuple[float, float]
) -> None:
    """Check line-table identity and declared support independently of observed lines.

    Args:
        molecule_id: Positive molecule identifier.
        isotopologue_id: Positive molecule-local isotope identifier.
        coverage_cm1: Inclusive nonnegative centre interval in cm-1.

    Raises:
        ValueError: Invalid identity or nonfinite, reversed or negative bounds.
    """
    lo, hi = coverage_cm1
    if (
        type(molecule_id) is not int
        or type(isotopologue_id) is not int
        or min(molecule_id, isotopologue_id) <= 0
    ):
        raise ValueError("molecule and local isotope identifiers must be positive integers")
    if not all(map(isfinite, (lo, hi))) or lo < 0 or hi < lo:
        raise ValueError("line coverage must be finite and increasing")


@dataclass(frozen=True, eq=False)
class PartitionFunctionTable:
    """Dimensionless Q at increasing temperatures [K] for one molecule/local isotope.

    Both arrays have shape (n_knots,), n_knots >= 2; values are positive finite
    float64 independent writable copies. No file or provider identity is stored.

    Attributes:
        molecule_id: Positive molecular catalogue identifier.
        isotopologue_id: Positive molecule-local isotope identifier.
        temperatures_k: Increasing sampled temperatures in kelvin.
        partition_sums: Matching dimensionless partition sums.
    """

    molecule_id: int
    isotopologue_id: int
    temperatures_k: NDArray[np.float64]
    partition_sums: NDArray[np.float64]
    __hash__ = None

    def __post_init__(self) -> None:
        knots = self.temperatures_k
        sums = self.partition_sums
        if (
            knots.ndim != 1
            or sums.shape != knots.shape
            or not np.all(np.isfinite(knots))
            or not np.all(np.isfinite(sums))
        ):
            raise ValueError("partition temperatures and sums must be matching finite vectors")
        if (
            self.molecule_id <= 0
            or self.isotopologue_id <= 0
            or knots.size < 2
            or np.any(knots <= 0)
            or np.any(np.diff(knots) <= 0)
            or np.any(sums <= 0)
        ):
            raise ValueError("partition table needs positive isotope, increasing knots and sums")
        object.__setattr__(self, "temperatures_k", np.copy(knots))
        object.__setattr__(self, "partition_sums", np.copy(sums))


@dataclass(frozen=True, eq=False)
class LineSpectroscopy:
    """Transitions, partition sums and mass for one molecular isotopologue.

    Each database declares a separate inclusive complete line-centre interval.
    Intervals must be ordered and disjoint; gaps carry no completeness claim.
    Intensities include natural isotopic abundance relative to whole-species columns
    at 296 K, with widths and shifts referenced to 101325 Pa. Partition samples
    and transition columns use independent read-only storage.

    Attributes:
        species: Atmospheric whole-species identity.
        databases: Nonempty ordered tuple of disjoint complete line intervals, cm-1.
        partition_table: Matching molecule/local-isotope Q(T) samples, K and dimensionless.
        molecular_mass_kg: Positive isotope mass in kg per molecule.
        intensity_convention: Whole-species natural-abundance intensity convention.
    """

    species: GasSpecies
    databases: tuple[SpectralLineTable, ...]
    partition_table: PartitionFunctionTable
    molecular_mass_kg: float
    intensity_convention: Literal["hitran_natural_abundance"] = "hitran_natural_abundance"
    __hash__ = None

    def __post_init__(self) -> None:
        if not isinstance(self.species, GasSpecies) or not self.databases:
            raise ValueError("line spectroscopy requires species and complete intervals")
        if not isfinite(self.molecular_mass_kg) or self.molecular_mass_kg <= 0:
            raise ValueError("molecular mass must be positive and finite")
        if self.intensity_convention != "hitran_natural_abundance":
            raise ValueError("unsupported line intensity convention")
        table = self.partition_table
        previous = -1.0
        for database in self.databases:
            if (database.molecule_id, database.isotopologue_id) != (
                table.molecule_id,
                table.isotopologue_id,
            ):
                raise ValueError("line intervals and partition table must share isotope identity")
            if database.coverage_cm1[0] <= previous:
                raise ValueError("line intervals must be ordered and disjoint")
            previous = database.coverage_cm1[1]
        copied = PartitionFunctionTable(
            table.molecule_id, table.isotopologue_id, table.temperatures_k, table.partition_sums
        )
        for name in ("temperatures_k", "partition_sums"):
            array = getattr(copied, name)
            object.__setattr__(copied, name, np.frombuffer(array.tobytes(), dtype=array.dtype))
        object.__setattr__(self, "partition_table", copied)


@dataclass(frozen=True, eq=False)
class WaterContinuumReference:
    """MT_CKD water self/foreign ABSCO and temperature exponents on a uniform cm-1 grid.

    ABSCO units are cm2/molecule/(cm-1), normalised to the reference partner
    density; the radiation term is NOT included. Arrays are writable float64
    snapshots independent of the supplied arrays. Keep the knots uniform and
    the coefficient vectors finite and aligned when editing the arrays in place.
    Reference pressure is Pa, temperature K; the declared temperature range is
    the caller's supported modelling envelope, not proof of accuracy.
    Reference nodes may include negative interpolation padding (MT_CKD 4.3
    includes -20 and -10 cm-1). Evaluation grids remain strictly positive.

    Attributes:
        wavenumbers_cm1: Uniform increasing reference knots in cm-1.
        self_absco_ref: Self-broadened ABSCO in cm2/molecule/(cm-1).
        foreign_absco_ref: Foreign-broadened ABSCO in the same units.
        self_temperature_exponent: Dimensionless exponent on the same reference knots.
        reference_pressure_pa: Reference partner pressure in pascals.
        reference_temperature_k: Reference temperature in kelvin.
        temperature_range_k: Declared inclusive temperature support in kelvin.
    """

    wavenumbers_cm1: NDArray[np.float64]
    self_absco_ref: NDArray[np.float64]
    foreign_absco_ref: NDArray[np.float64]
    self_temperature_exponent: NDArray[np.float64]
    reference_pressure_pa: float
    reference_temperature_k: float
    temperature_range_k: tuple[float, float]
    __hash__ = None

    def __post_init__(self) -> None:
        grid = self.wavenumbers_cm1
        if grid.ndim != 1 or not np.all(np.isfinite(grid)):
            raise ValueError("continuum grid must be a finite vector")
        if grid.size < 4 or np.any(np.diff(grid) <= 0):
            raise ValueError("continuum needs at least four increasing reference points")
        if not np.allclose(np.diff(grid), grid[1] - grid[0], rtol=1e-10, atol=1e-12):
            raise ValueError("MT_CKD interpolation requires a uniform reference grid")
        object.__setattr__(self, "wavenumbers_cm1", np.copy(grid))
        for name in ("self_absco_ref", "foreign_absco_ref", "self_temperature_exponent"):
            values = getattr(self, name)
            if values.shape != grid.shape or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite and match the continuum grid shape")
            if name != "self_temperature_exponent" and np.any(values < 0):
                raise ValueError("continuum reference coefficients must be nonnegative")
            object.__setattr__(self, name, np.copy(values))
        lo, hi = self.temperature_range_k
        if (
            not all(
                map(isfinite, (lo, hi, self.reference_pressure_pa, self.reference_temperature_k))
            )
            or lo <= 0
            or hi < lo
            or self.reference_pressure_pa <= 0
            or self.reference_temperature_k <= 0
        ):
            raise ValueError("continuum requires positive reference conditions/support")
