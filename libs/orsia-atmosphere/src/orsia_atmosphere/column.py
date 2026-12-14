"""Convert altitude profiles to molecular layer amounts and change layer boundaries."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, replace
from datetime import datetime
from math import exp, isfinite, log
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from orsia_atmosphere.profile import profile_time_utc
from orsia_foundations.constants import BOLTZMANN_J_K
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype
from orsia_foundations.species import GasSpecies

if TYPE_CHECKING:
    from orsia_foundations import GeographicPoint

_WATER = GasSpecies("H2O")


@dataclass(frozen=True, eq=False, repr=False)
class LevelAtmosphere[P: Float]:
    """Describe one vertical profile with state and composition at each boundary.

    Attributes:
        altitude_m: At least two strictly increasing altitudes in m, from bottom to top.
        pressure_pa: Strictly decreasing pressure in Pa at each altitude; the last may be zero.
        temperature_k: Positive temperature in K at each altitude.
        species: Unique gas identities in abundance column order. May be empty for dry air.
        abundance: Nonnegative molar ratios with shape (level, species).
        abundance_convention: Denominator for all ratios: dry air or total moist air.
            With dry air as the basis, the H2O ratio may exceed one.
        valid_time: Timezone-aware sample time, stored in UTC.
        location: Horizontal position. Supply it with ``valid_time`` or omit both.

    The profile copies all arrays in one float32 or float64 dtype. Treat the arrays
    as read-only to keep the coordinates, state and species aligned. Include H2O
    for a moist profile; omitting it represents a dry column.
    """

    altitude_m: FloatArray[P]
    pressure_pa: FloatArray[P]
    temperature_k: FloatArray[P]
    species: tuple[GasSpecies, ...]
    abundance: FloatArray[P]
    _: KW_ONLY
    abundance_convention: Literal["dry_air", "total_air"]
    valid_time: datetime | None = None
    location: GeographicPoint | None = None

    def __post_init__(self) -> None:
        """Validate the common altitude grid and take independent copies of its fields.

        Raises:
            ValueError: Invalid coordinates, grid, thermodynamics, species, ratios or dtype.
        """
        instant = profile_time_utc(self.valid_time, self.location)
        require_same_float_dtype(
            self.altitude_m, self.pressure_pa, self.temperature_k, self.abundance
        )
        altitude = _owned_altitudes(self.altitude_m)
        pressure = _owned_field(self.pressure_pa, altitude.shape, "pressure_pa")
        temperature = _owned_field(
            self.temperature_k, altitude.shape, "temperature_k", positive=True
        )
        if np.any(np.diff(pressure) >= 0):
            raise ValueError("level pressure must strictly decrease with altitude")
        _check_unique_species(self.species)
        ratios = _owned_field(self.abundance, (altitude.size, len(self.species)), "abundance")
        _check_abundance_budget(ratios, self.species, self.abundance_convention)
        object.__setattr__(self, "valid_time", instant)
        object.__setattr__(self, "altitude_m", altitude)
        object.__setattr__(self, "pressure_pa", pressure)
        object.__setattr__(self, "temperature_k", temperature)
        object.__setattr__(self, "abundance", ratios)


@dataclass(frozen=True, eq=False)
class SurfaceLevel[P: Float]:
    """Explicit surface pressure (Pa), temperature (K) and abundances in profile order.

    The abundance vector is borrowed while preparing the grounded profile.
    """

    pressure_pa: float
    temperature_k: float
    abundance: FloatArray[P]


def ground_level_profile[P: Float](
    levels: LevelAtmosphere[P], altitude_m: float, *, surface: SurfaceLevel[P] | None = None
) -> LevelAtmosphere[P]:
    """Prepare the atmospheric levels from the specified surface upward.

    The altitude uses the profile's datum and must be representable below its
    top in the profile dtype. Retain all levels above it. At a sampled height
    reuse the state unless an explicit surface state is supplied. Otherwise
    interpolate log pressure, temperature and abundance between bracketing
    levels. An unbracketed surface or interpolation involving zero pressure
    requires an explicit surface state at the same place and time.

    Returns:
        A profile with the original point and composition convention. Use this
        same profile for layer amounts and water density-product integration.

    Raises:
        ValueError: The surface leaves no layer, the state is unavailable, or
            its precision, composition or vertical ordering is invalid.
    """
    altitude = levels.altitude_m
    if not isfinite(altitude_m) or altitude_m >= float(altitude[-1]):
        raise ValueError("surface altitude must be finite and below the profile top")
    with np.errstate(over="ignore"):
        grounded = altitude.dtype.type(altitude_m)
    if not np.isfinite(grounded) or grounded >= altitude[-1]:
        raise ValueError("surface altitude leaves no representable above-ground layer")
    i = int(altitude.searchsorted(grounded))
    if surface is None:
        if altitude[i] == grounded:
            return replace(
                levels,
                altitude_m=altitude[i:],
                pressure_pa=levels.pressure_pa[i:],
                temperature_k=levels.temperature_k[i:],
                abundance=levels.abundance[i:],
            )
        surface = _surface_between_levels(levels, float(grounded), i)
    next_i = int(altitude.searchsorted(grounded, side="right"))
    return replace(
        levels,
        altitude_m=np.concatenate((np.array([grounded], dtype=altitude.dtype), altitude[next_i:])),
        pressure_pa=np.concatenate(
            (np.array([surface.pressure_pa], dtype=altitude.dtype), levels.pressure_pa[next_i:])
        ),
        temperature_k=np.concatenate(
            (np.array([surface.temperature_k], dtype=altitude.dtype), levels.temperature_k[next_i:])
        ),
        abundance=_prepend_abundance(levels, surface.abundance, next_i),
    )


def _surface_between_levels[P: Float](
    levels: LevelAtmosphere[P], altitude_m: float, i: int
) -> SurfaceLevel[P]:
    if i == 0 or levels.pressure_pa[i] == 0:
        raise ValueError("explicit surface state required outside positive-pressure brackets")
    lo, hi = levels.altitude_m[i - 1 : i + 1]
    fraction = (altitude_m - float(lo)) / (float(hi) - float(lo))
    p0, p1 = levels.pressure_pa[i - 1 : i + 1]
    t0, t1 = levels.temperature_k[i - 1 : i + 1]
    abundance = (1 - fraction) * levels.abundance[i - 1] + fraction * levels.abundance[i]
    pressure = exp((1 - fraction) * log(float(p0)) + fraction * log(float(p1)))
    return SurfaceLevel(pressure, (1 - fraction) * float(t0) + fraction * float(t1), abundance)


def _prepend_abundance[P: Float](
    levels: LevelAtmosphere[P], abundance: FloatArray[P], start: int
) -> FloatArray[P]:
    require_same_float_dtype(levels.abundance, abundance)
    if abundance.shape != (len(levels.species),):
        raise ValueError("surface abundances must follow the profile species axis")
    return np.concatenate((abundance[None, :], levels.abundance[start:]), axis=0)


class LayerAtmosphere[P: Float]:
    """Describe consecutive layers with representative state and molecular amounts.

    Attributes:
        altitude_boundaries_m: Boundary altitudes in m, bottom to top, length n_layers + 1.
        pressure_pa: Representative pressure in Pa for each layer.
        temperature_k: Representative temperature in K for each layer.
        species: Unique gas identities in gas amount column order.
        dry_air_molecules_m2: Dry-air molecular amount per m² of horizontal area, by layer.
        gas_molecules_m2: Molecular amounts per m² with shape (layer, species).

    The column copies all arrays in one float32 or float64 dtype. Treat the arrays
    as read-only to preserve their validation and alignment. Operations on an
    unchanged column do not modify its arrays or share writable output buffers.
    """

    def __init__(
        self,
        altitude_boundaries_m: FloatArray[P],
        pressure_pa: FloatArray[P],
        temperature_k: FloatArray[P],
        species: tuple[GasSpecies, ...],
        dry_air_molecules_m2: FloatArray[P],
        gas_molecules_m2: FloatArray[P],
    ) -> None:
        """Bind representative thermodynamic state and integrated amounts to layer support.

        Args:
            altitude_boundaries_m: At least two finite, increasing boundary altitudes in m.
            pressure_pa: Finite, nonnegative representative pressure vector in Pa.
            temperature_k: Finite, positive representative temperature vector in K.
            species: Ordered gas identities for the amount columns.
            dry_air_molecules_m2: Finite, nonnegative amount vector in molecules per m².
            gas_molecules_m2: Finite, nonnegative amounts in molecules per m², in
                (layer, species) order. Non-water species occupy part of the dry air.

        Raises:
            ValueError: The boundaries, state, species order dtype or molecular amounts are invalid.
        """
        require_same_float_dtype(
            altitude_boundaries_m,
            pressure_pa,
            temperature_k,
            dry_air_molecules_m2,
            gas_molecules_m2,
        )
        altitude = _owned_altitudes(altitude_boundaries_m)
        layers = (altitude.size - 1,)
        _check_unique_species(species)
        dry_air = _owned_field(dry_air_molecules_m2, layers, "dry_air_molecules_m2")
        gases = _owned_field(gas_molecules_m2, (*layers, len(species)), "gas_molecules_m2")
        if _exceeds_budget(_non_water_columns(gases, species), dry_air):
            raise ValueError("non-water gas amounts exceed the dry-air amount")
        self.altitude_boundaries_m: Final = altitude
        self.pressure_pa: Final = _owned_field(pressure_pa, layers, "pressure_pa")
        self.temperature_k: Final = _owned_field(
            temperature_k, layers, "temperature_k", positive=True
        )
        self.species: Final = species
        self.dry_air_molecules_m2: Final = dry_air
        self.gas_molecules_m2: Final = gases

    def column_amounts(self) -> tuple[P, FloatArray[P]]:
        """Sum the complete represented vertical column.

        Returns:
            Dry-air total and a new vector of gas totals in species order, both in
            molecules per m² of horizontal area and in the column dtype.
        """
        return self.dry_air_molecules_m2.sum(), self.gas_molecules_m2.sum(axis=0)


def integrate_profile[P: Float](levels: LevelAtmosphere[P]) -> LayerAtmosphere[P]:
    """Integrate molecular amounts between consecutive atmospheric levels.

    Use the ideal gas law to obtain the total molecular density at each level.
    Integrate the dry-air density and each gas density by the trapezoidal rule:
    multiply the mean of the two boundary densities by the layer thickness.
    Representative pressure and temperature are means of the boundary values.

    Args:
        levels: Bottom-to-top pressure, temperature and composition on altitude boundaries.

    Returns:
        A new layer column on the supplied boundaries, in the original species order.

    Raises:
        ValueError: The resulting layer state or molecular amounts are invalid.
    """
    dry, basis = _level_air_densities(levels)
    gas_density = basis[:, None] * levels.abundance
    thickness = np.diff(levels.altitude_m)
    return LayerAtmosphere(
        levels.altitude_m,
        _endpoint_mean(levels.pressure_pa),
        _endpoint_mean(levels.temperature_k),
        levels.species,
        thickness * _endpoint_mean(dry),
        thickness[:, None] * _endpoint_mean(gas_density),
    )


def integrate_water_density_products[P: Float](
    levels: LevelAtmosphere[P],
) -> tuple[FloatArray[P], FloatArray[P]]:
    """Integrate water-water and water-dry-air density products over each layer.

    Infer each boundary density from the ideal gas law and the abundance basis.
    Treat each density as linear in altitude between adjacent boundaries and
    integrate their quadratic product exactly on that interval. Compute the
    densities and integrals in float64 before rounding to the profile dtype.

    Args:
        levels: Pressure, temperature and composition on increasing altitude
            boundaries. An omitted H2O species denotes a dry profile.

    Returns:
        Self and foreign density-product integrals, in that order. Both are new
        (layer,) vectors in molecule squared per m^5, aligned with
        ``integrate_profile(levels)`` and in the input dtype. Use float64 inputs
        if the integrated products exceed the float32 range.

    Raises:
        ValueError: The density-product integrals are nonfinite.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        water_ratio = np.asarray(
            _water_abundance(levels.abundance, levels.species), dtype=np.float64
        )
        dry, basis = _air_densities(
            levels.pressure_pa.astype(np.float64, copy=False),
            levels.temperature_k.astype(np.float64, copy=False),
            water_ratio,
            levels.abundance_convention,
        )
        water = basis * water_ratio
        thickness = np.diff(levels.altitude_m.astype(np.float64, copy=False))
        dtype = levels.altitude_m.dtype
        self_product = _integrate_linear_product(water, water, thickness).astype(dtype, copy=False)
        foreign_product = _integrate_linear_product(water, dry, thickness).astype(dtype, copy=False)
    if not (np.isfinite(self_product).all() and np.isfinite(foreign_product).all()):
        raise ValueError("water density-product integrals must be finite")
    return self_product, foreign_product


def remap_uniform_in_altitude[P: Float](
    layers: LayerAtmosphere[P],
    target_boundaries_m: FloatArray[P],
) -> LayerAtmosphere[P]:
    """Redistribute layer amounts by overlap with the requested altitude intervals.

    Args:
        layers: Source column with amounts integrated over each source interval.
        target_boundaries_m: Finite, strictly increasing boundary altitudes in m in
            the source altitude reference and dtype. They must lie within the source extent.
    Amount densities and the representative pressure and temperature are
    treated as constant within each source layer.

    Returns:
        An independent column on the target boundaries, with the original species order.
        Equal extents conserve each column total to rounding precision; narrower
        extents retain only the overlapping amounts.

    Raises:
        ValueError: Boundaries have invalid dtype or are outside the source extent,
            or the remapped state or amounts are invalid.
    """
    source = layers.altitude_boundaries_m
    require_same_float_dtype(source, target_boundaries_m)
    target = _owned_altitudes(target_boundaries_m)
    if target[0] < source[0] or target[-1] > source[-1]:
        raise ValueError("target boundaries must lie within the source column")

    thickness = np.diff(source)
    start = np.searchsorted(source, target[:-1], side="right") - 1
    stop = np.searchsorted(source, target[1:], side="left")
    shape = (target.size - 1,)
    pressure, temperature, dry_air = np.empty((3, *shape), dtype=source.dtype)
    gases = np.empty((*shape, len(layers.species)), dtype=source.dtype)
    for i, (first, end) in enumerate(zip(start, stop, strict=True)):
        crossed = slice(first, end)
        overlap = np.minimum(source[first + 1 : end + 1], target[i + 1]) - np.maximum(
            source[crossed], target[i]
        )
        fractions = overlap / thickness[crossed]
        state_weights = overlap / (target[i + 1] - target[i])
        pressure[i] = state_weights @ layers.pressure_pa[crossed]
        temperature[i] = state_weights @ layers.temperature_k[crossed]
        dry_air[i] = fractions @ layers.dry_air_molecules_m2[crossed]
        gases[i] = fractions @ layers.gas_molecules_m2[crossed]
    return LayerAtmosphere(target, pressure, temperature, layers.species, dry_air, gases)


def _level_air_densities[P: Float](
    levels: LevelAtmosphere[P],
) -> tuple[FloatArray[P], FloatArray[P]]:
    return _air_densities(
        levels.pressure_pa,
        levels.temperature_k,
        _water_abundance(levels.abundance, levels.species),
        levels.abundance_convention,
    )


def _air_densities[P: Float](
    pressure_pa: FloatArray[P],
    temperature_k: FloatArray[P],
    water_ratio: FloatArray[P] | float,
    convention: Literal["dry_air", "total_air"],
) -> tuple[FloatArray[P], FloatArray[P]]:
    """Resolve the gas density bases for the abundance convention.

    Returns:
        Dry-air and abundance-denominator number densities, in molecules per m³.
    """
    total = pressure_pa / (BOLTZMANN_J_K * temperature_k)
    if convention == "dry_air":
        dry = total / (1 + water_ratio)
        return dry, dry
    return total * (1 - water_ratio), total


def _integrate_linear_product(
    a: FloatArray[np.float64], b: FloatArray[np.float64], thickness: FloatArray[np.float64]
) -> FloatArray[np.float64]:
    """Integrate the product of linearly interpolated boundary values.

    Returns:
        One exact product integral per interval.
    """
    a0, a1 = a[:-1], a[1:]
    b0, b1 = b[:-1], b[1:]
    return thickness * (a0 * (2 * b0 + b1) + a1 * (b0 + 2 * b1)) / 6


def _owned_altitudes[P: Float](values: FloatArray[P]) -> FloatArray[P]:
    """Establish bottom-to-top altitude support.

    Returns:
        An independent copy with at least one interval.
    Raises:
        ValueError: The vector or its spacings are invalid.
    """
    altitude = values.copy()
    if altitude.ndim != 1 or altitude.size < 2 or not np.all(np.isfinite(altitude)):
        raise ValueError("altitude boundaries must be a finite vector with at least two entries")
    thickness = np.diff(altitude)
    if not np.all(np.isfinite(thickness) & (thickness > 0)):
        raise ValueError("altitude boundaries must have finite, strictly positive spacing")
    return altitude


def _owned_field[P: Float](
    values: FloatArray[P], shape: tuple[int, ...], name: str, *, positive: bool = False
) -> FloatArray[P]:
    """Check the field shape and sign before use in a column.

    Returns:
        An independent copy of the field.
    Raises:
        ValueError: The values are out of range, nonfinite or incorrectly shaped.
    """
    field = values.copy()
    in_range = field > 0 if positive else field >= 0
    if field.shape != shape or not np.all(np.isfinite(field) & in_range):
        domain = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must have shape {shape} with finite, {domain} values")
    return field


def _check_unique_species(species: tuple[GasSpecies, ...]) -> None:
    """Ensure each gas corresponds to a single column.

    Raises:
        ValueError: A species identity appears more than once.
    """
    if len(set(species)) != len(species):
        raise ValueError("species identities must be unique")


def _check_abundance_budget[P: Float](
    ratios: FloatArray[P],
    species: tuple[GasSpecies, ...],
    convention: Literal["dry_air", "total_air"],
) -> None:
    """Allow unlisted constituents while checking the represented gas fractions.

    Raises:
        ValueError: The convention is unknown or the fractions exceed the air budget.
    """
    if convention == "dry_air":
        dry_budget = 1.0
    elif convention == "total_air":
        dry_budget = 1 - _water_abundance(ratios, species)
    else:
        raise ValueError(f"unsupported abundance convention: {convention!r}")
    if _exceeds_budget(_non_water_columns(ratios, species), dry_budget):
        raise ValueError(f"abundances exceed the available air on the {convention} basis")


def _exceeds_budget[P: Float](amounts: FloatArray[P], budget: FloatArray[P] | float) -> bool:
    """Check the per-row budget with a tolerance for relative rounding error.

    Returns:
        Whether any row sum exceeds its budget.
    """
    tolerance = 8 * float(np.finfo(amounts.dtype).eps)
    return bool(np.any(amounts.sum(axis=1) > budget * (1 + tolerance)))


def _non_water_columns[P: Float](
    values: FloatArray[P], species: tuple[GasSpecies, ...]
) -> FloatArray[P]:
    """Exclude water from the composition matrix.

    Returns:
        The columns for represented dry-air constituents, in input order.
    """
    return values[:, [i for i, gas in enumerate(species) if gas != _WATER]]


def _water_abundance[P: Float](
    ratios: FloatArray[P], species: tuple[GasSpecies, ...]
) -> FloatArray[P] | float:
    """Identify the water term for converting between air bases.

    Returns:
        The H2O abundance vector, or scalar zero for a dry profile.
    """
    if _WATER in species:
        return ratios[:, species.index(_WATER)]
    return 0.0


def _endpoint_mean[P: Float](values: FloatArray[P]) -> FloatArray[P]:
    """Average consecutive values on the leading level axis.

    Returns:
        The arithmetic means on the layer axis, with other axes unchanged.
    """
    return values[:-1] * 0.5 + values[1:] * 0.5
