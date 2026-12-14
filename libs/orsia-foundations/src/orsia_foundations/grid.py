"""Define spectral coverage, sampling, integration and vacuum coordinate conversion."""

from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from math import isfinite
from operator import index
from typing import Final

import numpy as np

from .constants import NM_PER_CM
from .precision import Float, FloatArray, require_same_float_dtype


class SpectralCoordinate(Enum):
    """Vacuum spectral coordinate and unit for an ordered grid."""

    WAVELENGTH_NM = "wavelength_nm"
    WAVENUMBER_CM1 = "wavenumber_cm1"


@dataclass(frozen=True)
class SpectralCoverage:
    """Declare the physical spectral domain independently of samples and quadrature.

    Attributes:
        coordinate: Vacuum wavelength in nm or vacuum wavenumber in cm-1.
        intervals: Nonempty ordered tuple of closed (low, high) intervals in the
            coordinate unit, or None when coverage is unknown. Each interval has
            finite positive endpoints and positive width. Consecutive intervals
            must be separated by a gap. Invalid declarations raise ValueError.
    """

    coordinate: SpectralCoordinate
    intervals: tuple[tuple[float, float], ...] | None

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate, SpectralCoordinate):
            raise ValueError("coordinate must be a SpectralCoordinate")
        if self.intervals is None:
            return
        intervals = tuple((float(low), float(high)) for low, high in self.intervals)
        if not intervals or any(not (0 < low < high and isfinite(high)) for low, high in intervals):
            raise ValueError("coverage needs finite positive endpoints and positive widths")
        if any(high >= low for (_, high), (low, _) in pairwise(intervals)):
            raise ValueError("coverage intervals must be ordered and separated by gaps")
        object.__setattr__(self, "intervals", intervals)

    def covers(self, requested: SpectralCoverage) -> bool:
        """Check whether every requested interval fits within one declared interval.

        Args:
            requested: Physical intervals in the same coordinate.

        Returns:
            True for complete containment with inclusive endpoints, or False if
            either domain is unknown or any requested interval is not covered.

        Raises:
            ValueError: The coordinates differ. Convert explicitly before comparing.
        """
        if self.coordinate != requested.coordinate:
            raise ValueError("coverage coordinates must match")
        intervals = self.intervals
        if intervals is None or requested.intervals is None:
            return False
        return all(
            any(left <= low and high <= right for left, right in intervals)
            for low, high in requested.intervals
        )


class SpectralGrid[P: Float]:
    """Bind point samples and trapezoidal quadrature to one spectral coordinate.

    Attributes:
        coordinate: Vacuum wavelength in nm or vacuum wavenumber in cm-1.
        points: Positive, strictly increasing float32 or float64 vector in the coordinate unit.
        breaks: Indices of the first points of segments after the first, in increasing order.
        intervals: Closed (low, high) sampled segment bounds in the coordinate unit.
        coverage: Declared physical intervals, independent of the sampled segments.
        integration_weights: Vector in point order, in the coordinate unit and points dtype.

    The grid owns its points and weights. Treat both arrays as read-only:
    in-place edits can make the points, intervals and weights inconsistent.
    """

    def __init__(
        self,
        coordinate: SpectralCoordinate,
        points: FloatArray[P],
        *,
        breaks: tuple[int, ...] = (),
        coverage: SpectralCoverage | None = None,
    ) -> None:
        """Construct a segmented integration grid with optional physical coverage.

        Args:
            coordinate: Unit of all supplied point coordinates.
            points: Positive, finite, strictly increasing float32 or float64 point vector.
                The grid copies this vector so the caller can reuse its buffer.
            breaks: Zero-based start indices of subsequent segments; the default
                treats all points as one continuous segment.
            coverage: Physical intervals in the grid coordinate. Omission or None
                leaves coverage unknown. Coverage does not set breaks or weights.

        Raises:
            ValueError: The coordinate or points are invalid, the coverage coordinate
                differs, or breaks do not partition points into segments of at least two.
            TypeError: A break is not an integer index.
        """
        if not isinstance(coordinate, SpectralCoordinate):
            raise ValueError("coordinate must be a SpectralCoordinate")
        if coverage is not None and coverage.coordinate != coordinate:
            raise ValueError("coverage coordinate must match the grid")
        if points.ndim != 1:
            raise ValueError("spectral points must be one-dimensional")

        require_same_float_dtype(points)
        samples = points.copy()
        widths = np.diff(samples)
        if not np.all(np.isfinite(samples) & (samples > 0)) or np.any(widths <= 0):
            raise ValueError("spectral points must be finite, positive and strictly increasing")

        starts = tuple(index(i) for i in breaks)
        segments = tuple(pairwise((0, *starts, samples.size)))
        if any(stop - start < 2 for start, stop in segments):
            raise ValueError("breaks must partition the grid into segments of at least two points")

        half_widths = widths / 2
        for start in starts:
            half_widths[start - 1] = 0.0
        weights = np.zeros_like(samples)
        weights[:-1] += half_widths
        weights[1:] += half_widths
        intervals = tuple(
            (float(samples[start]), float(samples[stop - 1])) for start, stop in segments
        )

        self.coordinate: Final[SpectralCoordinate] = coordinate
        self.points: Final[FloatArray[P]] = samples
        self.breaks: Final[tuple[int, ...]] = starts
        self.intervals: Final[tuple[tuple[float, float], ...]] = intervals
        self.coverage: Final[SpectralCoverage] = (
            SpectralCoverage(coordinate, None) if coverage is None else coverage
        )
        self.integration_weights: Final[FloatArray[P]] = weights

    def has_same_points[Q: Float](self, other: SpectralGrid[Q]) -> bool:
        """Check exact alignment for pointwise operations.

        Args:
            other: Grid to compare with this grid.

        Returns:
            True when the coordinate and ordered point values match exactly.
            Breaks, integration weights and physical coverage are independent.
        """
        return self.coordinate == other.coordinate and np.array_equal(self.points, other.points)

    def integrate(self, values: FloatArray[P]) -> P:
        """Integrate over sampled segments, skipping breaks.

        Args:
            values: Finite vector in grid point order and dtype. Signed values are allowed.

        Returns:
            Trapezoidal integral as a NumPy scalar in the grid dtype, in the input
            value unit times the coordinate unit.

        Raises:
            ValueError: Values are not a finite vector matching the grid length and dtype.
        """
        require_same_float_dtype(self.points, values)
        _validate_samples(self.points.shape, values)
        return self.integration_weights @ values


def convert_spectral_coverage(
    coverage: SpectralCoverage, target_coordinate: SpectralCoordinate
) -> SpectralCoverage:
    """Express a declared physical domain in another vacuum coordinate.

    Args:
        coverage: Source coordinate and physical intervals, or unknown coverage.
        target_coordinate: Coordinate for the returned coverage.

    Returns:
        The original coverage for an unchanged coordinate, or coverage with
        reciprocal interval endpoints and reversed interval order. Unknown
        coverage stays unknown.

    Raises:
        ValueError: The target coordinate is invalid or reciprocal endpoints
            cannot represent the intervals and gaps in float64.
    """
    if coverage.coordinate == target_coordinate:
        return coverage
    intervals = coverage.intervals
    return SpectralCoverage(
        target_coordinate,
        None
        if intervals is None
        else tuple((NM_PER_CM / high, NM_PER_CM / low) for low, high in reversed(intervals)),
    )


def convert_spectral_grid[P: Float](
    grid: SpectralGrid[P], target_coordinate: SpectralCoordinate
) -> SpectralGrid[P]:
    """Express the same samples and physical coverage in a target coordinate.

    Args:
        grid: Source grid in vacuum wavelength or wavenumber.
        target_coordinate: Coordinate for the returned grid.

    Returns:
        The original grid if its coordinate matches, or a new grid with
        reciprocal points and segments in reverse order, converted coverage and
        new integration weights. The points and weights retain the source dtype.

    Raises:
        ValueError: The target coordinate, resulting points or coverage are invalid.
    """
    if grid.coordinate == target_coordinate:
        return grid
    points = grid.points
    breaks = tuple(points.size - start for start in reversed(grid.breaks))
    return SpectralGrid(
        target_coordinate,
        NM_PER_CM / points[::-1],
        breaks=breaks,
        coverage=convert_spectral_coverage(grid.coverage, target_coordinate),
    )


def convert_transmission[P: Float, Q: Float](
    grid: SpectralGrid[P],
    transmission: FloatArray[Q],
    target_coordinate: SpectralCoordinate,
) -> tuple[SpectralGrid[P], FloatArray[Q]]:
    """Carry dimensionless transmission to a target grid without changing its values.

    Args:
        grid: Source grid in vacuum wavelength or wavenumber.
        transmission: Finite, dimensionless float32 or float64 vector in source point order.
        target_coordinate: Coordinate for the returned grid.

    Returns:
        The target grid and a new writable vector in target point order.
        Conversion reverses the vector without scaling it or changing its dtype.

    Raises:
        ValueError: The target grid or transmission samples are invalid.
    """
    require_same_float_dtype(transmission)
    _validate_samples(grid.points.shape, transmission)
    target = convert_spectral_grid(grid, target_coordinate)
    return target, (transmission if target is grid else transmission[::-1]).copy()


def convert_density[P: Float](
    grid: SpectralGrid[P],
    spectral_density: FloatArray[P],
    target_coordinate: SpectralCoordinate,
) -> tuple[SpectralGrid[P], FloatArray[P]]:
    """Carry a point density to a target coordinate using the absolute Jacobian.

    Args:
        grid: Source grid in vacuum wavelength or wavenumber.
        spectral_density: Finite vector in source point order and grid dtype,
            per unit of the source coordinate. Signed values are allowed.
        target_coordinate: Coordinate for the returned grid.

    Returns:
        The target grid and a new writable vector in target point order and grid dtype,
        per unit of the target coordinate. The density integral is conserved
        within the quadrature accuracy on the two grids.

    Raises:
        ValueError: The target grid or input density samples are invalid, or dtypes differ.
    """
    require_same_float_dtype(grid.points, spectral_density)
    _validate_samples(grid.points.shape, spectral_density)
    target = convert_spectral_grid(grid, target_coordinate)
    if target is grid:
        return target, spectral_density.copy()
    # For reciprocal coordinates x and y, |dx/dy| = x / y at matched points.
    return target, spectral_density[::-1] * (grid.points[::-1] / target.points)


def _validate_samples(shape: tuple[int, ...], values: FloatArray[Float]) -> None:
    """Check finite vector shape; the caller supplies values in grid order.

    Raises:
        ValueError: Values are not a finite vector matching the grid length.
    """
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ValueError("spectral values must be a finite vector matching the grid length")
