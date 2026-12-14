"""Internal integration of incident spectra in their declared coordinate at one pupil ray."""

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import cubature

from orsia_foundations.constants import LIGHT_SPEED_M_S, PLANCK_J_S
from orsia_foundations.grid import SpectralCoordinate, SpectralCoverage
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.radiometry import (
    PredictionStatus,
    RadianceStatus,
    TabulatedPupilRadiance,
    TabulatedRadianceSpectrum,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix
    from orsia_foundations.grid import SpectralGrid
    from orsia_foundations.radiometry import PointwisePupilRadiance, PupilRadiance, PupilRay

__all__ = ()

_PHOTONS_PER_J_NM = 1e-9 / (PLANCK_J_S * LIGHT_SPEED_M_S)
_NM_CM1 = 1e7
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_CELL_BATCH = 2048


class PredictionUnavailable(Exception):
    """Stop one increment without changing the support or dropping individual nodes."""

    def __init__(self, status: PredictionStatus) -> None:
        super().__init__(status.name)
        self.status = status


def integrate_pupil_spectrum(
    field: PupilRadiance,
    ray: PupilRay,
    time_s: float,
    bands: tuple[tuple[float, float], ...],
    spectral_knots: Callable[[], Float64Vector],
    area_at: Callable[[Float64Vector], Float64Vector],
) -> float:
    """Evaluate the spectral integral at the supplied ray and time.

    Resolve the quadrature knots only if the tabulated field can contribute photons.

    Returns:
        Electrons per steradian per second over the finite contributive bands.
    Raises:
        PredictionUnavailable: The field or part of its required support is unknown.
        ValueError: The supplied densities are invalid or integration fails.
    """
    if isinstance(field, TabulatedPupilRadiance):
        table = pupil_table(field, ray, time_s)
        if table is None:
            return 0.0
        return _integrate_table(table, bands, spectral_knots, area_at)

    waves, weights = pointwise_rule(bands, spectral_knots())
    return project_pointwise(field, ray, time_s, waves, photon_kernel(waves, area_at) * weights)


def pupil_table(
    field: TabulatedPupilRadiance, ray: PupilRay, time_s: float
) -> TabulatedRadianceSpectrum | None:
    """Evaluate one tabulated pupil field sample.

    Returns:
        The native spectrum, or None for established zero at all wavelengths.
    Raises:
        PredictionUnavailable: The field reports an unavailable spectrum.
    """
    table = field.tabulated_spectrum(ray, time_s)
    if isinstance(table, RadianceStatus):
        raise PredictionUnavailable(_field_status(table))
    return None if table == "zero" else table


def pointwise_rule(
    bands: tuple[tuple[float, float], ...], knots: Float64Vector
) -> tuple[Float64Vector, Float64Vector]:
    """Split nonempty bands at optical knots and place Gauss nodes in each piece.

    Returns:
        Wavelengths and spectral quadrature weights in nm.
    """
    pieces = np.array(tuple(_split(bands, knots)), dtype=np.float64)
    width = (pieces[:, 1] - pieces[:, 0]) / 2
    waves = (pieces[:, :1] + width[:, None] * (1 + _NODES)).ravel()
    weights = (width[:, None] * _WEIGHTS).ravel()
    return waves, weights


def project_pointwise(
    field: PointwisePupilRadiance,
    ray: PupilRay,
    time_s: float,
    waves: Float64Vector,
    coefficients: Float64Vector,
) -> float:
    """Query active wavelengths once and apply the corresponding photon coefficients.

    Returns:
        Signal in electrons for integrated weights or electrons per steradian per
        second for the weights of one ray and time.
    Raises:
        PredictionUnavailable: The field reports an unavailable spectrum.
        ValueError: The densities are invalid or misaligned.
    """
    active = coefficients > 0
    if not active.any():
        return 0.0
    query = waves[active]
    query.setflags(write=False)
    densities = field.spectrum(ray, time_s, query)
    if isinstance(densities, RadianceStatus):
        raise PredictionUnavailable(_field_status(densities))
    require_float_dtype(densities.dtype)
    if densities.shape != query.shape or not np.isfinite(densities).all():
        raise ValueError("pupil spectrum must be finite and aligned with its query")
    if np.any(densities < 0):
        raise ValueError("incident photon counting requires nonnegative spectral densities")
    return float(coefficients[active] @ densities)


def tabulated_basis_coefficients(
    grid: SpectralGrid | TabulatedRadianceSpectrum,
    bands: tuple[tuple[float, float], ...],
    spectral_knots: Callable[[], Float64Vector],
    area_at: Callable[[Float64Vector], Float64Vector],
) -> Float64Vector:
    """Integrate each native linear basis function at one ray and time.

    Returns:
        A coefficient per native grid point, in electrons per steradian per second
        per unit density in the grid coordinate.
    """
    if isinstance(grid, TabulatedRadianceSpectrum):
        # A table can have two distinct one-sided values at a shared segment boundary.
        segments = tuple(s.points for s in grid.segments)
        intervals = tuple((float(p[0]), float(p[-1])) for p in segments)
    else:
        segments = tuple(grid.points[a:b] for a, b in pairwise((0, *grid.breaks, grid.points.size)))
        intervals = grid.intervals
    bands = _covered_bands(grid.coordinate, intervals, bands)
    weights = np.zeros(sum(p.size for p in segments), dtype=np.float64)
    if isinstance(grid, TabulatedRadianceSpectrum) and not any(
        s.density.any() for s in grid.segments
    ):
        return weights
    inverse = grid.coordinate is SpectralCoordinate.WAVENUMBER_CM1
    knots = _native_knots(spectral_knots(), inverse)
    start = 0
    for points in segments:
        target = weights[start : start + points.size]
        start += points.size
        for cells, coefficients in _segment_coefficients(
            points.astype(np.float64, copy=False), bands, knots, area_at, inverse
        ):
            np.add.at(target, cells, coefficients[0])
            np.add.at(target, cells + 1, coefficients[1])
    return weights


def _field_status(status: RadianceStatus) -> PredictionStatus:
    if status in (
        RadianceStatus.OUTSIDE_SPECTRAL_SUPPORT,
        RadianceStatus.OUTSIDE_SPATIOTEMPORAL_SUPPORT,
    ):
        return PredictionStatus.OUTSIDE_MODEL
    return PredictionStatus.MISSING_FIELD


def _split(
    bands: tuple[tuple[float, float], ...], knots: Float64Vector
) -> Iterator[tuple[float, float]]:
    for lo, hi in bands:
        yield from pairwise((lo, *(float(k) for k in knots[(lo < knots) & (knots < hi)]), hi))


def photon_kernel(
    waves: Float64Vector, area_at: Callable[[Float64Vector], Float64Vector]
) -> Float64Vector:
    """Convert effective area to a spectral photon response.

    Returns:
        Effective area times photons per joule at each vacuum wavelength in nm.
    """
    return (waves * _PHOTONS_PER_J_NM) * area_at(waves)


def _integrate_table(
    table: TabulatedRadianceSpectrum,
    bands: tuple[tuple[float, float], ...],
    spectral_knots: Callable[[], Float64Vector],
    area_at: Callable[[Float64Vector], Float64Vector],
) -> float:
    intervals = tuple((float(s.points[0]), float(s.points[-1])) for s in table.segments)
    bands = _covered_bands(table.coordinate, intervals, bands)
    if not any(segment.density.any() for segment in table.segments):
        return 0.0
    inverse = table.coordinate is SpectralCoordinate.WAVENUMBER_CM1
    knots = _native_knots(spectral_knots(), inverse)
    total = 0.0
    for segment in table.segments:
        for cells, coefficients in _segment_coefficients(
            segment.points.astype(np.float64, copy=False), bands, knots, area_at, inverse
        ):
            total += float(
                coefficients[0] @ segment.density[cells]
                + coefficients[1] @ segment.density[cells + 1]
            )
    return total


def _covered_bands(
    coordinate: SpectralCoordinate,
    intervals: tuple[tuple[float, float], ...],
    bands: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    inverse = coordinate is SpectralCoordinate.WAVENUMBER_CM1
    if inverse:
        bands = tuple((_NM_CM1 / hi, _NM_CM1 / lo) for lo, hi in reversed(bands))
    actual = SpectralCoverage(coordinate, _union(intervals))
    if not actual.covers(SpectralCoverage(coordinate, _union(bands))):
        raise PredictionUnavailable(PredictionStatus.OUTSIDE_MODEL)
    return bands


def _native_knots(knots: Float64Vector, inverse: bool) -> Float64Vector:
    return _NM_CM1 / knots[::-1] if inverse else knots


def _segment_coefficients(
    points: Float64Vector,
    bands: tuple[tuple[float, float], ...],
    knots: Float64Vector,
    area_at: Callable[[Float64Vector], Float64Vector],
    inverse: bool,
) -> Iterator[tuple[np.ndarray[tuple[int], np.dtype[np.intp]], FloatDenseMatrix[np.float64]]]:
    # Each piece uses the two values of its own native linear cell.
    pieces = tuple(
        (lo, hi) for lo, hi in _split(bands, knots) if points[0] < hi and lo < points[-1]
    )
    if not pieces:
        return
    lo, hi = np.array(pieces, dtype=np.float64).T
    first = np.maximum(0, np.searchsorted(points, lo, side="right") - 1)
    stop = np.minimum(points.size - 1, np.searchsorted(points, hi))
    cells = np.concatenate(
        tuple(np.arange(a, b, dtype=np.intp) for a, b in zip(first, stop, strict=True))
    )
    lower, upper = np.repeat(lo, stop - first), np.repeat(hi, stop - first)
    # Bound the optical query and cubature temporaries for fine grids and interferograms.
    for start in range(0, cells.size, _CELL_BATCH):
        block = slice(start, start + _CELL_BATCH)
        indices = cells[block]
        x0, x1 = points[indices], points[indices + 1]
        limits = np.stack((x0, x1, np.maximum(lower[block], x0), np.minimum(upper[block], x1)))
        yield indices, _cell_coefficients(limits, area_at, inverse)


def _union(intervals: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    merged: list[tuple[float, float]] = []
    for lo, hi in intervals:
        if merged and merged[-1][1] >= lo:
            merged[-1] = merged[-1][0], max(merged[-1][1], hi)
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _cell_coefficients(
    limits: FloatDenseMatrix[np.float64],
    area_at: Callable[[Float64Vector], Float64Vector],
    inverse: bool,
) -> FloatDenseMatrix[np.float64]:
    x0, x1, a, b = limits
    width = b - a
    native_width = x1 - x0
    # Form the basis from local distances before rebuilding the high-offset
    # spectral coordinate. Otherwise subtracting nearby rounded wavelengths
    # injects noise that can prevent convergence on fine native grids.
    left = (a - x0) / native_width
    right = (x1 - b) / native_width
    span = width / native_width

    def evaluate(nodes: FloatDenseMatrix[np.float64]) -> np.ndarray:
        x = a + nodes * width
        wave = _NM_CM1 / x if inverse else x
        kernel = photon_kernel(wave.ravel(), area_at).reshape(x.shape) * width
        return np.stack(
            ((right + (1 - nodes) * span) * kernel, (left + nodes * span) * kernel), axis=1
        )

    # Both basis coefficients are integrated before any density is used. Mapping the
    # cells to a common unit interval allows vector evaluation of the same optical law.
    result = cubature(evaluate, (0.0,), (1.0,), rule="gk21", rtol=1e-10, atol=0.0)
    if result.status != "converged" or not np.isfinite(result.estimate).all():
        raise ValueError("native spectral coefficients did not converge")
    return result.estimate
