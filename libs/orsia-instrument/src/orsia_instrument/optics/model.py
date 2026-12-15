"""Define the optical instrument model between the entrance optics and the detector."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from math import isfinite
from typing import Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralCoverage, convert_spectral_coverage
from orsia_foundations.precision import Float, FloatArray, FloatDType, require_float_dtype
from orsia_foundations.time import TimeInterval, validate_utc_epoch

from ..camera.components import DetectorPlacement, EntranceOptics, FocalPlaneArray


@dataclass(frozen=True, slots=True)
class FieldWindow:
    """A rectangular field window with an optional finite optical spread.

    The ray (x, y, distance_m) passes through (x, y) in the reference plane.
    The spread gives the maximum displacement along each plane axis, so the
    expanded window contains every ray admitted by the window. The window does
    not specify how much light reaches the pixel.

    Attributes:
        x_bounds_m: Increasing left and right coordinates in metres.
        y_bounds_m: Increasing bottom and top coordinates in metres.
        distance_m: Positive distance from the pupil to the reference plane along +z.
        spread_xy_m: Nonnegative optical spread half-widths along x and y in metres.
    """

    x_bounds_m: tuple[float, float]
    y_bounds_m: tuple[float, float]
    distance_m: float = 1.0
    spread_xy_m: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class PixelOpticalSupport:
    """Directions and wavelengths that can deliver photons to one pixel during a shutter interval.

    Support is optical, before detector QE. It encloses possible contributions and can include
    samples with zero transmittance.

    Attributes:
        field_windows: Physical field windows whose union includes all contributing forward rays
            over the shutter interval and modelled bands. Declare distinct narrow windows
            separately. Windows may overlap. An empty tuple means no direction contributes.
        spectral_bands_nm: Fixed bands for the whole exposure, or a callable returning bands for
            one read-only (3,) float32 or float64 instrument unit ray towards the scene, the UTC
            epoch and the double-precision elapsed SI seconds (including leap seconds). The
            callable receives these positional arguments in that order and must
            give the same result for the same ray and instant regardless of query order.
            Bands are ordered, closed (low, high) intervals in vacuum nm with finite positive
            bounds, positive widths and gaps. Include all wavelengths that can contribute over
            positive width. An empty tuple means no band contributes; None means no optical
            spectral restriction. The callable raises ValueError if it cannot establish the bands.
        spectral_knots_nm: Optional callable for ray- or time-dependent spectral breakpoints.
            It receives the same ray, epoch and elapsed seconds as the bands callback, followed
            by the nonempty tuple of positive-width bands in vacuum nm, after intersecting the
            optical bands, QE and incident radiance support. The bands may share an endpoint.
            Return a 1D float32 or float64 array of finite, positive, strictly increasing vacuum
            nm knots (possibly empty). Only interior knots in the integration bands affect
            quadrature. Fixed knots belong in SpectralCalibration. The integrator rounds moving
            knots to working precision and merges coincident breaks.
        time_knots_s: Finite, strictly increasing breakpoints inside the queried exposure, in
            elapsed SI seconds at its epoch. Native exposure integration applies its temporal
            quadrature separately on either side of each breakpoint. An empty tuple adds no breaks.
    """

    field_windows: tuple[FieldWindow, ...]
    spectral_bands_nm: (
        tuple[tuple[float, float], ...]
        | None
        | Callable[[FloatArray[Float], datetime, float], tuple[tuple[float, float], ...] | None]
    )
    spectral_knots_nm: SpectralKnots | None = None
    time_knots_s: tuple[float, ...] = ()


type SpectralKnots = Callable[
    [FloatArray[Float], datetime, float, tuple[tuple[float, float], ...]], FloatArray[Float]
]


class OpticalCoverageError(ValueError):
    """Report an otherwise contributing sample with no established optical characterization."""


def partition_axis(
    bounds: tuple[float, float], cuts: tuple[float, ...]
) -> tuple[tuple[float, float], ...]:
    """Split an axis interval at distinct interior geometry transitions.

    Returns:
        Ordered subintervals covering the input bounds.
    """
    low, high = bounds
    return tuple(pairwise((low, *sorted({x for x in cuts if low < x < high}), high)))


class OpticalInstrument(Protocol):
    """Model how the instrument distributes photons from the entrance pupil to the detector.

    Use the supplied EntranceOptics and FocalPlaneArray to evaluate photon delivery to a selected
    pixel and declare its spectral and angular support over an exposure. The camera applies detector
    QE separately.
    """

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Check whether the supplied entrance optics and whole FPA are compatible with the model.

        Args:
            entrance: Entrance-pupil reference and available objective prescription.
            fpa: Detector to which the instrument delivers photons.

        Raises:
            ValueError: The entrance or detector is incompatible with the instrument.
        """
        ...

    def transmittance(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        directions_i: FloatArray[Float],
        times_s: FloatArray[np.float64],
        wavelength_nm: FloatArray[Float],
        *,
        epoch: datetime,
        working_dtype: FloatDType[Float],
    ) -> FloatArray[np.float64]:
        """Evaluate absolute photon fractions before detector conversion.

        Args:
            entrance: Entrance-pupil reference and available objective prescription.
            placement: Detector to which the instrument delivers photons.
            pixel_rc: Zero-based (row, column) local to the placed detector.
            directions_i: Borrowed read-only float32 or float64 (N, 3) instrument unit rays
                towards the scene.
            times_s: Borrowed read-only float64 (N,) elapsed SI seconds paired with the rays.
            wavelength_nm: Borrowed read-only float32 or float64 (K,) vacuum wavelengths,
                in query order.
            epoch: UTC epoch for elapsed seconds. Evaluation uses explicitly retained optical state.
            working_dtype: Float32 or float64 precision for evaluating optical factors.

        Returns:
            A fresh float64 (N, K) array of finite fractions in [0, 1], excluding QE and pupil
            projection. Multiply the factors in float64. For passive transport the fractions
            sum to at most one over disjoint pixels.

        Raises:
            ValueError: Coordinates or model output are malformed.
            OpticalCoverageError: A potentially contributing sample lacks optical
                characterization. Missing coverage does not imply zero transmission.
        """
        ...

    def optical_support(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        exposure: TimeInterval,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        """Declare the pixel's optical support for the exposure, once per pixel.

        Args:
            entrance: Entrance-pupil reference and available objective prescription.
            placement: Detector to which the instrument delivers photons.
            pixel_rc: Zero-based (row, column) local to the placed detector.
            exposure: Closed interval at the acquisition epoch, including the shutter closing
                instant. This support query does not change the stored half-open collection window.
            working_dtype: Precision used by the integrator for ray and wavelength coordinates.

        Returns:
            The physical field windows and fixed or ray- and time-dependent bands before QE.
            The integrator selects all quadrature subdivisions, nodes and weights.

        Raises:
            ValueError: The model cannot establish the field windows or fixed bands for this
                exposure. Missing calibration does not establish empty or unrestricted support.
        """
        ...


@runtime_checkable
class OpticalOutputPorts(Protocol):
    """Optional optical output labels for native pixels on one detector."""

    def port_at(self, pixel_rc: tuple[int, int]) -> str | None:
        """Return the optical output label at a native pixel, or None if unlabelled."""
        ...


@runtime_checkable
class SpectralCalibration(Protocol):
    """Optional precision preparation for a instrument with tabulated optical factors."""

    def spectral_calibration(
        self, entrance: EntranceOptics, *, working_dtype: FloatDType[Float]
    ) -> tuple[EntranceOptics, Self, tuple[FloatArray[Float], ...]]:
        """Use consistent wavelength coordinates for evaluation and spectral integration.

        Returns:
            The entrance and instrument (originals or new models) and the strictly increasing
            vacuum-nm knot arrays of their spectral factors, without changing their geometry.
            Include each table's endpoints and any known interior breaks. The returned models
            use the same working-precision representation of the knots and band limits as the
            integrator. No inputs are modified; the returned models must work independently.

        Raises:
            ValueError: The spectral calibration cannot be represented in working_dtype.
        """
        ...


def window_axes[P: Float](
    window: FieldWindow, dtype: np.dtype[P]
) -> tuple[tuple[P, P, P], tuple[P, P, P], P]:
    """Express the field geometry at ray precision.

    Returns:
        The (low, high, spread) triples for x and y, then the distance to the plane.

    Raises:
        ValueError: Geometry is invalid or cannot be represented in the ray dtype.
    """
    scalar = dtype.type
    with np.errstate(over="ignore", under="ignore"):
        distance = scalar(window.distance_m)
        rx, ry = window.spread_xy_m
        x = (*map(scalar, window.x_bounds_m), scalar(rx))
        y = (*map(scalar, window.y_bounds_m), scalar(ry))
    if not 0 < distance < np.inf or not all(isfinite(r) and r >= 0 for r in (rx, ry)):
        raise ValueError("field window needs positive plane distance and nonnegative spread")
    return x, y, distance


def expanded_slopes[P: Float](lo: P, hi: P, spread: P, distance: P) -> tuple[P, P]:
    """Project an expanded window axis to ray slopes.

    Returns:
        The finite, strictly increasing outer bounds of the expanded window.

    Raises:
        ValueError: The core or expanded bounds cannot be resolved in the slope dtype.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        left, right = (lo - spread) / distance, (hi + spread) / distance
        valid = lo / distance < hi / distance and left < right
    if not (valid and isfinite(left) and isfinite(right)):
        raise ValueError("field window bounds cannot be resolved in the coordinate dtype")
    return left, right


def working_wavelength_knots[P: Float](
    wavelengths: tuple[float, ...] | FloatArray[Float], dtype: np.dtype[P]
) -> FloatArray[P]:
    """Represent vacuum wavelength knots at working precision.

    Returns:
        A one-dimensional array in dtype, borrowing the input if already compatible.

    Raises:
        ValueError: The knots are not finite, positive and strictly increasing in dtype.
    """
    with np.errstate(over="ignore", under="ignore"):
        knots = np.asarray(wavelengths, dtype=dtype)
    if not increasing_wavelengths(knots):
        raise ValueError(
            "optical wavelength knots must be finite, positive and increasing in working_dtype"
        )
    return knots


def working_curve[P: Float](
    curve: SpectralCurve[Float], dtype: np.dtype[P]
) -> SpectralCurve[Float]:
    """Narrow a calibration only if necessary, without changing the supplied curve.

    Returns:
        The curve in its original dtype or a new one with narrower knots and values.
    """
    if dtype.itemsize >= curve.wavelength_nm.dtype.itemsize:
        return curve
    return SpectralCurve(
        working_wavelength_knots(curve.wavelength_nm, dtype), curve.values.astype(dtype)
    )


def working_spectral_fraction(
    value: SpectralCurve[Float] | float, dtype: np.dtype[Float]
) -> tuple[SpectralCurve[Float] | float, tuple[FloatArray[Float], ...]]:
    """Prepare a scalar or tabulated fraction for exposure integration.

    Returns:
        The original or narrowed fraction and the wavelength knots of a table, if present.

    Raises:
        ValueError: Table knots cannot be resolved in dtype.
    """
    if isinstance(value, SpectralCurve):
        curve = working_curve(value, dtype)
        return curve, (curve.wavelength_nm,)
    return value, ()


def increasing_wavelengths(waves: FloatArray[Float]) -> bool:
    """Check the coordinates of a spectral grid.

    Returns:
        True for a vector of finite, positive and strictly increasing wavelengths.
    """
    return bool(
        waves.ndim == 1
        and (np.isfinite(waves) & (waves > 0)).all()
        and (waves[1:] > waves[:-1]).all()
    )


def intersect_wavelength_intervals[T: float | Float](
    first: tuple[tuple[T, T], ...] | None, second: tuple[tuple[T, T], ...] | None
) -> tuple[tuple[T, T], ...] | None:
    """Intersect ordered, disjoint wavelength intervals; None is unrestricted.

    Returns:
        Ordered overlaps of positive width in vacuum nm, retaining the input precision,
        or None when both inputs are unrestricted.
    """
    if first is None:
        return second
    if second is None:
        return first
    overlaps = []
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i], second[j]
        low, high = max(a[0], b[0]), min(a[1], b[1])
        if low < high:
            overlaps.append((low, high))
        if a[1] <= b[1]:
            i += 1
        if b[1] <= a[1]:
            j += 1
    return tuple(overlaps)


def validate_coordinates(
    epoch: datetime,
    directions_i: FloatArray[Float],
    times_s: FloatArray[np.float64],
    wavelength_nm: FloatArray[Float],
) -> None:
    """Check pre-shaped optical coordinates independently of throughput.

    Raises:
        ValueError: The coordinates are invalid, their dtypes are unsupported, or the epoch
            is not UTC.
    """
    require_float_dtype(directions_i.dtype)
    require_float_dtype(wavelength_nm.dtype)
    if times_s.dtype != np.float64:
        raise ValueError("optical times must use float64")
    if wavelength_nm.ndim != 1 or not (np.isfinite(wavelength_nm) & (wavelength_nm > 0)).all():
        raise ValueError("expected a 1D array of finite positive vacuum wavelengths")
    _require_unit_directions(directions_i)
    validate_utc_epoch(epoch)
    if not np.isfinite(times_s).all():
        raise ValueError("optical times must be finite")


def covered_wavelengths(
    waves: FloatArray[Float],
    coverages: tuple[SpectralCoverage, ...],
    *,
    round_bounds: bool = False,
) -> NDArray[np.bool_]:
    """Intersect declared wavelength domains at the requested vacuum-nm samples.

    Bounds retain their precision unless round_bounds selects the query representation.

    Returns:
        A fresh boolean mask in wavelength order. No constraints give an all-true mask.
    """
    scalar = waves.dtype.type if round_bounds else np.float64
    common = np.ones(waves.shape, dtype=np.bool_)
    for coverage in coverages:
        intervals = convert_spectral_coverage(coverage, SpectralCoordinate.WAVELENGTH_NM).intervals
        supported = np.zeros(waves.shape, dtype=np.bool_)
        with np.errstate(over="ignore", under="ignore"):
            for lo, hi in intervals or ():
                supported |= (waves >= scalar(lo)) & (waves <= scalar(hi))
        common &= supported
    return common


def _require_unit_directions(directions: FloatArray[Float]) -> None:
    tolerance = max(1e-12, 4 * float(np.finfo(directions.dtype).eps))
    with np.errstate(over="ignore"):
        norms = np.hypot(np.hypot(directions[..., 0], directions[..., 1]), directions[..., 2])
    if not (np.abs(norms - 1) <= tolerance).all():
        raise ValueError("optical directions must be finite unit vectors")
