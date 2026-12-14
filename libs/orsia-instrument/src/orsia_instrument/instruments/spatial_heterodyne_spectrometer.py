"""Model a balanced one-dimensional spatial heterodyne spectrometer near Littrow."""

from dataclasses import dataclass, field, replace
from itertools import combinations
from math import isfinite, pi, tan
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import require_float_dtype

from ..components import require_spectral_fraction, spectral_fraction
from .optical_instrument import (
    PixelOpticalSupport,
    covered_wavelengths,
    intersect_wavelength_intervals,
    validate_coordinates,
    window_axes,
    working_curve,
    working_spectral_fraction,
)
from .two_beam_interferometer import fringe_wavelength_partition

if TYPE_CHECKING:
    from datetime import datetime
    from typing import Literal

    from orsia_foundations.precision import Float, FloatArray, FloatDType
    from orsia_foundations.time import TimeInterval

    from ..components import Detector, DetectorPlacement, EntranceOptics, FocalPlaneArray
    from .optical_instrument import FieldWindow


@dataclass(frozen=True, slots=True, kw_only=True)
class SHSPortRegion:
    """Define the rectangular group of native pixels that collects one SHS output.

    Attributes:
        row_bounds: Zero-based detector row interval (start inclusive, stop exclusive).
        column_bounds: Zero-based detector column interval (start inclusive, stop exclusive).

    Raises:
        TypeError: A region edge is not integral.
        ValueError: A region interval is empty or has a negative index.
    """

    row_bounds: tuple[int, int]
    column_bounds: tuple[int, int]

    def __post_init__(self) -> None:
        for name, bounds in (
            ("row_bounds", self.row_bounds),
            ("column_bounds", self.column_bounds),
        ):
            start, stop = map(index, bounds)
            if not 0 <= start < stop:
                raise ValueError(
                    "SHS port bounds must define a nonempty region with nonnegative indices"
                )
            object.__setattr__(self, name, (start, stop))

    @property
    def _shape_rc(self) -> tuple[int, int]:
        r0, r1 = self.row_bounds
        c0, c1 = self.column_bounds
        return r1 - r0, c1 - c0

    def _contains(self, pixel_rc: tuple[int, int]) -> bool:
        row, col = pixel_rc
        r0, r1 = self.row_bounds
        c0, c1 = self.column_bounds
        return r0 <= row < r1 and c0 <= col < c1


@dataclass(frozen=True, slots=True, eq=False)
class SpatialHeterodyneSpectrometer:
    """Model a paraxial SHS with complementary outputs on one detector.

    Uniform output illumination spreads one sky row's port flux across its full
    strip, including inactive area. The fringe origin is at the centre of each port.

    Attributes:
        littrow_wavenumber_m_inv: Littrow vacuum wavenumber in m⁻¹.
        littrow_angle_rad: Littrow angle in radians, strictly between zero and pi/2.
        magnification: Signed nonzero scale from the grating plane to detector x.
        row_fields: One disjoint hard angular window per sky row, in increasing native row order
            within each region. Both projected axes must have finite, strictly increasing bounds.
            All fringe columns share the row field.
        transmission: Absolute filter transmission with finite characterised support.
        plus_region: Native pixel region for the plus port.
        minus_region: Optional minus port region, disjoint from and the same shape as
            the plus region. An omitted minus port is lost without redistribution.
        visibility: Fringe visibility in [0, 1].
        internal_transmission: Absolute throughput of the optics common to both outputs,
            excluding the objective, input filter, port split and detector collection.
            Use a constant or a SpectralCurve in vacuum nm with fractions in [0, 1].
            The default is 1.0.

    Raises:
        ValueError: Invalid geometry, visibility, filter or internal transmission.
    """

    littrow_wavenumber_m_inv: float
    littrow_angle_rad: float
    magnification: float
    row_fields: tuple[FieldWindow, ...]
    transmission: SpectralCurve[Float]
    plus_region: SHSPortRegion
    minus_region: SHSPortRegion | None = None
    visibility: float = 1.0
    internal_transmission: SpectralCurve[Float] | float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        if not (isfinite(self.littrow_wavenumber_m_inv) and self.littrow_wavenumber_m_inv > 0):
            raise ValueError("Littrow wavenumber must be finite and positive")
        if not 0 < self.littrow_angle_rad < pi / 2:
            raise ValueError("Littrow angle must lie strictly between zero and pi/2")
        if not isfinite(self.magnification) or self.magnification == 0:
            raise ValueError("signed magnification must be finite and nonzero")
        if not 0 <= self.visibility <= 1:
            raise ValueError("visibility must lie in [0, 1]")
        if not isinstance(self.transmission, SpectralCurve):
            raise ValueError("SHS requires a filter with finite spectral support")
        require_spectral_fraction(self.transmission, "SHS filter transmission")
        require_spectral_fraction(self.internal_transmission, "internal transmission")
        fields = tuple(self.row_fields)
        _validate_row_fields(fields)
        plus, minus = self.plus_region, self.minus_region
        if plus._shape_rc[0] != len(fields):
            raise ValueError("SHS port rows must match the configured sky row fields")
        if minus is not None:
            if plus._shape_rc != minus._shape_rc:
                raise ValueError("complementary SHS port regions must have the same shape")
            if _overlap(
                (*plus.row_bounds, *plus.column_bounds), (*minus.row_bounds, *minus.column_bounds)
            ):
                raise ValueError("SHS port regions must not overlap")
        object.__setattr__(self, "row_fields", fields)

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Require one physical detector containing all configured port regions.

        Raises:
            ValueError: There is more than one detector or a region exceeds its bounds.
        """
        if len(fpa.placements) != 1:
            raise ValueError("the SHS focal plane must contain exactly one detector")
        rows, cols = fpa.placement().detector.shape_rc
        for region in (self.plus_region, self.minus_region):
            if region is not None and (
                region.row_bounds[1] > rows or region.column_bounds[1] > cols
            ):
                raise ValueError("SHS port region is outside the detector")

    def port_at(self, pixel_rc: tuple[int, int]) -> Literal["+", "-"] | None:
        """Identify the output role from zero-based native detector `(row, column)` indices.

        Returns:
            The port sign, or None outside the configured port regions.
        Raises:
            TypeError: A pixel index is not integral.
        """
        row, col = map(index, pixel_rc)
        output = self._output_at((row, col))
        return None if output is None else output[0]

    def fringe_pixel(
        self, placement: DetectorPlacement, pixel_rc: tuple[int, int]
    ) -> tuple[float, float]:
        """Describe the fringe sample at native `pixel_rc` on the camera's detector placement.

        Returns:
            Signed centre relative to the port centre and positive active width, both in
            grating-plane metres and independent of the line of sight.
        Raises:
            TypeError: A pixel index is not integral.
            ValueError: The pixel is invalid or outside the port regions.
        """
        detector = placement.detector
        pixel = detector.validate_pixel(pixel_rc)
        output = self._output_at(pixel)
        if output is None:
            raise ValueError("pixel is not assigned to an SHS port")
        return self._fringe_pixel(detector, output[1], pixel[1])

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
        """Evaluate absolute delivery averaged over the active fringe width.

        Inputs follow `OpticalInstrument.transmittance`. The column within the port
        determines phase, and the row within the port determines angular admission.

        Returns:
            Float64 photon fractions (ray, wavelength), without pupil projection or QE.
            Pixels outside the port regions give zero.
        Raises:
            ValueError: Samples or the computed fringe phase cannot be represented.
        """
        validate_coordinates(epoch, directions_i, times_s, wavelength_nm)
        if times_s.ndim != 1 or directions_i.shape != (times_s.size, 3):
            raise ValueError("expected paired directions (N, 3) and times (N,)")
        dtype = np.dtype(working_dtype)
        require_float_dtype(dtype)
        detector = placement.detector
        row, col = detector.validate_pixel(pixel_rc)
        output = self._output_at((row, col))
        out = np.zeros((times_s.size, wavelength_nm.size), dtype=np.float64)
        if output is None or self.internal_transmission == 0:
            return out
        port, region = output
        rays = _field_admission(self.row_fields[row - region.row_bounds[0]], directions_i)
        spectral = covered_wavelengths(
            wavelength_nm, tuple(c.coverage for c in self._curves(entrance))
        )
        waves = wavelength_nm[spectral]
        if rays.any() and waves.size:
            x, width = self._fringe_pixel(detector, region, col)
            frequency = (
                4
                * tan(self.littrow_angle_rad)
                * (1e9 / waves.astype(np.float64) - self.littrow_wavenumber_m_inv)
            )
            with np.errstate(over="ignore", invalid="ignore"):
                modulation = np.cos(2 * pi * frequency * x) * np.sinc(frequency * width)
            if not np.isfinite(modulation).all():
                raise ValueError("SHS fringe phase must be finite")
            sign = 1 if port == "+" else -1
            dx, dy = detector.pitch_xy_m
            wx, wy = detector.active_size_xy_m
            fraction = (wx / dx) * (wy / dy) / region._shape_rc[1]
            split = 0.5 * (1 + sign * self.visibility * np.clip(modulation, -1, 1))
            throughput = fraction * split
            for value in (entrance.transmission, self.transmission, self.internal_transmission):
                throughput *= np.asarray(spectral_fraction(value, waves), dtype=dtype)
            out[np.ix_(rays, spectral)] = throughput
        return out

    def optical_support(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        exposure: TimeInterval,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        """Declare the row field, finite supported bands and fringe partitions.

        Returns:
            Time-independent support for the addressed pixel during `exposure`.
            Pixels outside the port regions or with constant zero internal transmission give
            empty support. The bands cover the common domain of the transmission tables.
        """
        detector = placement.detector
        row, col = detector.validate_pixel(pixel_rc)
        output = self._output_at((row, col))
        if output is None or self.internal_transmission == 0:
            return PixelOpticalSupport((), ())
        bands = None
        for curve in self._curves(entrance):
            bands = intersect_wavelength_intervals(bands, curve.coverage.intervals)
        if bands == ():
            return PixelOpticalSupport((), ())
        _, region = output
        x, width = self._fringe_pixel(detector, region, col)
        delay = 4 * tan(self.littrow_angle_rad) * (abs(x) + width / 2)

        def knots_at(_ray, _epoch, _time, contributing):
            return fringe_wavelength_partition(delay, contributing, working_dtype)

        return PixelOpticalSupport(
            (self.row_fields[row - region.row_bounds[0]],),
            bands,
            knots_at if self.visibility else None,
        )

    def spectral_calibration(
        self, entrance: EntranceOptics, *, working_dtype: FloatDType[Float]
    ) -> tuple[EntranceOptics, SpatialHeterodyneSpectrometer, tuple[FloatArray[Float], ...]]:
        """Prepare transmission tables at the integrator's wavelength precision.

        Returns:
            Prepared entrance, SHS model and ordered knot arrays from their curves.
        """
        dtype = np.dtype(working_dtype)
        transmission = working_curve(self.transmission, dtype)
        internal, internal_knots = working_spectral_fraction(self.internal_transmission, dtype)
        shs = (
            self
            if transmission is self.transmission and internal is self.internal_transmission
            else replace(self, transmission=transmission, internal_transmission=internal)
        )
        objective, objective_knots = working_spectral_fraction(entrance.transmission, dtype)
        if objective is not entrance.transmission:
            entrance = replace(entrance, transmission=objective)
        return entrance, shs, objective_knots + (transmission.wavelength_nm,) + internal_knots

    def _output_at(
        self, pixel_rc: tuple[int, int]
    ) -> tuple[Literal["+", "-"], SHSPortRegion] | None:
        if self.plus_region._contains(pixel_rc):
            return "+", self.plus_region
        if (minus := self.minus_region) is not None and minus._contains(pixel_rc):
            return "-", minus
        return None

    def _fringe_pixel(
        self, detector: Detector, region: SHSPortRegion, col: int
    ) -> tuple[float, float]:
        dx = detector.pitch_xy_m[0]
        c0, c1 = region.column_bounds
        x = (col - c0 - (c1 - c0 - 1) / 2) * dx / self.magnification
        return x, detector.active_size_xy_m[0] / abs(self.magnification)

    def _curves(self, entrance: EntranceOptics) -> tuple[SpectralCurve[Float], ...]:
        return tuple(
            value
            for value in (entrance.transmission, self.transmission, self.internal_transmission)
            if isinstance(value, SpectralCurve)
        )


def _validate_row_fields(fields: tuple[FieldWindow, ...]) -> None:
    if not fields or any(f.spread_xy_m != (0, 0) for f in fields):
        raise ValueError("SHS requires one or more hard row fields without optical spread")
    bounds = tuple(_slope_bounds(f) for f in fields)
    for window in bounds:
        x0, x1, y0, y1 = window
        if not (x0 < x1 and y0 < y1 and all(map(isfinite, window))):
            raise ValueError("SHS field window bounds must be finite and strictly increasing")
    if any(_overlap(a, b) for a, b in combinations(bounds, 2)):
        raise ValueError("SHS row fields must not overlap with positive angular area")


def _slope_bounds(window: FieldWindow) -> tuple[float, float, float, float]:
    x, y, d = window_axes(window, np.dtype(np.float64))
    distance = float(d)
    return (
        float(x[0]) / distance,
        float(x[1]) / distance,
        float(y[0]) / distance,
        float(y[1]) / distance,
    )


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1]) and max(a[2], b[2]) < min(a[3], b[3])


def _field_admission(
    window: FieldWindow, rays: FloatArray[Float]
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    xmin, xmax, ymin, ymax = _slope_bounds(window)
    x, y, z = rays.T
    return (z > 0) & (x >= xmin * z) & (x < xmax * z) & (y >= ymin * z) & (y < ymax * z)
