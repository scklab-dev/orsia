"""Describe the spectral sensitivity and geometry of physical camera components."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from math import floor, isfinite
from operator import index
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoverage
from orsia_foundations.precision import Float, FloatArray, require_float_dtype

from .projection import forward_slopes, slopes_to_focal_plane


@dataclass(frozen=True, slots=True)
class EntranceOptics:
    """Describe the objective for a planar-pupil, central-projection camera.

    Attributes:
        focal_length_m: Effective focal length in metres, positive.
        pupil_area_m2: Entrance pupil area at normal incidence in m², positive.
        transmission: Absolute objective transmission, either a curve or an explicit constant.
    """

    focal_length_m: float
    pupil_area_m2: float
    transmission: SpectralCurve[Float] | float

    def __post_init__(self) -> None:
        """Validate objective geometry and throughput.

        Raises:
            ValueError: The geometry or transmission is outside its physical range.
        """
        if not all(isfinite(v) and v > 0 for v in (self.focal_length_m, self.pupil_area_m2)):
            raise ValueError(
                "objective focal length and entrance pupil area must be finite and positive"
            )
        require_spectral_fraction(self.transmission, "objective transmission")

    def focal_xy(
        self, directions_i: FloatArray[Float]
    ) -> tuple[NDArray[np.bool_], FloatArray[np.float64]]:
        """Project directions onto the ideal focal plane without detector clipping.

        Args:
            directions_i: Float32 or float64 (N, 3) directions in optical (x, y, z) order,
                with +z towards the scene. Unit normalization is optional.

        Returns:
            A boolean (N,) validity mask and a float64 (N, 2) array of (x, y) positions in metres
            relative to the optical axis, along the optical x and y axes. A row is valid if the
            direction is finite, z is positive and the projection is finite.
            Invalid rows contain NaN.

        Raises:
            ValueError: The directions have an unsupported dtype or a shape other than (N, 3).
        """
        if directions_i.ndim != 2 or directions_i.shape[1] != 3:
            raise ValueError("directions_i must have shape (N, 3)")
        require_float_dtype(directions_i.dtype)
        front, slopes = forward_slopes(directions_i.astype(np.float64, copy=False))
        with np.errstate(over="ignore", under="ignore"):
            xy = slopes_to_focal_plane(slopes, self.focal_length_m)
        valid = front & np.isfinite(xy).all(axis=1)
        xy[~valid] = np.nan
        return valid, xy


@dataclass(frozen=True, slots=True, init=False)
class Detector:
    """Describe one detector's layout, active-area conversion and charge characteristics.

    Attributes:
        detector_id: Identity of the physical detector.
        shape_rc: Positive numbers of rows and columns.
        pitch_xy_m: Centre-to-centre pitch in metres, along increasing column and row.
        active_size_xy_m: Collecting widths in metres, no greater than the corresponding pitch.
            When omitted at construction, the collecting widths equal the pitch.
        quantum_efficiency: Electrons per photon incident on the active rectangle,
            as an absolute spectral curve or an explicit constant approximation. A nominal
            full-pixel QE that includes fill-factor loss is a different quantity.
        full_well_electrons: Finite positive charge capacity per pixel, uniform across the
            detector. None leaves it unspecified for optical-only use.
        dark_current_electrons_per_s: Finite nonnegative nominal dark rate per pixel at the
            characterised operating condition. Defaults to zero.
    """

    detector_id: str
    shape_rc: tuple[int, int]
    pitch_xy_m: tuple[float, float]
    quantum_efficiency: SpectralCurve[Float] | float
    active_size_xy_m: tuple[float, float]
    full_well_electrons: float | None
    dark_current_electrons_per_s: float

    def __init__(
        self,
        detector_id: str,
        shape_rc: tuple[int, int],
        pitch_xy_m: tuple[float, float],
        quantum_efficiency: SpectralCurve[Float] | float,
        *,
        active_size_xy_m: tuple[float, float] | None = None,
        full_well_electrons: float | None = None,
        dark_current_electrons_per_s: float = 0.0,
    ) -> None:
        """Set the detector layout and active-area photon conversion.

        Args:
            detector_id: Nonempty identity of the physical detector.
            shape_rc: Positive numbers of rows and columns.
            pitch_xy_m: Centre-to-centre pitch in x and y in metres.
            quantum_efficiency: Absolute conversion in electrons per photon on the active area.
            active_size_xy_m: Collecting widths in x and y in metres. None uses the pitch.
            full_well_electrons: Nominal pixel charge capacity in electrons, or None.
            dark_current_electrons_per_s: Nominal dark charge rate per pixel, or zero by default.

        Raises:
            TypeError: A detector dimension is not integral.
            ValueError: Invalid identity, geometry, quantum efficiency or charge characteristic.
        """
        shape = tuple(map(index, shape_rc))
        dx, dy = map(float, pitch_xy_m)
        wx, wy = (dx, dy) if active_size_xy_m is None else tuple(map(float, active_size_xy_m))
        if len(shape) != 2 or not all(0 < n <= 2**63 for n in shape) or not detector_id:
            raise ValueError(
                "detector requires a detector identity and a positive row/column shape"
            )
        if not (0 < wx <= dx < np.inf and 0 < wy <= dy < np.inf):
            raise ValueError(
                "detector widths and pitches must be positive and finite, with widths <= pitch"
            )
        require_spectral_fraction(quantum_efficiency, "active-area quantum efficiency")
        if full_well_electrons is not None:
            _validate_full_well(full_well_electrons)
        _validate_dark_current(dark_current_electrons_per_s)
        object.__setattr__(self, "detector_id", detector_id)
        object.__setattr__(self, "shape_rc", (shape[0], shape[1]))
        object.__setattr__(self, "pitch_xy_m", (dx, dy))
        object.__setattr__(self, "quantum_efficiency", quantum_efficiency)
        object.__setattr__(self, "active_size_xy_m", (wx, wy))
        object.__setattr__(self, "full_well_electrons", full_well_electrons)
        object.__setattr__(self, "dark_current_electrons_per_s", dark_current_electrons_per_s)

    def validate_pixel(self, pixel_rc: tuple[int, int]) -> tuple[int, int]:
        """Check that a physical pixel lies on this detector and has a finite centre.

        Args:
            pixel_rc: Zero-based (row, column) integer indices on this detector.

        Returns:
            The row and column as Python integers.

        Raises:
            TypeError: An index is not integral.
            ValueError: The pixel is outside the detector or its centre is nonfinite.
        """
        row, col = map(index, pixel_rc)
        rows, cols = self.shape_rc
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError("physical pixel is outside the detector")
        dx, dy = self.pitch_xy_m
        if not (isfinite(col * dx) and isfinite(row * dy)):
            raise ValueError("active pixel position must be finite")
        return row, col


@dataclass(frozen=True, slots=True, order=True)
class PixelAddress:
    """Identify a physical pixel within one camera's FPA.

    `detector_id` is nonempty. `row` and `col` are zero-based indices in the
    named detector's local grid and fit in signed int64.
    """

    detector_id: str
    row: int
    col: int

    def __post_init__(self) -> None:
        row, col = index(self.row), index(self.col)
        if not self.detector_id or not (0 <= row < 2**63 and 0 <= col < 2**63):
            raise ValueError("a pixel needs a detector ID and nonnegative int64 indices")
        object.__setattr__(self, "row", row)
        object.__setattr__(self, "col", col)

    @property
    def rc(self) -> tuple[int, int]:
        """Return the indices local to the addressed detector."""
        return self.row, self.col


@dataclass(frozen=True, slots=True)
class DetectorPlacement:
    """Place a detector at `origin_xy_m`, the centre of pixel (0, 0) in focal-plane metres.

    The detector's increasing column and row axes align with common +x and +y.
    The frame origin is the ideal optical-axis image for central-projection imagers.
    `adc_max_dn` is the inclusive maximum code of the installed readout channel, from
    1 to 2**32 - 1. The minimum is 0. None leaves the ADC unspecified for optical-only use.
    """

    detector: Detector
    origin_xy_m: tuple[float, float]
    adc_max_dn: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        x, y = map(float, self.origin_xy_m)
        object.__setattr__(self, "origin_xy_m", (x, y))
        x0, y0, x1, y1 = self._bounds_xy_m
        if not all(map(isfinite, (x0, y0, x1, y1))):
            raise ValueError("placed detector bounds must be finite")
        if not (x0 < x1 and y0 < y1):
            raise ValueError("placed detector bounds cannot be resolved")
        if self.adc_max_dn is not None:
            object.__setattr__(self, "adc_max_dn", _adc_maximum(self.adc_max_dn))

    @property
    def optical_axis_rc(self) -> tuple[float, float]:
        """Return the continuous local indices corresponding to common (0, 0)."""
        x, y = self.origin_xy_m
        dx, dy = self.detector.pitch_xy_m
        return -y / dy, -x / dx

    @property
    def _bounds_xy_m(self) -> tuple[float, float, float, float]:
        x, y = self.origin_xy_m
        rows, cols = self.detector.shape_rc
        dx, dy = self.detector.pitch_xy_m
        return x - dx / 2, y - dy / 2, x + (cols - 0.5) * dx, y + (rows - 0.5) * dy

    def active_bounds_m(
        self, pixel_rc: tuple[int, int]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return lower and upper (x, y) corners of a local pixel's active area in metres.

        Args:
            pixel_rc: Local zero-based row and column.

        Returns:
            Lower and upper (x, y) corners in metres.

        Raises:
            TypeError: A coordinate is not integral.
            ValueError: A coordinate is outside the grid or the bounds cannot be resolved.
        """
        row, col = self.detector.validate_pixel(pixel_rc)
        (x0, x1), (y0, y1) = (
            _active_edges(i, origin, pitch, width)
            for i, origin, pitch, width in zip(
                (col, row),
                self.origin_xy_m,
                self.detector.pitch_xy_m,
                self.detector.active_size_xy_m,
                strict=True,
            )
        )
        if not (x0 < x1 and y0 < y1):
            raise ValueError("active pixel bounds cannot be resolved in float64")
        return (x0, y0), (x1, y1)


@dataclass(frozen=True, slots=True)
class FocalPlaneArray:
    """One or more axis-aligned detector placements in a common metre frame.

    `placements` is an immutable snapshot in caller order. Detector IDs must be
    unique and nominal pixel grids must not overlap. There is no global pixel grid.
    """

    placements: tuple[DetectorPlacement, ...]
    _by_id: Mapping[str, DetectorPlacement] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        placements = tuple(self.placements)
        by_id = {p.detector.detector_id: p for p in placements}
        if not placements or len(by_id) != len(placements):
            raise ValueError("an FPA requires at least one placement and unique detector IDs")
        for a, b in combinations(placements, 2):
            ax0, ay0, ax1, ay1 = a._bounds_xy_m
            bx0, by0, bx1, by1 = b._bounds_xy_m
            if max(ax0, bx0) < min(ax1, bx1) and max(ay0, by0) < min(ay1, by1):
                raise ValueError("detector grids in an FPA must not overlap")
        object.__setattr__(self, "placements", placements)
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))

    @classmethod
    def single(
        cls,
        detector: Detector,
        *,
        optical_axis_rc: tuple[float, float] | None = None,
        adc_max_dn: int | None = None,
    ) -> FocalPlaneArray:
        """Place one detector, with the optical axis at the specified local indices.

        Args:
            detector: Detector to place.
            optical_axis_rc: Continuous local indices for (0, 0) metres. The default
                is halfway between the outer pixel centres.
            adc_max_dn: Inclusive maximum ADC code of the installed channel, or None.

        Returns:
            The single-detector FPA.
        """
        rows, cols = detector.shape_rc
        row, col = ((rows - 1) / 2, (cols - 1) / 2) if optical_axis_rc is None else optical_axis_rc
        dx, dy = detector.pitch_xy_m
        return cls((DetectorPlacement(detector, (-col * dx, -row * dy), adc_max_dn=adc_max_dn),))

    def placement(self, detector_id: str | None = None) -> DetectorPlacement:
        """Return a named placement, or the sole placement when the ID is omitted.

        Returns:
            The requested detector placement.

        Raises:
            ValueError: Unknown detector or ambiguous omitted ID.
        """
        if detector_id is None:
            if len(self.placements) != 1:
                raise ValueError("detector_id is required for an FPA with multiple detectors")
            return self.placements[0]
        placement = self._by_id.get(detector_id)
        if placement is None:
            raise ValueError(f"unknown detector_id {detector_id!r} in camera FPA")
        return placement

    def pixel_at_xy(self, xy_m: tuple[float, float]) -> PixelAddress | None:
        """Find the active physical pixel at a finite focal-plane (x, y) position in metres.

        At full fill use lower-inclusive, upper-exclusive edges. Gapped active rectangles
        have closed edges.

        Returns:
            The physical pixel address, or None for inactive area, including detector gaps.

        Raises:
            ValueError: A coordinate is nonfinite.
        """
        x, y = xy_m
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("focal-plane position must be finite")
        for placement in self.placements:
            x0, y0, x1, y1 = placement._bounds_xy_m
            if not (x0 <= x < x1 and y0 <= y < y1):
                continue
            detector = placement.detector
            rows, cols = detector.shape_rc
            col, row = (
                _active_index(coordinate, origin, pitch, width, count)
                for coordinate, origin, pitch, width, count in zip(
                    (x, y),
                    placement.origin_xy_m,
                    detector.pitch_xy_m,
                    detector.active_size_xy_m,
                    (cols, rows),
                    strict=True,
                )
            )
            if row is not None and col is not None:
                return PixelAddress(detector.detector_id, row, col)
        return None


def _active_edges(i: int, origin: float, pitch: float, width: float) -> tuple[float, float]:
    if width == pitch:
        return origin + (i - 0.5) * pitch, origin + (i + 0.5) * pitch
    centre = origin + i * pitch
    return centre - width / 2, centre + width / 2


def _active_index(
    coordinate: float, origin: float, pitch: float, width: float, count: int
) -> int | None:
    candidate = floor((coordinate - origin) / pitch + 0.5)
    # Verify against physical edges, including rounding at native cell boundaries.
    for i in range(max(0, candidate - 1), min(count, candidate + 2)):
        low, high = _active_edges(i, origin, pitch, width)
        if low <= coordinate < high or (width < pitch and low < high == coordinate):
            return i
    return None


def spectral_fraction[P: Float](
    value: SpectralCurve[Float] | float, wavelengths: FloatArray[P]
) -> float | FloatArray[P]:
    """Evaluate a spectral fraction at the requested wavelengths.

    Args:
        value: The spectral curve or a validated constant.
        wavelengths: (K,) vacuum wavelengths in nm within the curve's support.

    Returns:
        The constant or fresh (K,) interpolated values in the wavelength dtype.
    """
    return value.evaluate(wavelengths) if isinstance(value, SpectralCurve) else value


def validate_spectral_law(
    coverage: SpectralCoverage | None, knots_nm: tuple[float, ...] | None
) -> tuple[float, ...] | None:
    """Require declared coverage and snapshot optional vacuum-nm slope breaks.

    Args:
        coverage: Declared spectral support for the external law.
        knots_nm: Slope breaks in vacuum nm, or None for pointwise evaluation only.

    Returns:
        The immutable, validated knots or None.

    Raises:
        ValueError: Coverage is undeclared or the knots are not finite, positive and increasing.
    """
    if coverage is None or coverage.intervals is None:
        raise ValueError("an optical law requires declared spectral coverage intervals")
    if knots_nm is None:
        return None
    knots = tuple(map(float, knots_nm))
    if not all(isfinite(knot) and knot > 0 for knot in knots) or any(
        left >= right for left, right in pairwise(knots)
    ):
        raise ValueError("chromatic_knots_nm must be finite, positive and increasing")
    return knots


def _validate_full_well(full_well_electrons: float) -> None:
    if not isfinite(full_well_electrons) or full_well_electrons <= 0:
        raise ValueError("full_well_electrons must be finite and positive")


def _validate_dark_current(dark_current_electrons_per_s: float) -> None:
    if not isfinite(dark_current_electrons_per_s) or dark_current_electrons_per_s < 0:
        raise ValueError("dark_current_electrons_per_s must be finite and nonnegative")


def _adc_maximum(maximum_dn: int) -> int:
    if isinstance(maximum_dn, (bool, np.bool_)):
        raise TypeError("adc_max_dn must be an integer ADC code")
    maximum_dn = index(maximum_dn)
    if not 1 <= maximum_dn <= np.iinfo(np.uint32).max:
        raise ValueError("adc_max_dn must be in [1, 2**32 - 1]")
    return maximum_dn


def require_spectral_fraction(value: SpectralCurve[Float] | float, name: str) -> None:
    """Check the physical range of a scalar or tabulated spectral fraction.

    Raises:
        ValueError: A fraction is outside [0, 1], with the supplied component name.
    """
    valid = (
        ((value.values >= 0) & (value.values <= 1)).all()
        if isinstance(value, SpectralCurve)
        else 0 <= value <= 1
    )
    if not valid:
        raise ValueError(f"{name} must contain only finite fractions in [0, 1]")
