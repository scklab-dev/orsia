"""Route interferometric images to disjoint regions of one native detector."""

from dataclasses import dataclass, replace
from itertools import combinations
from math import fsum, isfinite
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import require_float_dtype

from ..components import FocalPlaneArray
from .optical_instrument import (
    OpticalOutputPorts,
    PixelOpticalSupport,
    SpectralCalibration,
    validate_coordinates,
    working_curve,
)

if TYPE_CHECKING:
    from datetime import datetime
    from typing import Self

    from orsia_foundations.precision import Float, FloatArray, FloatDType
    from orsia_foundations.time import TimeInterval

    from ..components import DetectorPlacement, EntranceOptics
    from .optical_instrument import OpticalInstrument


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InterferometerChannel:
    """One optical branch with a calibrated image region and share of the entrance flux.

    Attributes:
        instrument: Passive optical model for this branch. It receives the common entrance
            prescription, the channel's detector placement and the unchanged native pixel indices.
            A branch may have several internal outputs that share the same input flux.
        row_bounds: Native row interval, inclusive start and exclusive stop.
        column_bounds: Native column interval, inclusive start and exclusive stop.
        pupil_fraction: Wavelength-, field- and time-independent fraction of the incoming
            flux allocated to this branch, in (0, 1].
        optical_axis_rc: Optional continuous native (row, column) image of the common optical
            axis. This overrides the detector placement for models that use it. Models with
            their own port geometry keep that geometry.

    Raises:
        TypeError: A region edge is not integral.
        ValueError: A region, flux fraction or optical axis is invalid.
    """

    instrument: OpticalInstrument
    row_bounds: tuple[int, int]
    column_bounds: tuple[int, int]
    pupil_fraction: float
    optical_axis_rc: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name, bounds in (
            ("row_bounds", self.row_bounds),
            ("column_bounds", self.column_bounds),
        ):
            lo, hi = map(index, bounds)
            if not 0 <= lo < hi:
                raise ValueError("channel bounds must define a nonempty native region")
            object.__setattr__(self, name, (lo, hi))
        if not 0 < self.pupil_fraction <= 1:
            raise ValueError("channel pupil_fraction must lie in (0, 1]")
        if self.optical_axis_rc is not None:
            row, col = self.optical_axis_rc
            if not (isfinite(row) and isfinite(col)):
                raise ValueError("channel optical axis coordinates must be finite")
            object.__setattr__(self, "optical_axis_rc", (row, col))

    def _placement(self, placement: DetectorPlacement) -> DetectorPlacement:
        if self.optical_axis_rc is None:
            return placement
        row, col = self.optical_axis_rc
        dx, dy = placement.detector.pitch_xy_m
        return replace(placement, origin_xy_m=(-col * dx, -row * dy))

    def _contains(self, pixel_rc: tuple[int, int]) -> bool:
        r, c = pixel_rc
        return self.row_bounds[0] <= r < self.row_bounds[1] and (
            self.column_bounds[0] <= c < self.column_bounds[1]
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PartiallySampledInterferometer:
    """Compose interferometric channels on one detector.

    One channel can change modulation over time. Multiple channels can form simultaneous
    images of the same field with different modulation. The native schedule selects pixels
    and exposure times separately. Each pixel belongs to at most one channel. Photons outside
    that channel's region are lost, as is any unallocated entrance flux.

    Attributes:
        channels: Nonempty tuple of channels, retained as an immutable snapshot. The regions
            must be disjoint, and the sum of their pupil fractions must not exceed one.

    Raises:
        ValueError: The channels are empty, overlap, or exceed the available entrance flux.
    """

    channels: tuple[InterferometerChannel, ...]

    def __post_init__(self) -> None:
        channels = tuple(self.channels)
        if not channels or fsum(c.pupil_fraction for c in channels) > 1:
            raise ValueError("PSI requires channels with a total pupil fraction at most one")
        for a, b in combinations(channels, 2):
            if _overlap(a.row_bounds, b.row_bounds) and _overlap(a.column_bounds, b.column_bounds):
                raise ValueError("PSI channel regions must not overlap")
        object.__setattr__(self, "channels", channels)

    def validate_attachment(self, entrance: EntranceOptics, fpa: FocalPlaneArray) -> None:
        """Validate the single detector, the channel regions and each branch attachment.

        Raises:
            ValueError: The layout or a branch's optical attachment is invalid.
        """
        if len(fpa.placements) != 1:
            raise ValueError("PSI requires exactly one detector")
        placement = fpa.placement()
        rows, cols = placement.detector.shape_rc
        for channel in self.channels:
            if channel.row_bounds[1] > rows or channel.column_bounds[1] > cols:
                raise ValueError("PSI channel region is outside the detector")
            mounted = (
                fpa
                if channel.optical_axis_rc is None
                else FocalPlaneArray((channel._placement(placement),))
            )
            channel.instrument.validate_attachment(entrance, mounted)

    def port_at(self, pixel_rc: tuple[int, int]) -> str | None:
        """Look up the optical output at a native (row, column) pixel.

        Returns:
            The branch's output label, or None when the pixel has no labelled port.
        """
        channel = self._channel_at(pixel_rc)
        if channel is not None and isinstance(channel.instrument, OpticalOutputPorts):
            return channel.instrument.port_at(pixel_rc)
        return None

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
        """Return absolute photon fractions before QE, with inputs as in OpticalInstrument.

        Returns:
            Fresh float64 (N, K) fractions from the routed branch scaled by its pupil fraction.
            Unassigned pixels give zero.

        Raises:
            ValueError: The pixel, coordinates, or working dtype are invalid.
            Exceptions from the branch optical model propagate.
        """
        pixel_rc = placement.detector.validate_pixel(pixel_rc)
        channel = self._channel_at(pixel_rc)
        if channel is None:
            if times_s.ndim != 1 or directions_i.shape != (times_s.size, 3):
                raise ValueError("expected paired directions (N, 3) and times (N,)")
            validate_coordinates(epoch, directions_i, times_s, wavelength_nm)
            require_float_dtype(np.dtype(working_dtype))
            return np.zeros((times_s.size, wavelength_nm.size), dtype=np.float64)
        return channel.pupil_fraction * channel.instrument.transmittance(
            entrance,
            channel._placement(placement),
            pixel_rc,
            directions_i,
            times_s,
            wavelength_nm,
            epoch=epoch,
            working_dtype=working_dtype,
        )

    def optical_support(
        self,
        entrance: EntranceOptics,
        placement: DetectorPlacement,
        pixel_rc: tuple[int, int],
        *,
        exposure: TimeInterval,
        working_dtype: FloatDType[Float],
    ) -> PixelOpticalSupport:
        """Return the routed branch's optical support for the requested exposure.

        Inputs follow OpticalInstrument. Exceptions from the branch optical model propagate.

        Returns:
            The branch's angular and spectral support with its integration knots, or empty
            support for an unassigned pixel.
        """
        pixel_rc = placement.detector.validate_pixel(pixel_rc)
        channel = self._channel_at(pixel_rc)
        if channel is None:
            return PixelOpticalSupport((), ())
        return channel.instrument.optical_support(
            entrance,
            channel._placement(placement),
            pixel_rc,
            exposure=exposure,
            working_dtype=working_dtype,
        )

    def spectral_calibration(
        self, entrance: EntranceOptics, *, working_dtype: FloatDType[Float]
    ) -> tuple[EntranceOptics, Self, tuple[FloatArray[Float], ...]]:
        """Prepare the common objective and each branch's optical tables without mutation.

        Returns:
            The prepared entrance and instrument, and vacuum-nm knot arrays excluding QE.

        Raises:
            ValueError: The tables cannot be represented, or a branch requires incompatible
                changes to the common entrance optics.
        """
        dtype = np.dtype(working_dtype)
        knots: list[FloatArray[Float]] = []
        objective = entrance.transmission
        if isinstance(objective, SpectralCurve):
            prepared = working_curve(objective, dtype)
            if prepared is not objective:
                entrance = replace(entrance, transmission=prepared)
            knots.append(prepared.wavelength_nm)
        channels = []
        for channel in self.channels:
            model = channel.instrument
            if isinstance(model, SpectralCalibration):
                common, model, branch_knots = model.spectral_calibration(
                    entrance, working_dtype=dtype
                )
                if common != entrance:
                    raise ValueError("PSI branches must share the prepared entrance optics")
                knots.extend(branch_knots)
                if model is not channel.instrument:
                    channel = replace(channel, instrument=model)
            channels.append(channel)
        instrument = (
            self if tuple(channels) == self.channels else replace(self, channels=tuple(channels))
        )
        return entrance, instrument, tuple(knots)

    def _channel_at(self, pixel_rc: tuple[int, int]) -> InterferometerChannel | None:
        return next((channel for channel in self.channels if channel._contains(pixel_rc)), None)


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])
