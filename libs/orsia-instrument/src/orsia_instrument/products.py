"""Represent decoded telemetry, corrected samples and scene-based radiances."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.indexing import checked_positions
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.radiometry import PredictionStatus

from .acquisition.reads import MeasurementStatus

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector, MaskVector, UInt8Vector
    from orsia_foundations.indexing import Positions
    from orsia_foundations.measurement import MeasurementResponse
    from orsia_foundations.radiometry import PupilRadiance
    from orsia_geometry.footprints import PixelFootprints
    from orsia_geometry.remap.grids.affine import RasterGrid
    from orsia_geometry.sights import GroundLocations

    from .acquisition.reads import DetectorReads
    from .acquisition.scheduling import ReadSchedule
    from .errors import JointErrors
    from .simulation.prediction import Acquisition


@dataclass(frozen=True, slots=True)
class Channel:
    """Physical optical address on a dated detector sample.

    Attributes:
        band: Filter or optical channel identifier.
        field: Envelope (u0,u1,v0,v1) in optical ray slopes, or no support.
        fields: Individual angular rectangles in the same order of coordinates.
        time_knots_s: Integration breaks in elapsed SI seconds.
        port: Physical fringe sign, independent of telemetry order.
        opd_m: Signed path at the central ray in metres, if applicable.
        phase_rad: Phase offset in radians for the ordered arms.
        fringe_m: SHS centre and width in the grating plane in metres.
        slit_m: Along-slit coordinate in metres.
        wavelength_nm: Vacuum wavelength at the slit centre in nm.
        filter_m: LVF coordinate in metres.
        incidence_rad: Etalon centre-ray angle in radians.
    """

    band: str
    field: tuple[float, float, float, float] | None
    port: str | None = None
    opd_m: float | None = None
    phase_rad: float = 0.0
    fringe_m: tuple[float, float] | None = None
    slit_m: float | None = None
    wavelength_nm: float | None = None
    filter_m: float | None = None
    incidence_rad: float | None = None
    fields: tuple[tuple[float, float, float, float], ...] = ()
    time_knots_s: tuple[float, ...] = ()

    @property
    def direction(self) -> tuple[float, float, float] | None:
        """Unit vector in the instrument frame, or None for unknown geometry."""
        if self.field is None:
            return None
        a, b, c, d = self.field
        x, y = (a + b) / 2, (c + d) / 2
        r = (x * x + y * y + 1) ** 0.5
        return x / r, y / r, 1 / r


@dataclass(frozen=True, slots=True, eq=False)
class L0:
    """Decoded telemetry including placeholders for missing scheduled reads.

    Attributes:
        reads: DN, flags and decoded counter, address and timing axes.
        configuration: Flight layout and operating mode identifier.
        states: Actual band, port and OPD per read. None marks unknown state.
        through_s: Acquisition watermark in seconds from the read epoch.
        sums: Onboard sums as groups of read IDs with the first carrying the DN.
        scale: DN per transmitted count for those sums.
    """

    reads: DetectorReads
    configuration: str
    states: tuple[tuple[str, str | None, float | None] | None, ...]
    through_s: float
    sums: tuple[tuple[int, ...], ...] = ()
    scale: float = 1.0

    def __post_init__(self):
        if len(self.states) != self.reads.dn.size or not np.isfinite(self.through_s):
            raise ValueError("telemetry needs states on the read axis and a finite watermark")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("invalid onboard DN scale")


@dataclass(frozen=True, slots=True)
class Sample:
    """One corrected charge or equivalent photocurrent.

    Attributes:
        channel: Reconstructed instrument geometry and optical state.
        signal: Electrons or electrons/s, NaN if unavailable.
        status: Cause of unavailability.
        role: Scene, dark or calibration reference.
        indices: Contributing positions on the physical integration axis.
        divisor: Relative sensitivity times exposure in seconds, or 1 for charge.
    """

    channel: Channel
    signal: float
    status: MeasurementStatus
    role: str
    indices: tuple[int, ...]
    divisor: float

    @property
    def valid(self) -> bool:
        """Availability independently of other samples."""
        return self.status == MeasurementStatus.VALID


@dataclass(frozen=True, slots=True, eq=False)
class L1A:
    """Restartable signal and support without DN or simulated navigation.

    Attributes:
        configuration: Mode and flight configuration.
        timing: UTC epoch, pixels, counters, reset cycles and optical windows.
        through_s: Last processed elapsed time in seconds.
        samples: Corrected increments in detector order, including losses.
        unit: Common signal unit.
        errors: Joint signal and coordinate errors in sample order.
    """

    configuration: str
    timing: ReadSchedule
    through_s: float
    samples: tuple[Sample, ...]
    unit: str
    errors: JointErrors


@dataclass(frozen=True, slots=True)
class RadianceComponent:
    """A required component, including its place when missing.

    Attributes:
        label: Component name within the measurement.
        value: Radiance in product units, or NaN.
        status: Availability of this component.
        coverage: Fraction of target covered by admitted footprints if requested.
        wavenumber_m_inv: Reconstructed spectral coordinate in inverse metres.
    """

    label: str
    value: float
    status: MeasurementStatus
    coverage: float | None = None
    wavenumber_m_inv: float | None = None

    @property
    def valid(self) -> bool:
        """Whether the component can be used on its stated support."""
        return self.status == MeasurementStatus.VALID


@dataclass(frozen=True, slots=True)
class Measurement:
    """Required components of one element and acquisition cycle.

    Attributes:
        element: Scene index or optical field within this mode.
        cycle: Start time in elapsed seconds.
        components: Ordered radiances with local status.
        cycle_closed: Whether the acquisition watermark reached the planned end.
        common_coverage: Fraction covered in all required bands if requested.
        coverage_ok: Whether the common coverage satisfies the mode.
    """

    element: tuple[float, ...]
    cycle: float
    components: tuple[RadianceComponent, ...]
    cycle_closed: bool
    common_coverage: float | None = None
    coverage_ok: bool = True

    @property
    def complete(self) -> bool:
        """Whether all required components and common support are present."""
        return bool(self.components) and self.coverage_ok and all(c.valid for c in self.components)


@dataclass(frozen=True, slots=True, eq=False)
class EffectiveResponse:
    """Coupled optical response independent of lower-level products.

    Attributes:
        acquisition: Calibrated optical transport, timing and reconstructed pose.
        weights: Signed map from cumulative expected electrons to radiances.
        channels: Instrument fields and states in acquisition order.
        centers: Optional ground coordinates on that axis.
        footprints: Optional geometric support on that axis.
        grid: Target swath when required.
        resolution_m_inv: Spectral resolution of a reconstruction in inverse metres.
        unit: Output radiance unit. Keep borrowed configuration fixed during use.
    """

    acquisition: Acquisition
    weights: csr_array
    channels: tuple[Channel, ...]
    centers: GroundLocations | None = None
    footprints: PixelFootprints | None = None
    grid: RasterGrid | None = None
    resolution_m_inv: float | None = None
    unit: str = "W m^-2 sr^-1"

    def __post_init__(self):
        w = self.weights.copy()
        w.sum_duplicates()
        w.eliminate_zeros()
        if w.shape[1] != len(self.channels) or not np.isfinite(w.data).all():
            raise ValueError("invalid response on channel axis")
        for a in (w.data, w.indices, w.indptr):
            a.flags.writeable = False
        object.__setattr__(self, "weights", w)

    @property
    def domain(self) -> MaskVector:
        """Components with a calibrated response."""
        result = np.diff(self.weights.indptr) > 0
        result.flags.writeable = False
        return result

    @property
    def space(self) -> MeasurementSpace:
        """Flattened output radiance space."""
        return MeasurementSpace(("component",), (self.weights.shape[0],), "radiance", self.unit)

    def predict(
        self, field: PupilRadiance, positions: Positions | None = None
    ) -> tuple[Float64Vector, UInt8Vector]:
        """Evaluate `field` at optional component `positions`.

        Returns:
            Float64 predictions and availability codes, NaN outside the domain.
        """
        charge = self.acquisition.charge(field)
        y = self.weights @ np.where(charge.valid, charge.electrons, np.nan)
        y[np.diff(self.weights.indptr) == 0] = np.nan
        status = np.where(
            self.domain,
            np.where(np.isfinite(y), PredictionStatus.VALID, PredictionStatus.UNAVAILABLE),
            PredictionStatus.OUTSIDE_RESPONSE,
        ).astype(np.uint8)
        if positions is not None:
            index = checked_positions(positions, len(y))
            return y[index], status[index]
        return y, status


@dataclass(frozen=True, slots=True, eq=False)
class L1B:
    """Delivered measurements on their effective support.

    Attributes:
        measurements: Cycle and element order; swath cells in row-major order.
        unit: Spectral or integrated radiance unit.
        response: Coupled prediction operator on the flattened component axis.
        errors: Joint errors on the same axis.
    """

    measurements: tuple[Measurement, ...]
    unit: str
    response: MeasurementResponse
    errors: JointErrors

    def __post_init__(self):
        n = sum(len(m.components) for m in self.measurements)
        if (
            self.response.space != MeasurementSpace(("component",), (n,), self.quantity, self.unit)
            or self.errors.bias.size != n
        ):
            raise ValueError("incompatible L1B component axes or units")
        valid = self.status == MeasurementStatus.VALID
        if not np.array_equal(valid, np.isfinite(self.values)) or not np.array_equal(
            valid, self.response.domain
        ):
            raise ValueError("component validity must match radiances and effective response")

    @property
    def quantity(self) -> str:
        """Measured physical quantity."""
        return "radiance"

    @property
    def status(self) -> UInt8Vector:
        """Component status in flattened order."""
        return np.array([c.status for m in self.measurements for c in m.components], dtype=np.uint8)

    @property
    def values(self) -> Float64Vector:
        """Owned flattened radiances with NaN placeholders."""
        return np.array(
            [c.value for m in self.measurements for c in m.components], dtype=np.float64
        )

    @property
    def cube(self) -> np.ndarray[tuple[int, int, int], np.dtype[np.float64]]:
        """Owned (line, cross-track, component) cube for rectangular swath modes.

        Raises:
            ValueError: No swath or variable component count.
        """
        grid = self.response.grid if isinstance(self.response, EffectiveResponse) else None
        if grid is None or len({len(m.components) for m in self.measurements}) != 1:
            raise ValueError("a cube needs a rectangular swath")
        return self.values.reshape(*grid.shape, -1)
