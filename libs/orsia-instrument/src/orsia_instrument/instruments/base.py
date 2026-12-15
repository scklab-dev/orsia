"""Plan, simulate and process a configured instrument through Level 1B."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from orsia_geometry.terrain import Wgs84Terrain

from ..acquisition.planning import plan_scan
from ..acquisition.reads import DetectorReads
from ..acquisition.scheduling import AcquisitionPlan, regular_frames
from ..camera.model import GenericCamera
from ..level1.channels import resolve_channels
from ..level1.correction import _groups, correct
from ..level1.formation import form_product, single
from ..products import L0
from ..simulation.optical_charge import prepare_native_optics
from ..simulation.readout import AcquisitionNoise, digitize
from ..simulation.thermal import ImagerThermalModel, optical_background

_QUIET = AcquisitionNoise()

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from numpy.random import Generator

    from orsia_foundations.arrays import Float64Vector
    from orsia_foundations.pose import PoseTrack
    from orsia_foundations.radiometry import PupilRadiance
    from orsia_foundations.time import TimeInterval
    from orsia_geometry.remap.grids.affine import RasterGrid
    from orsia_geometry.sights import FootprintDiscretization
    from orsia_geometry.terrain import Terrain

    from ..acquisition.read_charge import ScalarLaw
    from ..acquisition.scheduling import ReadSchedule
    from ..camera.components import EntranceOptics, FocalPlaneArray
    from ..errors import JointErrors
    from ..level1.correction import DetectorCalibration, NoiseModel
    from ..optics.model import OpticalInstrument
    from ..products import L1A, L1B
    from ..simulation.thermal import ThermalModel


@dataclass(frozen=True, slots=True)
class Swath:
    """Define common support for one pass.

    Attributes:
        grid: Reference grid with origin, step and orientation in projected metres.
        sampling: Angular and temporal footprint discretization.
        minimum_coverage: Required fraction per component and for the common area.
    """

    grid: RasterGrid
    sampling: FootprintDiscretization
    minimum_coverage: float

    def __post_init__(self):
        if not 0 < self.minimum_coverage <= 1:
            raise ValueError("require coverage in (0,1]")


@dataclass(frozen=True, slots=True)
class Reconstruction:
    """Specify a finite spectral basis for a calibrated linear reconstruction.

    Attributes:
        wavenumbers_m_inv: Increasing vacuum wavenumbers in inverse metres.
        resolution_m_inv: Minimum resolved spacing of the calibrated basis.
        rcond: Minimum relative singular value required for independent channels.
        window: Optional nonnegative weights in interferogram order.
    """

    wavenumbers_m_inv: tuple[float, ...]
    resolution_m_inv: float
    rcond: float
    window: tuple[float, ...] | None = None

    def __post_init__(self):
        axis = np.array(self.wavenumbers_m_inv, dtype=np.float64)
        if (
            axis.size < 2
            or axis[0] <= 0
            or not np.isfinite(axis).all()
            or not 0 < self.resolution_m_inv <= np.min(np.diff(axis))
            or not 0 < self.rcond < 1
        ):
            raise ValueError("invalid spectral basis, resolution or rank threshold")
        if self.window is not None and not all(0 <= w < np.inf for w in self.window):
            raise ValueError("window weights must be finite and nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class SpectralResponses:
    """Independent estimates of the entrance-to-electron response.

    Attributes:
        camera: Estimated optical train. Defaults to the nominal camera.
        scales: Fixed K per band for modulation, in (e-/s)/(W m^-2 sr^-1).
        sensitivity: Optional measured flat-spectrum electrons per unit spectral
            radiance per increment. Unknown calibration disables the component.
        errors: Optional extra L1B errors on the flattened component axis.
        scale_errors: Optional joint errors of the absolute K values in `scales`
            iteration order, propagated to integrated radiances at first order.
    """

    camera: GenericCamera[OpticalInstrument] | None = None
    scales: Mapping[str, float] | None = None
    sensitivity: ScalarLaw | None = None
    errors: Callable[[L1B], JointErrors] | None = None
    scale_errors: JointErrors | None = None

    def __post_init__(self):
        scales = dict(self.scales or {})
        if self.scale_errors is not None and self.scale_errors.bias.size != len(scales):
            raise ValueError("scale error axis must match the calibrated bands")
        object.__setattr__(self, "scales", MappingProxyType(scales))


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class Instrument[T = None](ABC):
    """Produce measurements from a command, with optional physical simulation.

    Attributes:
        entrance: Nominal entrance optics.
        fpa: Detector placements and hardware.
        camera: Nominal camera built from the instrument prescription.
        pixels: Optional native pixels or a selection law by frame number.
        along_track_gap_m: Nadir distance between exposures in metres.
        exposure_s: Fixed integration in seconds instead of a ground-step command.
        period_s: Optional frame period in seconds for fixed integrations.
        sums: Groups of read IDs summed onboard before downlink.
        scale: DN per count for those sums.
        detector_calibration: Estimated detector conversion laws.
        spectral_responses: Estimated spectral and radiometric calibration.
        noise_model: Deterministic L1A noise estimator, unknown if absent.
        thermal_model: Optional simulation background at acquisition temperatures.
            An ImagerThermalModel uses this instrument's camera, including on variants.
        straylight: Optional extra mean photoelectrons per scheduled increment.
        optical_coupling: Optional map of mean photoelectron increments in schedule order.
        configuration: Flight configuration identifier checked on restart.
        time_samples_per_exposure: Quadrature order per open segment.
        surface: Ground model for geolocation, WGS84 by default.
    """

    entrance: EntranceOptics
    fpa: FocalPlaneArray
    camera: GenericCamera[OpticalInstrument] = field(init=False, repr=False)
    swath: Swath | None = field(init=False, default=None)
    reconstruction: Reconstruction | None = field(init=False, default=None)
    modulated: ClassVar[bool] = False
    pixels: tuple[tuple[int, int], ...] | Callable[[int], Iterable[tuple[int, int]]] | None = None
    along_track_gap_m: float = 0
    exposure_s: float | None = None
    period_s: float | None = None
    sums: tuple[tuple[int, ...], ...] = ()
    scale: float = 1
    detector_calibration: DetectorCalibration
    spectral_responses: SpectralResponses = SpectralResponses()
    noise_model: NoiseModel | None = None
    thermal_model: ThermalModel[T] | None = None
    straylight: Callable[[ReadSchedule, PupilRadiance, PoseTrack], Float64Vector] | None = None
    optical_coupling: Callable[[ReadSchedule, Float64Vector], Float64Vector] | None = None
    configuration: str = "default"
    time_samples_per_exposure: int = 1
    surface: Terrain = Wgs84Terrain("ellipsoid")

    def __post_init__(self):
        if not self.configuration or not 0 < self.scale < np.inf:
            raise ValueError("invalid configuration or downlink scale")
        optics = self._optics()
        object.__setattr__(self, "camera", GenericCamera(self.entrance, optics, self.fpa))
        self._check_camera(self.camera)
        if self.spectral_responses.camera is not None:
            self._check_camera(self.spectral_responses.camera)

    @abstractmethod
    def _optics(self) -> OpticalInstrument:
        """Build the nominal optical train for this instrument."""

    def _check_camera(self, camera):
        """Check the nominal and estimated optical prescriptions.

        Raises:
            ValueError: The camera uses a different optical model.
        """
        if not isinstance(camera.instrument, type(self.camera.instrument)):
            raise ValueError("incompatible optical model for this instrument")

    @abstractmethod
    def _channel(self, camera, timing, i, rc, field):
        """Identify the measured quantity for an illuminated native pixel."""

    def _cycle(self, start, pixel, channel):
        return start, channel.field or (pixel.row, pixel.col)

    def _rows(self, l1a, indices, scale, optics, basis, area):
        return [single(l1a, i, scale, l1a.samples[i].channel.band) for i in indices]

    def plan_acquisition(
        self,
        *,
        scan_interval: TimeInterval | None = None,
        pose_track: PoseTrack | None = None,
        along_track_gsd_m: float | None = None,
        across_track_gsd_m: float | None = None,
    ) -> AcquisitionPlan:
        """Command complete frames in `scan_interval` at fixed or nadir-derived cadence.

        Use `pose_track` for predicted nadir motion and optional interval bounds.
        Supply `along_track_gsd_m` in metres for a scan. The optional
        `across_track_gsd_m` must match the optical pitch.

        Returns:
            Command at the specified UTC epoch, possibly empty.
        Raises:
            ValueError: Missing or conflicting command inputs or invalid timing.
        """
        camera = self.camera
        if self.exposure_s is None:
            if pose_track is None or along_track_gsd_m is None or self.period_s is not None:
                raise ValueError("require a predicted track and ground step for a scan")
            return plan_scan(
                camera,
                pose_track=pose_track,
                scan_interval=scan_interval,
                along_track_gsd_m=along_track_gsd_m,
                across_track_gsd_m=across_track_gsd_m,
                along_track_gap_m=self.along_track_gap_m,
                pixels=self.pixels,
            )
        if (
            along_track_gsd_m is not None
            or across_track_gsd_m is not None
            or self.along_track_gap_m
        ):
            raise ValueError("fixed cadence cannot also specify a ground step or gap")
        if scan_interval is None:
            if pose_track is None:
                raise ValueError("missing command interval")
            scan_interval = pose_track.validity
        detector = regular_frames(
            camera.fpa.placement().detector,
            start_s=scan_interval.start_s,
            stop_s=scan_interval.stop_s,
            exposure_duration_s=self.exposure_s,
            frame_period_s=self.period_s,
            pixels=self.pixels,
        )
        return AcquisitionPlan(epoch=scan_interval.epoch, detector=detector)

    def simulate_l0(
        self,
        scene: PupilRadiance,
        plan: AcquisitionPlan,
        *,
        pose_track: PoseTrack,
        temperatures: T | None = None,
        noise: AcquisitionNoise = _QUIET,
        rng: Generator | None = None,
    ) -> L0:
        """Execute `plan` on `scene` with `pose_track` and the selected `noise`.

        Supply `temperatures` exactly when the instrument has a thermal model.
        Stochastic sources advance the supplied `rng`. Only scheduled detectors
        need a readout law and an installed ADC limit.

        Returns:
            Decoded DN and telemetry without physical state or random draws.
        Raises:
            ValueError: Missing readout or ADC limit, inconsistent thermal inputs,
                missing `rng` for draws or invalid acquisition.
        """
        if noise.stochastic and rng is None:
            raise ValueError("selected acquisition noise requires rng")
        if noise.jitter is not None and rng is not None:
            pose_track = noise.jitter(pose_track, rng)
        timing = plan.resolve()
        channels = resolve_channels(self, self.camera, timing)
        signal = _simulate_charge(self, scene, timing, pose_track, temperatures)
        reads = digitize(timing, signal, self.fpa, rng, noise)
        states = tuple((ch.band, ch.port, ch.opd_m) for ch in channels)
        return L0(
            _downlink(reads, self),
            self.configuration,
            states,
            float(timing.accumulation_bounds_s[:, 1].max(initial=-np.inf)) if len(states) else 0.0,
            self.sums,
            self.scale,
        )

    def to_l1a(self, l0: L0, plan: AcquisitionPlan) -> L1A:
        """Correct received `l0` against the commanded `plan`.

        Returns:
            Dated samples, directions and joint errors independent of navigation.
        Raises:
            ValueError: The command, telemetry or calibration axes are incompatible.
        """
        return correct(self, l0, plan)

    def to_l1b(self, l1a: L1A, navigation: PoseTrack | None = None) -> L1B:
        """Form the instrument measurement from `l1a` and reconstructed `navigation`.

        Returns:
            Radiances, effective response, quality, support and joint errors.
        Raises:
            ValueError: Incompatible configuration or missing required navigation.
        """
        return form_product(self, l1a, navigation)

    def predict(self, l1b: L1B, scene: PupilRadiance) -> Float64Vector:
        """Evaluate `scene` on `l1b` support.

        Returns:
            Predicted radiances in product order with NaN for unavailable components.
        """
        return l1b.response.predict(scene)[0].astype(np.float64, copy=False)


def _simulate_charge(instrument, scene, timing, pose, temperatures):
    optics = prepare_native_optics(
        timing, instrument.camera, pose, instrument.time_samples_per_exposure
    )
    signal, _ = optics.increments(scene, sampling="integrated")
    thermal = instrument.thermal_model
    if isinstance(thermal, ImagerThermalModel):
        thermal = replace(thermal, camera=instrument.camera)
    if thermal is not None or temperatures is not None:
        signal += optical_background(timing, thermal, temperatures).increment_e
    if instrument.straylight is not None:
        extra = instrument.straylight(timing, scene, pose)
        if extra.shape != signal.shape or np.any(extra < 0):
            raise ValueError("invalid straylight increments")
        signal += extra
    if instrument.optical_coupling is not None:
        signal = instrument.optical_coupling(timing, signal)
        if signal.shape != timing.read_ids.shape or np.any(signal < 0):
            raise ValueError("invalid optical coupling")
    return signal


def _downlink(reads, instrument):
    if not instrument.sums:
        return reads
    dn, flags, received = reads.dn.copy(), reads.flags.copy(), reads.received.copy()
    for group in _groups(reads.timing, instrument.sums):
        if len(group) > 1:
            idx = list(group)
            count = np.rint(dn[idx].sum() / instrument.scale)
            if not 0 <= count <= np.iinfo(np.uint32).max:
                raise ValueError("unrepresentable onboard DN sum")
            dn[idx] = 0
            dn[idx[0]] = count
            flags[idx[0]] = np.bitwise_or.reduce(flags[idx])
            received[idx[0]] = received[idx].all()
            received[idx[1:]] = False
            flags[idx[1:]] = 0
    return DetectorReads(reads.timing, dn, received, flags)
