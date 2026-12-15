"""Acquire fixed-filter frames and produce native geolocated radiance bands."""

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from orsia_geometry.sights import MissingBoundary, locate_centers, locate_footprints
from orsia_geometry.terrain import Wgs84Terrain

from .bands import BandImage, _assemble_band, place_centers, place_regions
from .calibration import calibrate
from .camera import detector_projection
from .filters.mosaic import FilterMosaic
from .instruments.fixed_filter_imager import FixedFilterImager
from .placement import ImagePlacement
from .scheduling import AcquisitionPlan, regular_frames

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from numpy.random import Generator

    from orsia_foundations.arrays import FloatDenseMatrix
    from orsia_foundations.image import PixelAddress
    from orsia_foundations.pose import OpticalFrame, PoseTrack, Vector3
    from orsia_foundations.radiometry import PupilRadiance
    from orsia_foundations.time import TimeInterval
    from orsia_geometry.footprints import PixelFootprints
    from orsia_geometry.sights import FootprintDiscretization, GroundLocations
    from orsia_geometry.terrain import Terrain

    from .acquisition import Acquisition
    from .calibration import RadiometricCalibration
    from .camera import GenericCamera
    from .filters.optical_filter import OpticalFilter
    from .projection import CentralDetectorProjection
    from .readout import ReadoutLaw
    from .reads import CalibratedReads, DetectorReads
    from .scheduling import ReadSchedule
    from .thermal import ThermalModel


@dataclass(frozen=True, slots=True, eq=False)
class FrameAcquisition[T = None]:
    """Simulation inputs that never enter Level 1B processing.

    Attributes:
        interval: UTC interval for complete frames.
        pose: Simulated ITRF pupil motion during collection.
        electronics: Detector conversion, noise and clipping laws.
        thermal_model: Optional optical background law.
        temperatures: Acquisition temperatures for that law, if present.
    """

    interval: TimeInterval
    pose: PoseTrack
    electronics: ReadoutLaw
    thermal_model: ThermalModel[T] | None = None
    temperatures: T | None = None


@dataclass(frozen=True, slots=True)
class FilterLayout:
    """Channel layout identified by the flight configuration code.

    Attributes:
        block_shape_rc: Native pixel rows and columns per block.
        channels_rc: Filter identifiers in block row and column order.
    """

    block_shape_rc: tuple[int, int]
    channels_rc: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True, eq=False)
class FrameTelemetry:
    """Decoded frame telemetry, independent of how the DN were obtained.

    Attributes:
        interval: Commanded acquisition interval at the detector epoch.
        reads: Full scheduled DN axis. Mark lost packets with received=False.
        layout: Layout identified by the acquisition configuration, independent
            of the camera used for processing.
    """

    interval: TimeInterval
    reads: DetectorReads
    layout: FilterLayout


@dataclass(frozen=True, slots=True, eq=False)
class FrameL1B:
    """Native radiance bands, with the read axis retained for joint analyses.

    Attributes:
        bands: Read-only mapping by filter ID. Each image stacks the same native
            detector rectangle vertically for every scheduled frame, without interpolation.
        frame_numbers: Original zero-based frame numbers in stack order.
        read_band_ids: Filter identifier of each scheduled read, including losses.
        native: Calibrated reads with their response, flags and available errors.
        centers: Ground positions and hit codes on the native axis.
        footprints: Optional geometric contours in native order.
    """

    bands: Mapping[str, BandImage]
    frame_numbers: tuple[int, ...]
    read_band_ids: tuple[str, ...]
    native: CalibratedReads
    centers: GroundLocations
    footprints: PixelFootprints | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FrameImager:
    """Operate one fixed-filter detector in simultaneous, single-read frames.

    Attributes:
        camera: Single detector with a named filter or a mosaic of named filters.
        optical_frame: Shared convention for simulation and navigation rotations.
        exposure_duration_s: Positive reset-to-read time in seconds, shutter open.
        frame_period_s: Seconds between resets, defaulting to continuous integration.
        pixels: Optional deterministic mode law selecting physical (row, column)
            pairs by frame number. The default reads the entire detector.
        time_samples_per_exposure: Positive optical quadrature count per segment.
        footprint_sampling: Optional geometric boundary resolution. By default
            only the centre of each exposure is geolocated.
        layout: Channel layout derived from the mounted filters.
    """

    camera: GenericCamera[FixedFilterImager]
    optical_frame: OpticalFrame
    exposure_duration_s: float
    frame_period_s: float | None = None
    pixels: Callable[[int], Iterable[tuple[int, int]]] | None = None
    time_samples_per_exposure: int = 1
    footprint_sampling: FootprintDiscretization | None = None
    layout: FilterLayout = field(init=False)

    def __post_init__(self) -> None:
        detector = self.camera.fpa.placement().detector
        optics = self.camera.instrument
        if not isinstance(optics, FixedFilterImager):
            raise TypeError("frame imaging requires a fixed filter or filter mosaic")
        layout = optics.filter
        dr, dc = (
            layout.pixels_per_block_rc if isinstance(layout, FilterMosaic) else detector.shape_rc
        )
        channels: dict[str, OpticalFilter] = {}
        rows = []
        for row in range(0, detector.shape_rc[0], dr):
            names = []
            for col in range(0, detector.shape_rc[1], dc):
                mounted = optics.filter_at((row, col))
                name = mounted.band_id
                if (
                    not name
                    or not name.strip()
                    or channels.setdefault(name, mounted) is not mounted
                ):
                    raise ValueError("each distinct mounted filter requires a unique band_id")
                names.append(name)
            rows.append(tuple(names))
        object.__setattr__(self, "layout", FilterLayout((dr, dc), tuple(rows)))

    def schedule(self, interval: TimeInterval) -> ReadSchedule:
        """Resolve the complete native axis for the commanded UTC `interval`.

        Returns:
            One read per selected pixel in frame, row, column order.
        Raises:
            ValueError: Invalid cadence, selection or no scheduled reads.
        """
        detector = regular_frames(
            self.camera.fpa.placement().detector,
            start_s=interval.start_s,
            stop_s=interval.stop_s,
            exposure_duration_s=self.exposure_duration_s,
            frame_period_s=self.frame_period_s,
            pixels=self.pixels,
        )
        if not detector.cycles:
            raise ValueError("frame acquisition requires at least one scheduled read")
        return AcquisitionPlan(epoch=interval.epoch, detector=detector).resolve()

    def simulate[T](
        self, scene: PupilRadiance, acquisition: FrameAcquisition[T], *, rng: Generator
    ) -> FrameTelemetry:
        """Simulate a raw acquisition without retaining the scene or true pose.

        Args:
            scene: Pupil radiance field at the acquisition epoch.
            acquisition: Command interval and physical simulation inputs.
            rng: Random generator advanced by detector readout.
        Returns:
            DN, receipt mask, flags, timing and channel telemetry.
        Raises:
            ValueError: Invalid schedule, pose, optics, scene or readout inputs.
        """
        timing = self.schedule(acquisition.interval)
        reads = self._optics(timing, acquisition.pose).simulate_reads(
            scene,
            acquisition.electronics,
            rng,
            thermal_model=acquisition.thermal_model,
            temperatures=acquisition.temperatures,
        )
        return FrameTelemetry(acquisition.interval, reads, self.layout)

    def to_l1b[T](
        self,
        raw: FrameTelemetry,
        calibration: RadiometricCalibration[T],
        navigation: PoseTrack,
        *,
        surface: Terrain | None = None,
        temperatures: T | None = None,
    ) -> FrameL1B:
        """Calibrate and geolocate decoded or simulated frames on the same path.

        Args:
            raw: Complete telemetry in scheduled order.
            calibration: Spectral radiance calibration on the exact raw schedule.
            navigation: Estimated ITRF pupil pose, also used to predict responses.
            surface: Terrain for ray intersections, defaulting to the WGS84 ellipsoid.
            temperatures: Estimated temperatures for thermal correction, if configured.
        Returns:
            One native image per scheduled channel. A geometry miss does not
            invalidate a radiometric measurement.
        Raises:
            ValueError: Incompatible telemetry, calibration, navigation or terrain.
        """
        timing = raw.reads.timing
        _check_schedule(timing, self.schedule(raw.interval))
        if self.layout != raw.layout:
            raise ValueError("telemetry channels do not match the mounted filters")
        sensitivity = calibration.sensitivity
        if (sensitivity.quantity, sensitivity.unit) != (BandImage.quantity, BandImage.unit):
            raise ValueError(f"frame calibration requires radiance in {BandImage.unit}")
        calibrated = calibrate(raw.reads, calibration, temperatures=temperatures)
        response = self._optics(timing, navigation).read_response(sensitivity)
        native = replace(calibrated, response=response)
        terrain = Wgs84Terrain("ellipsoid") if surface is None else surface
        detector = self.camera.fpa.placement().detector
        viewing = _Viewing(
            self.optical_frame,
            detector_projection(self.camera),
            tuple(
                a / p for a, p in zip(detector.active_size_xy_m, detector.pitch_xy_m, strict=True)
            ),
        )
        centers = locate_centers(
            timing.pixels,
            timing.accumulation_bounds_s.mean(axis=1),
            viewing,
            navigation,
            terrain,
            epoch_utc=timing.epoch,
        )
        footprints = None
        if self.footprint_sampling is not None:
            footprints = locate_footprints(
                timing.pixels,
                timing.windows,
                viewing,
                navigation,
                terrain,
                self.footprint_sampling,
                epoch_utc=timing.epoch,
            )
        rows, cols = detector.shape_rc
        return _form_bands(native, self._channels(timing), centers, footprints, rows * cols)

    def _channels(self, timing: ReadSchedule) -> tuple[str, ...]:
        optics = self.camera.instrument
        names = []
        for row, col in timing.pixels.rc:
            name = optics.filter_at((int(row), int(col))).band_id
            assert name is not None
            names.append(name)
        return tuple(names)

    def _optics(self, timing: ReadSchedule, pose: PoseTrack) -> Acquisition:
        return self.camera.acquisition(
            timing,
            pose,
            optical_frame=self.optical_frame,
            time_samples_per_exposure=self.time_samples_per_exposure,
        )


def _check_schedule(actual: ReadSchedule, expected: ReadSchedule) -> None:
    # Compare physical addresses, not label table encodings or Python identities.
    transmission = actual.windows.transmittance
    if (
        actual.epoch != expected.epoch
        or not np.array_equal(actual.read_ids, expected.read_ids)
        or not np.array_equal(actual.accumulation_bounds_s, expected.accumulation_bounds_s)
        or not np.array_equal(actual.collection_stop_s, expected.collection_stop_s)
        or not np.array_equal(actual.windows.bounds_s, expected.windows.bounds_s)
        or (transmission is not None and not np.all(transmission == 1))
        or any(actual.pixels.at(i) != expected.pixels.at(i) for i in range(actual.read_ids.size))
    ):
        raise ValueError("telemetry does not match the frame schedule")


def _form_bands(
    native: CalibratedReads,
    channels: tuple[str, ...],
    centers: GroundLocations,
    footprints: PixelFootprints | None,
    frame_size: int,
) -> FrameL1B:
    timing = native.timing
    numbers, frames = np.unique(timing.read_ids // frame_size, return_inverse=True)
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(channels):
        groups.setdefault(name, []).append(i)
    images = {}
    for name, sources in groups.items():
        rc = timing.pixels.rc[sources]
        local = rc - rc.min(axis=0)
        height, width = map(int, local.max(axis=0) + 1)
        shape = (numbers.size * height, width)
        cells = np.full(shape, -1, dtype=np.intp)
        cells[frames[sources] * height + local[:, 0], local[:, 1]] = sources
        indices = cells.ravel()
        grid = place_centers(centers, shape, indices, timing)
        regions = None if footprints is None else place_regions(footprints, shape, indices, timing)
        images[name] = _assemble_band(
            native, ImagePlacement(shape, grid, regions), indices, band_id=name
        )
    return FrameL1B(
        MappingProxyType(images), tuple(map(int, numbers)), channels, native, centers, footprints
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Viewing:
    optical_frame: OpticalFrame
    projection: CentralDetectorProjection
    active_fraction_xy: tuple[float, ...]

    def center_los(self, pixel: PixelAddress, t_s: float) -> Vector3 | None:
        sample = self.projection.pixels_to_directions(
            np.array([[pixel.row, pixel.col]], dtype=np.float64), np.full(1, t_s, dtype=np.float64)
        )
        return sample.directions_i[0] if sample.valid[0] else None

    def field_boundary(
        self, pixel: PixelAddress, t_s: float
    ) -> tuple[FloatDenseMatrix[np.float64], ...] | MissingBoundary:
        offsets = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]], dtype=np.float64)
        rc = (pixel.row, pixel.col) + offsets * self.active_fraction_xy[::-1]
        sample = self.projection.pixels_to_directions(rc, np.full(4, t_s, dtype=np.float64))
        if not sample.valid.all():
            return MissingBoundary.INCOMPLETE_CHARACTERIZATION
        return (sample.directions_i,)
