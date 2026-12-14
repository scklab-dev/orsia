"""Predict native signal charge and the normalized measurement response."""

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import UTC
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from orsia_foundations.grid import SpectralGrid
from orsia_foundations.indexing import checked_positions
from orsia_foundations.precision import require_float_dtype
from orsia_foundations.radiometry import PredictionStatus, TabulatedRadianceSpectrum
from orsia_foundations.time import validate_utc_epoch

from .scheduling import accumulate_read_increments

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from numpy.random import Generator

    from orsia_foundations.arrays import (
        Float64Vector,
        FloatDenseMatrix,
        FloatVector,
        MaskVector,
        UInt8Vector,
    )
    from orsia_foundations.indexing import Positions
    from orsia_foundations.measurement import MeasurementSpace
    from orsia_foundations.precision import Float
    from orsia_foundations.radiometry import PupilRadiance
    from orsia_foundations.time import TimeInterval

    from .optical_charge import NativeOptics, SpectralTimeNode
    from .readout import ReadoutLaw
    from .reads import DetectorReads, ReadResponse, ReadSensitivity
    from .scheduling import ReadSchedule
    from .thermal import ThermalModel


@dataclass(frozen=True, slots=True, eq=False)
class ExpectedCharge:
    """Mean signal photoelectrons on the complete native axis, before dark charge and noise.

    All arrays are read-only snapshots. Non-valid `PredictionStatus` codes have `NaN`
    in `electrons`; a closed shutter has valid zero signal when its prefix is known.
    """

    timing: ReadSchedule
    electrons: Float64Vector
    valid: MaskVector
    status: UInt8Vector

    def __post_init__(self) -> None:
        shape = self.timing.read_ids.shape
        if (
            self.electrons.shape != shape
            or self.electrons.dtype != np.float64
            or self.valid.shape != shape
            or self.valid.dtype != np.bool_
            or self.status.shape != shape
            or self.status.dtype != np.uint8
        ):
            raise ValueError("charge, validity and codes must align to the native read axis")
        if (
            np.any(self.status > PredictionStatus.UNAVAILABLE)
            or np.any(self.valid != (self.status == PredictionStatus.VALID))
            or not np.isfinite(self.electrons[self.valid]).all()
            or np.any(self.electrons[self.valid] < 0)
            or not np.isnan(self.electrons[~self.valid]).all()
        ):
            raise ValueError("charge must agree with the prediction status")
        for name, array in (
            ("electrons", self.electrons),
            ("valid", self.valid),
            ("status", self.status),
        ):
            retained = array.copy(order="C")
            retained.setflags(write=False)
            object.__setattr__(self, name, retained)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpectralTimeline:
    """Describe a spectrum uniform across pupil rays in a shared UTC time coordinate.

    Attributes:
        epoch: Timezone-aware UTC origin for all elapsed SI seconds.
        initial: Spectrum or spectral law before the first change, or at all times if
            `changes` is empty. A law receives elapsed SI seconds from `epoch` and
            must have no unlisted discontinuities within its interval. A spectrum
            is a tabulated radiance spectrum or a float32 or float64 density vector
            in prepared grid point order, in W m^-2 sr^-1 per grid coordinate unit.
        changes: Immutable tuple of (time in elapsed SI seconds, spectrum or law)
            pairs. Each pair takes effect at its time and remains active until the
            next pair, or indefinitely for the last pair. Spectra and laws are retained
            by reference. Keep their values and state stable during each prediction.
        switch_times_s: Finite, strictly increasing times derived from `changes`.

    Raises:
        ValueError: The epoch is not UTC or the change times are not finite and strictly increasing.
    """

    epoch: datetime
    initial: (
        TabulatedRadianceSpectrum
        | FloatVector
        | Callable[[float], TabulatedRadianceSpectrum | FloatVector]
    )
    changes: tuple[
        tuple[
            float,
            TabulatedRadianceSpectrum
            | FloatVector
            | Callable[[float], TabulatedRadianceSpectrum | FloatVector],
        ],
        ...,
    ] = ()
    switch_times_s: tuple[float, ...] = field(init=False)

    def __post_init__(self) -> None:
        validate_utc_epoch(self.epoch)
        changes = tuple((float(t), spectrum) for t, spectrum in self.changes)
        times = tuple(t for t, _ in changes)
        if not all(map(isfinite, times)) or any(a >= b for a, b in pairwise(times)):
            raise ValueError("spectral change times must be finite and strictly increasing")
        object.__setattr__(self, "changes", changes)
        object.__setattr__(self, "switch_times_s", times)

    def spectrum_at(self, t_s: float) -> TabulatedRadianceSpectrum | FloatVector:
        """Evaluate the active spectrum at elapsed SI seconds `t_s` from `epoch`.

        Returns:
            The active spectrum, including the new spectrum at a change time.
        Raises:
            ValueError: The query time is nonfinite.
        """
        if not isfinite(t_s):
            raise ValueError("spectral query time must be finite")
        i = bisect_right(self.switch_times_s, t_s)
        spectrum = self.changes[i - 1][1] if i else self.initial
        return spectrum(t_s) if callable(spectrum) else spectrum


@dataclass(frozen=True, slots=True, eq=False)
class Acquisition:
    """Optical prediction on a configured read schedule. Create with `GenericCamera.acquisition`."""

    _optics: NativeOptics

    @property
    def timing(self) -> ReadSchedule:
        """Return the exact read schedule supplied at configuration."""
        return self._optics.timing

    def charge(
        self, scene: PupilRadiance, *, sampling: Literal["integrated", "midpoint"] = "integrated"
    ) -> ExpectedCharge:
        """Predict cumulative mean signal in electrons before dark charge and electronics.

        `scene` supplies radiance for each ITRF pupil ray and elapsed time on the
        schedule's UTC epoch. With `sampling="integrated"`, declared scene breaks
        strictly inside open portions subdivide time quadrature alongside optical knots.
        `sampling="midpoint"` uses the pixel centre at the midpoint of a single opening
        for a single-read filter imager cycle. Other cycles and pointwise scenes with
        ray-dependent wavelength partitions retain integrated sampling.

        Returns:
            Charge and availability codes on the complete native read axis.
        Raises:
            ValueError: Unknown sampling mode, mismatched epoch, invalid radiance values
                or failed integration.
        """
        charge, status = self._optics.cumulative(scene, sampling=sampling)
        return ExpectedCharge(self.timing, charge, status == PredictionStatus.VALID, status)

    def simulate_reads[T](
        self,
        scene: PupilRadiance,
        electronics: ReadoutLaw,
        rng: Generator,
        *,
        sampling: Literal["integrated", "midpoint"] = "integrated",
        thermal_model: ThermalModel[T] | None = None,
        temperatures: T | None = None,
    ) -> DetectorReads:
        """Draw native reads with the configured quadrature and the supplied random generator.

        `scene` and `sampling` follow the same contract as in `charge`. `electronics` provides
        the linear conversion, noise and clipping model; `rng` is advanced by the draw.
        Supply `thermal_model` and its acquisition `temperatures` together to add the
        background before the Poisson draw. The default adds no background.

        Returns:
            Native DN and separate ADC and well flags. Unknown required input sets
            `MODEL_UNAVAILABLE` and leaves the read unreceived.
        Raises:
            ValueError: Incompatible inputs, missing installed ADC limit without an override,
                invalid coefficients or failed integration.
        """
        from .readout import _simulate_with_optics  # Keep the camera imports acyclic.

        return _simulate_with_optics(
            self._optics,
            scene,
            electronics,
            rng,
            sampling=sampling,
            thermal_model=thermal_model,
            temperatures=temperatures,
        )

    @overload
    def prepare_spectral_response[P: Float](
        self,
        grid: SpectralGrid[P],
        *,
        scene: None = None,
    ) -> SpectralReadResponse[P]: ...

    @overload
    def prepare_spectral_response[P: Float](
        self,
        grid: SpectralGrid[P],
        *,
        scene: SpectralTimeline,
    ) -> TimeResolvedSpectralReadResponse[P]: ...

    @overload
    def prepare_spectral_response[P: Float](
        self,
        grid: SpectralGrid[P],
        *,
        scene: SpectralTimeline | None,
    ) -> SpectralReadResponse[P] | TimeResolvedSpectralReadResponse[P]: ...

    def prepare_spectral_response[P: Float](
        self,
        grid: SpectralGrid[P],
        *,
        scene: SpectralTimeline | None = None,
    ) -> SpectralReadResponse[P] | TimeResolvedSpectralReadResponse[P]:
        """Prepare reusable spectral coefficients for a scene uniform across pupil rays.

        Args:
            grid: Density coordinate, knots and segment breaks. The sampled intervals
                must cover the contributing support; declared coverage does not fill gaps.
            scene: Dated spectral timeline for a time-resolved response. Preparation
                checks its UTC epoch against `timing.epoch` and uses its change times
                without evaluating any spectrum. Only changes strictly inside open parts
                of physical increments add subdivisions, alongside optical time knots.
                With None, sum the coefficients since reset for one spectrum per complete read.

        Returns:
            A response with a snapshot of the grid, for array inputs in the default mode
            or a timeline with the same epoch and change times in the time-resolved mode.
        Raises:
            TypeError: `scene` is neither None nor a `SpectralTimeline`.
            ValueError: Invalid grid, mismatched epoch or failed numerical integration.
        """
        if scene is None:
            return SpectralReadResponse(self._optics, grid)
        return TimeResolvedSpectralReadResponse(self._optics, grid, scene)

    def read_response(self, sensitivity: ReadSensitivity) -> ReadResponse:
        """Prepare a normalized radiance response to a `PupilRadiance` field.

        `sensitivity` must share the exact schedule instance. It supplies the radiometric
        units, normalization and closed validity interval at read time.

        Returns:
            Response that can select rows without shortening their optical integration.
        Raises:
            ValueError: The sensitivity uses a different read schedule.
        """
        if sensitivity.timing is not self.timing:
            raise ValueError("sensitivity must share the acquisition's exact read schedule")
        status = _response_status(sensitivity, self._optics.pose.validity)
        status.setflags(write=False)
        domain = status == PredictionStatus.VALID
        domain.setflags(write=False)
        return _NativeResponse(domain, self._optics, sensitivity, status)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SpectralReadResponse[P: Float]:
    """Photoelectron response to native tabulated density, uniform within each read.

    Prepare with `Acquisition.prepare_spectral_response`. Rebuild after a change to the
    optical configuration, schedule, pose validity or grid.

    Attributes:
        timing: Exact read schedule, including the complete optical history of each read.
        grid: Snapshot of the native spectral grid. Treat it and its arrays as read-only.
        coefficients: Read-only float64 `(read, spectral_point)` array in electrons per
            unit spectral radiance density. The spectral unit is set by `grid.coordinate`.
            Invalid rows contain NaN. Each coefficient includes the native linear basis,
            not the trapezoidal weight from `grid.integration_weights`.
        status: Read-only uint8 `PredictionStatus` codes in full schedule order.
    """

    timing: ReadSchedule
    grid: SpectralGrid[P]
    coefficients: FloatDenseMatrix[np.float64]
    status: UInt8Vector
    _pose_validity: TimeInterval

    def __init__(self, optics: NativeOptics, grid: SpectralGrid[P]) -> None:
        snapshot = _snapshot_grid(grid)
        coefficients, status = optics.cumulative_coefficients(snapshot)
        for array in (coefficients, status):
            array.setflags(write=False)
        object.__setattr__(self, "timing", optics.timing)
        object.__setattr__(self, "grid", snapshot)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "_pose_validity", optics.pose.validity)

    def charge(self, density: FloatVector | FloatDenseMatrix) -> ExpectedCharge:
        """Apply the coefficients to a shared spectrum or to a spectrum per read.

        `density` has shape `(spectral_point,)` or `(read, spectral_point)` and dtype
        float32 or float64. Values used for valid reads must be finite and nonnegative,
        in W m^-2 sr^-1 per grid coordinate unit.

        Returns:
            Mean signal in electrons and validity status on the full read schedule.
        Raises:
            ValueError: An input shape, active density, dtype or computed charge is invalid.
        """
        values = self._project(density, self.status, signed=False)
        return ExpectedCharge(
            self.timing, values, self.status == PredictionStatus.VALID, self.status
        )

    def charge_jacobian(
        self, derivatives: np.ndarray[tuple[int, int, int], np.dtype[Float]]
    ) -> FloatDenseMatrix[np.float64]:
        """Apply the same coefficients to signed `(read, spectral_point, parameter)` derivatives.

        Use finite float32 or float64 derivatives of the input density in parameter order.

        Returns:
            Float64 `(read, parameter)` derivatives of electrons, with NaN on invalid rows.
        Raises:
            ValueError: An input shape, active derivative, dtype or computed result is invalid.
        """
        return self._project(derivatives, self.status, signed=True)

    def radiance(
        self, density: FloatVector | FloatDenseMatrix, sensitivity: ReadSensitivity
    ) -> tuple[Float64Vector, UInt8Vector]:
        """Apply the response and normalize by the supplied native read sensitivity.

        `density` follows `charge`; `sensitivity` must share the exact schedule instance.

        Returns:
            Float64 equivalent radiance in `sensitivity.unit` and aligned prediction codes.
            Non-valid rows contain NaN.
        Raises:
            ValueError: Schedules differ, or input or output values are invalid.
        """
        return self._radiance(density, sensitivity, signed=False)

    def radiance_jacobian(
        self,
        derivatives: np.ndarray[tuple[int, int, int], np.dtype[Float]],
        sensitivity: ReadSensitivity,
    ) -> tuple[FloatDenseMatrix[np.float64], UInt8Vector]:
        """Normalize signed derivatives using the same fixed sensitivity as `radiance`.

        `derivatives` follows `charge_jacobian`; `sensitivity` must share the exact schedule.

        Returns:
            Float64 `(read, parameter)` derivatives and aligned prediction codes. Non-valid
            rows contain NaN. The result holds the sensitivity fixed.
        Raises:
            ValueError: Schedules differ, or input or output values are invalid.
        """
        return self._radiance(derivatives, sensitivity, signed=True)

    def _radiance[A: np.ndarray](
        self, samples: A, sensitivity: ReadSensitivity, *, signed: bool
    ) -> tuple[np.ndarray, UInt8Vector]:
        if sensitivity.timing is not self.timing:
            raise ValueError("sensitivity must share the spectral response's exact read schedule")
        status = _response_status(sensitivity, self._pose_validity)
        eligible = status == PredictionStatus.VALID
        status[eligible] = self.status[eligible]
        values = self._project(samples, status, signed=signed)
        scale = np.where(status == PredictionStatus.VALID, sensitivity.electrons_per_unit, 1.0)
        with np.errstate(over="ignore"):
            values /= scale[:, None] if signed else scale
        if np.isinf(values).any():
            raise ValueError("normalized spectral prediction overflowed")
        return values, status

    def _project(self, samples: np.ndarray, status: UInt8Vector, *, signed: bool) -> np.ndarray:
        require_float_dtype(samples.dtype)
        shared = not signed and samples.ndim == 1
        if shared:
            aligned = samples.size == self.coefficients.shape[1]
        else:
            aligned = (
                samples.ndim == (3 if signed else 2)
                and samples.shape[:2] == self.coefficients.shape
            )
        if not aligned:
            raise ValueError("spectral samples must align with the native read and spectral axes")
        valid = status == PredictionStatus.VALID
        all_valid = bool(valid.all())
        density = samples if all_valid or shared else samples[valid]
        coefficients = self.coefficients if all_valid else self.coefficients[valid]
        if coefficients.shape[0] and (
            not np.isfinite(density).all() or (not signed and np.any(density < 0))
        ):
            raise ValueError("active spectral samples must be finite and radiance nonnegative")
        rule = "ij,j->i" if shared else "ij,ijp->ip" if signed else "ij,ij->i"
        result = np.einsum(rule, coefficients, density)
        if not np.isfinite(result).all():
            raise ValueError("spectral prediction overflowed")
        if all_valid:
            return result
        values = np.full((status.size, *result.shape[1:]), np.nan, dtype=np.float64)
        values[valid] = result
        return values


@dataclass(frozen=True, slots=True, eq=False, init=False)
class TimeResolvedSpectralReadResponse[P: Float]:
    """Photoelectron response for tabulated spectra that can vary within a read.

    Prepare with `Acquisition.prepare_spectral_response(..., scene=scene)`.
    Rebuild after a change to the optical configuration, schedule, pose validity,
    spectral grid or scene change times.

    Attributes:
        timing: Exact read schedule, including each read's preceding increments.
        grid: Snapshot of the native spectral grid. Treat it and its arrays as read-only.
        status: Read-only uint8 `PredictionStatus` codes in full schedule order.
    """

    timing: ReadSchedule
    grid: SpectralGrid[P]
    status: UInt8Vector
    _switch_times_s: tuple[float, ...]
    _nodes: tuple[SpectralTimeNode, ...]

    def __init__(
        self, optics: NativeOptics, grid: SpectralGrid[P], scene: SpectralTimeline
    ) -> None:
        _require_scene_epoch(scene, optics.timing)
        times = scene.switch_times_s
        snapshot = _snapshot_grid(grid)
        nodes, status = optics.time_resolved_coefficients(snapshot, times)
        status.setflags(write=False)
        object.__setattr__(self, "timing", optics.timing)
        object.__setattr__(self, "grid", snapshot)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "_switch_times_s", times)
        object.__setattr__(self, "_nodes", nodes)

    def charge(self, scene: SpectralTimeline) -> ExpectedCharge:
        """Predict cumulative mean signal from a compatible spectral timeline.

        `scene` must have the prepared UTC epoch and change times. Its spectra may be
        different. Evaluate `scene.spectrum_at(t_s)` once per distinct contributing
        quadrature time, in increasing elapsed SI seconds from `timing.epoch`. Use
        finite nonnegative densities in W m^-2 sr^-1 per unit of `grid.coordinate`.
        Supply a `TabulatedRadianceSpectrum` with exactly the prepared coordinate,
        segment boundaries and points, or a float32 or float64 vector in grid point order.

        Returns:
            Mean signal in electrons on the full read schedule, before dark charge and noise.
            Non-valid reads have NaN, including those with an unavailable preceding increment.
        Raises:
            TypeError: The scene is not a `SpectralTimeline`.
            ValueError: The epoch or change times differ, a spectrum is invalid for the grid,
                or the computed charge overflows.
        """
        _require_scene_epoch(scene, self.timing)
        if scene.switch_times_s != self._switch_times_s:
            raise ValueError(
                "scene change times differ from preparation; prepare the response again"
            )
        valid = self.status == PredictionStatus.VALID
        charge = np.where(valid, np.float64(0), np.float64(np.nan))
        for node in self._nodes:
            density = _spectral_density(self.grid, scene.spectrum_at(node.time_s))
            rows = node.increments
            with np.errstate(over="ignore"):
                np.add.at(charge, rows, np.einsum("ij,j->i", node.coefficients, density))
            if not np.isfinite(charge[rows]).all():
                raise ValueError("time-resolved spectral prediction overflowed")
        status = self.status.copy()
        accumulate_read_increments(self.timing, charge, status)
        return ExpectedCharge(self.timing, charge, valid, status)


def _require_scene_epoch(scene: SpectralTimeline, timing: ReadSchedule) -> None:
    if not isinstance(scene, SpectralTimeline):
        raise TypeError("scene must be a SpectralTimeline")
    if scene.epoch.astimezone(UTC) != timing.epoch.astimezone(UTC):
        raise ValueError("scene and read schedule must share the same UTC epoch")


def _snapshot_grid[P: Float](grid: SpectralGrid[P]) -> SpectralGrid[P]:
    snapshot = SpectralGrid(
        grid.coordinate, grid.points, breaks=grid.breaks, coverage=grid.coverage
    )
    snapshot.points.setflags(write=False)
    snapshot.integration_weights.setflags(write=False)
    return snapshot


def _spectral_density(
    grid: SpectralGrid, spectrum: TabulatedRadianceSpectrum | FloatVector
) -> FloatVector:
    if isinstance(spectrum, TabulatedRadianceSpectrum):
        limits = (0, *grid.breaks, grid.points.size)
        if spectrum.coordinate != grid.coordinate or len(spectrum.segments) != len(limits) - 1:
            raise ValueError(
                "spectrum_at table must match the prepared spectral coordinate and segments"
            )
        for segment, (start, stop) in zip(spectrum.segments, pairwise(limits), strict=True):
            if not np.array_equal(segment.points, grid.points[start:stop]):
                raise ValueError("spectrum_at table must match the prepared spectral points")
        return np.concatenate(tuple(segment.density for segment in spectrum.segments))
    if not isinstance(spectrum, np.ndarray):
        raise ValueError("spectrum_at must return a tabulated spectrum or a float vector")
    require_float_dtype(spectrum.dtype)
    if spectrum.shape != grid.points.shape or not (np.isfinite(spectrum) & (spectrum >= 0)).all():
        raise ValueError(
            "spectrum_at densities must be finite, nonnegative and aligned with the grid"
        )
    return spectrum


@dataclass(frozen=True, slots=True, eq=False)
class _NativeResponse:
    domain: MaskVector
    optics: NativeOptics
    sensitivity: ReadSensitivity
    status: UInt8Vector

    @property
    def space(self) -> MeasurementSpace:
        return self.sensitivity.space

    def predict(
        self, field: PupilRadiance, positions: Positions | None = None
    ) -> tuple[Float64Vector, UInt8Vector]:
        count = self.domain.size
        rows = (
            np.arange(count, dtype=np.intp)
            if positions is None
            else checked_positions(positions, count)
        )
        codes = self.status[rows]
        active = self.domain[rows]
        values = np.full(rows.shape, np.nan, dtype=np.float64)
        if active.any():
            selected = rows[active]
            charge, codes[active] = self.optics.cumulative(field, selected)
            with np.errstate(over="raise"):
                values[active] = charge / self.sensitivity.electrons_per_unit[selected]
        return values, codes


def _response_status(sensitivity: ReadSensitivity, pose_validity: TimeInterval) -> UInt8Vector:
    timing = sensitivity.timing
    status = np.full(timing.read_ids.size, PredictionStatus.OUTSIDE_RESPONSE, dtype=np.uint8)
    start, stop = np.moveaxis(timing.windows.bounds_s, -1, 0)
    opened = start < stop
    pose_missing = (opened & ((start < pose_validity.start_s) | (stop > pose_validity.stop_s))).any(
        axis=1
    )
    status[pose_missing] = PredictionStatus.MISSING_POSE
    read_time = timing.accumulation_bounds_s[:, 1]
    calibrated = (read_time >= sensitivity.validity.start_s) & (
        read_time <= sensitivity.validity.stop_s
    )
    eligible = opened.any(axis=1) & ~pose_missing & calibrated
    status[eligible] = PredictionStatus.MISSING_CHARACTERIZATION
    status[eligible & (sensitivity.electrons_per_unit > 0)] = PredictionStatus.VALID
    return status
