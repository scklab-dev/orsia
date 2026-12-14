"""Transport prescribed releases into Gaussian snapshots at caller-selected times."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr

from .population import GaussianPuffs, PuffReleases, validate_boundary

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector, FloatCube, FloatDenseMatrix, IndexVector

type Wind = Callable[
    [FloatDenseMatrix[np.float64], float],
    tuple[FloatDenseMatrix[np.float64], FloatCube[np.float64]],
]
type Diffusivity = Callable[
    [FloatDenseMatrix[np.float64], float, Float64Vector], FloatCube[np.float64]
]


@dataclass(frozen=True, slots=True, kw_only=True)
class PuffTransportSettings:
    """Set numerical limits for midpoint integration and spatial subdivision.

    `rtol` scales the displacement and covariance norms; the two absolute
    tolerances are in metres and square metres. Final event steps may be shorter
    than `min_step_s`. `max_steps` counts trials across the call, including
    rejections. Six principal-axis probes at `envelope_sigma` standard deviations
    compare wind to its local affine approximation and diffusion to its centre
    value. Exceeding either absolute tolerance requests subdivision. `split_fraction`
    moves that fraction of axial variance into child separation. `max_puffs` and
    `max_split_rounds` bound the active count and consecutive subdivision rounds.
    """

    rtol: float
    atol_position_m: float
    atol_covariance_m2: float
    min_step_s: float
    max_step_s: float
    max_steps: int
    envelope_sigma: float
    wind_tolerance_m_s: float
    diffusivity_tolerance_m2_s: float
    split_fraction: float
    max_puffs: int
    max_split_rounds: int

    def __post_init__(self) -> None:
        positive = (
            self.rtol,
            self.atol_position_m,
            self.atol_covariance_m2,
            self.min_step_s,
            self.max_step_s,
            self.envelope_sigma,
            self.wind_tolerance_m_s,
            self.diffusivity_tolerance_m2_s,
        )
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("step limits, tolerances and probe radius must be positive and finite")
        if self.min_step_s > self.max_step_s or not 0 < self.split_fraction < 1:
            raise ValueError("step bounds must be ordered and split_fraction must be in (0, 1)")
        if min(self.max_steps, self.max_puffs, self.max_split_rounds) < 1:
            raise ValueError("step, puff and subdivision budgets must be positive")


@dataclass(frozen=True, slots=True)
class PuffDiagnostics:
    """Mass balance and numerical diagnostics for one output, not error bounds.

    The mass residual is active minus released mass. Below-plane mass is part
    of the active mass in free space and zero with reflection. The temporal
    ratio is the largest accepted local step-doubling error divided by its
    tolerance. The probe ratio is the largest sampled spatial variation divided
    by its tolerance, including trials that requested subdivision. Counters
    and maxima are cumulative. Variations between probes can go undetected.
    """

    released_mass_kg: float
    active_mass_kg: float
    mass_residual_kg: float
    below_ground_mass_kg: float
    max_step_error_ratio: float
    max_sampled_variation_ratio: float
    attempted_steps: int
    split_count: int


def simulate_puffs(
    releases: PuffReleases,
    output_times_s: Float64Vector,
    wind: Wind,
    diffusivity: Diffusivity,
    settings: PuffTransportSettings,
    *,
    boundary: Literal["free", "reflecting"] = "free",
    discontinuities_s: tuple[float, ...] = (),
) -> Iterator[tuple[GaussianPuffs, PuffDiagnostics]]:
    """Yield independent read-only fields and separate diagnostics, in output order.

    Times use one caller-chosen origin in SI seconds. Outputs are a finite,
    strictly increasing float64 vector. A release contributes starting at its
    declared time. Before the first release the field is empty. Advancing stops
    at releases, outputs and the finite, strictly increasing forcing breaks;
    at a break the forcing callable supplies the value on its right. Adding
    outputs changes the step partition and can change an estimate at a common
    time. Outputs are copied when iteration starts.

    Pure forcing callbacks take local Cartesian points `(N, 3)` in metres and
    a scalar time. Wind returns float64 velocity `(N, 3)` in m/s and its gradient
    `(N, 3, 3)` in 1/s (velocity component, coordinate derivative). Its trace must
    vanish. Diffusivity also takes original puff ages `(N,)` in seconds and returns
    symmetric PSD float64 tensors `(N, 3, 3)` in m²/s. For reflection the vertical
    wind vanishes, horizontal forcing is independent of height, and vertical
    diffusivity is spatially uniform and decoupled from horizontal diffusion.
    The simulation checks these assumptions at the locations it samples.

    Transport uses midpoint steps with the exact covariance update for frozen
    affine forcing. Spatial subdivision preserves the unreflected first two
    moments and mass, not the shape. Reflection never splits vertically. The
    represented kernels have full Gaussian tails (the probe radius is not a cutoff).

    Yields:
        The field and its diagnostics at each requested time. Later calls or
        failures do not change previously yielded fields.

    Raises:
        ValueError: Inputs or sampled forcing violate the documented contract.
        RuntimeError: Temporal resolution, precision or a budget is exhausted.
    """
    times = output_times_s.copy()
    if times.dtype != np.float64 or times.ndim != 1:
        raise ValueError("output times must be a float64 vector")
    breaks = np.array(discontinuities_s, dtype=np.float64)
    for vector in (times, breaks):
        if vector.ndim != 1 or not np.isfinite(vector).all() or np.any(vector[1:] <= vector[:-1]):
            raise ValueError(
                "output times and forcing breaks must be finite and strictly increasing"
            )
    validate_boundary(
        boundary, releases.centres_m, releases.covariances_m2, releases.masses_kg.size
    )
    if not times.size:
        return
    start = (
        min(float(times[0]), float(releases.release_times_s[0]))
        if releases.masses_kg.size
        else float(times[0])
    )
    events = np.unique(np.concatenate((times, releases.release_times_s, breaks)))
    evolution = _Evolution(start, releases, wind, diffusivity, settings, boundary)
    output = 0
    for event in events[(events >= start) & (events <= times[-1])]:
        evolution.advance(float(event))
        evolution.insert(float(event))
        evolution.resolve()
        if event == times[output]:
            yield evolution.snapshot()
            output += 1


@dataclass(frozen=True, slots=True, eq=False)
class _State:
    time: float
    releases: Float64Vector
    masses: Float64Vector
    centres: FloatDenseMatrix[np.float64]
    covariances: FloatCube[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class _Forcing:
    velocity: FloatDenseMatrix[np.float64]
    gradient: FloatCube[np.float64]
    diffusion: FloatCube[np.float64]


class _Unresolved(Exception):
    def __init__(
        self, indices: IndexVector, directions: FloatDenseMatrix[np.float64], ratio: float
    ):
        super().__init__(f"unresolved sampled forcing ratio={ratio}")
        self.indices = indices
        self.directions = directions


class _Evolution:
    def __init__(
        self,
        start: float,
        releases: PuffReleases,
        wind: Wind,
        diffusivity: Diffusivity,
        settings: PuffTransportSettings,
        boundary: Literal["free", "reflecting"],
    ) -> None:
        self.releases = releases
        self.wind = wind
        self.diffusivity = diffusivity
        self.settings = settings
        self.boundary = boundary
        self.state = _State(
            start,
            releases.release_times_s[:0],
            releases.masses_kg[:0],
            releases.centres_m[:0],
            releases.covariances_m2[:0],
        )
        self.inserted = self.attempts = self.splits = self.rounds = 0
        self.max_error = self.max_variation = 0.0

    def insert(self, event: float) -> None:
        end = int(np.searchsorted(self.releases.release_times_s, event, side="right"))
        if end == self.inserted:
            return
        state, releases = self.state, self.releases
        new = slice(self.inserted, end)
        if state.masses.size + end - self.inserted > self.settings.max_puffs:
            raise RuntimeError(f"release exceeds max_puffs at time={event}")
        self.state = _State(
            event,
            np.concatenate((state.releases, releases.release_times_s[new])),
            np.concatenate((state.masses, releases.masses_kg[new])),
            np.concatenate((state.centres, releases.centres_m[new])),
            np.concatenate((state.covariances, releases.covariances_m2[new])),
        )
        self.inserted = end

    def resolve(self) -> None:
        while self.state.masses.size:
            try:
                self.forcing(self.state)
            except _Unresolved as error:
                self.split(error)
            else:
                return

    def advance(self, event: float) -> None:
        if not self.state.masses.size:
            self.state = replace(self.state, time=event)
            return
        settings = self.settings
        while self.state.time < event:
            h = min(settings.max_step_s, event - self.state.time)
            floor = min(settings.min_step_s, h)
            while True:
                if self.attempts >= settings.max_steps:
                    raise RuntimeError(
                        f"step budget exhausted; last accepted time={self.state.time}"
                    )
                self.attempts += 1
                end = event if h == event - self.state.time else self.state.time + h
                try:
                    trial, ratio = self.trial(end)
                except _Unresolved as error:
                    self.split(error)
                    h = max(floor, h / 2)
                    continue
                except FloatingPointError, np.linalg.LinAlgError:
                    pass  # Loss of finite precision or definiteness is not an accepted step.
                else:
                    if ratio <= 1:
                        self.state, self.rounds = trial, 0
                        self.max_error = max(self.max_error, ratio)
                        break
                if h / 2 < floor:
                    raise RuntimeError(
                        f"minimum step exhausted; last accepted time={self.state.time}"
                    )
                h /= 2

    def trial(self, end: float) -> tuple[_State, float]:
        state = self.state
        middle = state.time + (end - state.time) / 2
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            forcing = self.forcing(state)
            full = self.midpoint(state, end, forcing)
            half = self.midpoint(state, middle, forcing)
            fine = self.midpoint(half, end, self.forcing(half))
            settings = self.settings
            position_scale = settings.atol_position_m + settings.rtol * np.linalg.norm(
                fine.centres - state.centres, axis=1
            )
            covariance_scale = settings.atol_covariance_m2 + settings.rtol * np.linalg.norm(
                fine.covariances, axis=(1, 2)
            )
            position_error = np.linalg.norm(fine.centres - full.centres, axis=1) / position_scale
            covariance_error = (
                np.linalg.norm(fine.covariances - full.covariances, axis=(1, 2)) / covariance_scale
            )
        return fine, float(max(position_error.max(), covariance_error.max())) / 3

    def midpoint(self, state: _State, end: float, start_forcing: _Forcing) -> _State:
        h = end - state.time
        time = state.time + h / 2
        if not state.time < time < end:
            raise RuntimeError(f"time resolution exhausted near time={state.time}")
        middle = replace(state, time=time, centres=state.centres + (h / 2) * start_forcing.velocity)
        forcing = self.forcing(middle)
        covariance = _affine_covariance(state.covariances, forcing, h)
        return replace(
            state, time=end, centres=state.centres + h * forcing.velocity, covariances=covariance
        )

    def forcing(self, state: _State) -> _Forcing:
        reflecting = self.boundary == "reflecting"
        values, axes = _principal_axes(state.covariances, reflecting)
        offsets = (axes * (self.settings.envelope_sigma * np.sqrt(values))[:, None, :]).swapaxes(
            1, 2
        )
        centre = state.centres[:, None, :]
        points = np.concatenate((centre, centre + offsets, centre - offsets), axis=1)
        if reflecting:
            points[:, :, 2] = np.abs(points[:, :, 2])
        ages = np.repeat(state.time - state.releases, 7)
        if not np.isfinite(points).all() or not np.isfinite(ages).all():
            raise FloatingPointError("nonfinite forcing coordinates or ages")
        count = len(ages)
        points_flat = points.reshape(-1, 3)
        points_flat.setflags(write=False)
        ages.setflags(write=False)
        u, a = self.wind(points_flat, state.time)
        k = self.diffusivity(points_flat, state.time, ages)
        _validate_forcing(count, u, a, k)
        u, a, k = u.reshape(-1, 7, 3), a.reshape(-1, 7, 3, 3), k.reshape(-1, 7, 3, 3)
        if reflecting:
            _validate_reflecting_forcing(u, a, k)
        predicted = u[:, :1] + np.einsum("pij,pqj->pqi", a[:, 0], points[:, 1:] - centre)
        residual = np.linalg.norm(u[:, 1:] - predicted, axis=2) / self.settings.wind_tolerance_m_s
        change = (
            np.linalg.norm(k[:, 1:] - k[:, :1], axis=(2, 3))
            / self.settings.diffusivity_tolerance_m2_s
        )
        ratios = np.maximum(residual, change)
        ratios = np.maximum(ratios[:, :3], ratios[:, 3:])
        ratio = float(ratios.max())
        self.max_variation = max(self.max_variation, ratio)
        bad = np.flatnonzero(ratios.max(axis=1) > 1)
        if bad.size:
            selected = np.argmax(ratios[bad], axis=1)
            raise _Unresolved(bad, axes[bad, :, selected], ratio)
        return _Forcing(u[:, 0].copy(), a[:, 0].copy(), k[:, 0].copy())

    def split(self, failure: _Unresolved) -> None:
        self.rounds += 1
        state, settings, bad = self.state, self.settings, failure.indices
        if (
            self.rounds > settings.max_split_rounds
            or state.masses.size + bad.size > settings.max_puffs
        ):
            raise RuntimeError(
                f"split budget exhausted; last accepted time={state.time}"
            ) from failure
        reflecting = self.boundary == "reflecting"
        values, axes = _principal_axes(state.covariances[bad], reflecting)
        if reflecting and np.any(failure.directions[:, 2] != 0):
            raise ValueError("reflecting forcing has unresolved vertical variation") from failure
        overlap = np.abs(np.einsum("pij,pi->pj", axes, failure.directions))
        index = np.argmax(overlap, axis=1)
        rows = np.arange(bad.size)
        offset = (
            axes[rows, :, index] * np.sqrt(settings.split_fraction * values[rows, index])[:, None]
        )
        child = state.covariances[bad] - np.einsum("pi,pj->pij", offset, offset)
        halves = state.masses[bad] / 2
        if np.any(halves <= 0) or not np.array_equal(halves * 2, state.masses[bad]):
            raise RuntimeError(
                f"subdivision cannot conserve mass at time={state.time}"
            ) from failure
        try:
            np.linalg.cholesky(child)
        except np.linalg.LinAlgError as error:
            raise RuntimeError(
                f"subdivision lost covariance definiteness at time={state.time}"
            ) from error
        keep = np.ones(state.masses.shape, dtype=np.bool_)
        keep[bad] = False
        self.state = _State(
            state.time,
            np.concatenate((state.releases[keep], state.releases[bad], state.releases[bad])),
            np.concatenate((state.masses[keep], halves, halves)),
            np.concatenate(
                (state.centres[keep], state.centres[bad] + offset, state.centres[bad] - offset)
            ),
            np.concatenate((state.covariances[keep], child, child)),
        )
        self.splits += bad.size

    def snapshot(self) -> tuple[GaussianPuffs, PuffDiagnostics]:
        state = self.state
        field = GaussianPuffs(
            state.time, state.masses, state.centres, state.covariances, self.boundary
        )
        mass = float(state.masses.sum())
        released = float(self.releases.masses_kg[: self.inserted].sum())
        below = (
            0.0
            if self.boundary == "reflecting"
            else float(
                state.masses @ ndtr(-state.centres[:, 2] / np.sqrt(state.covariances[:, 2, 2]))
            )
        )
        return field, PuffDiagnostics(
            released,
            mass,
            mass - released,
            below,
            self.max_error,
            self.max_variation,
            self.attempts,
            self.splits,
        )


def _principal_axes(
    covariance: FloatCube[np.float64],
    reflecting: bool,
) -> tuple[FloatDenseMatrix[np.float64], FloatCube[np.float64]]:
    if not reflecting:
        values, axes = np.linalg.eigh(covariance)
        return values, axes
    axes = np.zeros_like(covariance)
    values = np.empty(covariance.shape[:2], dtype=np.float64)
    horizontal, basis = np.linalg.eigh(covariance[:, :2, :2])
    values[:, :2], values[:, 2] = horizontal, covariance[:, 2, 2]
    axes[:, :2, :2], axes[:, 2, 2] = basis, 1
    return values, axes


def _affine_covariance(
    covariance: FloatCube[np.float64],
    forcing: _Forcing,
    h: float,
) -> FloatCube[np.float64]:
    # The upper blocks give the affine transition and diffusion integral for
    # dΣ/dt = AΣ + ΣAᵀ + 2K with A and K frozen at the temporal midpoint.
    a, k = forcing.gradient, forcing.diffusion
    block = np.zeros((len(a), 6, 6), dtype=np.float64)
    block[:, :3, :3], block[:, :3, 3:], block[:, 3:, 3:] = a, 2 * k, -a.swapaxes(1, 2)
    exponential = expm(h * block)
    f = exponential[:, :3, :3]
    result = (f @ covariance + exponential[:, :3, 3:]) @ f.swapaxes(1, 2)
    result = result / 2 + result.swapaxes(1, 2) / 2
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite affine covariance update")
    np.linalg.cholesky(result)
    return result


def _validate_forcing(
    n: int,
    u: FloatDenseMatrix[np.float64],
    a: FloatCube[np.float64],
    k: FloatCube[np.float64],
) -> None:
    for samples, shape in ((u, (n, 3)), (a, (n, 3, 3)), (k, (n, 3, 3))):
        if samples.dtype != np.float64 or samples.shape != shape or not np.isfinite(samples).all():
            raise ValueError("forcing samples must be finite float64 with the declared shapes")
    if not np.allclose(np.trace(a, axis1=1, axis2=2), 0, atol=1e-12, rtol=0):
        raise ValueError("wind gradient must be locally incompressible")
    if not np.array_equal(k, k.swapaxes(1, 2)):
        raise ValueError("diffusivity must be symmetric")
    scale = np.max(np.abs(k), axis=(1, 2))
    normalized = k / np.where(scale > 0, scale, 1)[:, None, None]
    tolerance = 3 * np.finfo(np.float64).eps * np.max(np.sum(np.abs(normalized), axis=2), axis=1)
    if np.any(np.linalg.eigvalsh(normalized)[:, 0] < -tolerance):
        raise ValueError("diffusivity must be positive semidefinite")


def _validate_reflecting_forcing(
    u: FloatCube[np.float64],
    a: np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]],
    k: np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]],
) -> None:
    if np.any(u[:, :, 2] != 0) or np.any(a[:, :, 2, :] != 0) or np.any(a[:, :, :, 2] != 0):
        raise ValueError("reflecting wind must be horizontal and independent of height")
    if np.any(k[:, :, :2, 2] != 0) or not np.allclose(
        k[:, :, 2, 2], k[0, 0, 2, 2], rtol=1e-12, atol=0
    ):
        raise ValueError("reflecting vertical diffusivity must be spatially uniform and separable")
    for index in (3, 6):  # Positive and negative vertical probes.
        if not np.allclose(u[:, index], u[:, 0], rtol=1e-12, atol=0):
            raise ValueError("reflecting wind must be independent of height")
        if not np.allclose(k[:, index, :2, :2], k[:, 0, :2, :2], rtol=1e-12, atol=0):
            raise ValueError("reflecting horizontal diffusivity must be independent of height")
