"""Define incident pupil radiance and the spectral support of tabulated fields."""

from dataclasses import dataclass
from enum import IntEnum
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np

from .grid import SpectralCoordinate
from .precision import require_float_dtype
from .time import validate_utc_epoch

if TYPE_CHECKING:
    from datetime import datetime

    from .arrays import FloatVector
    from .pose import EarthFrame, OpticalFrame, PoseTrack, Vector3


class RadianceStatus(IntEnum):
    """Reason a field could not compute all samples of an incident spectrum."""

    OUTSIDE_SPECTRAL_SUPPORT = 1
    OUTSIDE_SPATIOTEMPORAL_SUPPORT = 2
    MISSING_ATMOSPHERE = 3
    MISSING_SURFACE = 4
    UNKNOWN_ILLUMINATION = 5
    MISSING_IRRADIANCE = 6
    UNKNOWN = 7


class PredictionStatus(IntEnum):
    """Availability and failure codes for individual measurement predictions."""

    VALID = 0
    OUTSIDE_RESPONSE = 1
    MISSING_POSE = 2
    MISSING_CHARACTERIZATION = 3
    MISSING_FIELD = 4
    OUTSIDE_MODEL = 5
    UNAVAILABLE = 6


@dataclass(frozen=True, slots=True, eq=False)
class PupilRay:
    """ITRF origin in metres and a unit direction from the pupil towards the scene.

    Both vectors are read-only `float64` snapshots of shape `(3,)`.
    """

    origin_m: Vector3
    unit_direction: Vector3
    earth_frame: EarthFrame

    def __post_init__(self) -> None:
        if self.earth_frame != "ITRF":
            raise ValueError("pupil rays require the ITRF earth frame")
        for name in ("origin_m", "unit_direction"):
            vector = getattr(self, name)
            if vector.dtype != np.float64 or vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError("pupil ray vectors must be finite float64 arrays of shape (3,)")
            object.__setattr__(self, name, _snapshot(vector))
        if not np.isclose(np.linalg.norm(self.unit_direction), 1.0, rtol=0, atol=1e-10):
            raise ValueError("pupil ray must have a unit direction")


class PointwisePupilRadiance(Protocol):
    """Provide incident spectral radiance at requested vacuum wavelengths."""

    def spectrum(
        self, ray: PupilRay, t_s: float, lambda_nm: FloatVector
    ) -> FloatVector | RadianceStatus:
        """Compute at the supplied ray and elapsed time in the common UTC epoch.

        Returns:
            Densities in W m^-2 sr^-1 nm^-1 at the finite positive wavelengths, in query
            order including repeats, or one status if the full request is unavailable.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class RadianceSegment:
    """Linear density on a closed interval in the enclosing table's spectral coordinate.

    Retains independent read-only snapshots, preserving each array's float precision.
    """

    points: FloatVector
    density: FloatVector

    def __post_init__(self) -> None:
        points, density = self.points, self.density
        require_float_dtype(points.dtype)
        require_float_dtype(density.dtype)
        if (
            points.ndim != 1
            or points.size < 2
            or not np.isfinite(points).all()
            or points[0] <= 0
            or np.any(points[1:] <= points[:-1])
        ):
            raise ValueError("spectral points must be finite, positive and strictly increasing")
        if density.shape != points.shape or not (np.isfinite(density) & (density >= 0)).all():
            raise ValueError(
                "spectral densities must be finite, nonnegative and aligned with points"
            )
        object.__setattr__(self, "points", _snapshot(points))
        object.__setattr__(self, "density", _snapshot(density))


@dataclass(frozen=True, slots=True, eq=False)
class TabulatedRadianceSpectrum:
    """Ordered nonempty radiance segments in nm or cm^-1, with no interpolation across gaps.

    Adjacent segments can share a boundary with distinct one-sided values. The coordinate
    sets the denominator of the spectral radiance density in W m^-2 sr^-1 per unit.
    """

    coordinate: SpectralCoordinate
    segments: tuple[RadianceSegment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate, SpectralCoordinate):
            raise ValueError("a radiance table requires a spectral coordinate")
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("a radiance table requires at least one segment")
        for left, right in pairwise(segments):
            if np.float64(right.points[0]) < np.float64(left.points[-1]):
                raise ValueError("radiance segments must be ordered without positive-width overlap")
        object.__setattr__(self, "segments", segments)


@runtime_checkable
class TabulatedPupilRadiance(Protocol):
    """Provide a native spectral table without evaluating on a requested spectral grid."""

    def tabulated_spectrum(
        self, ray: PupilRay, t_s: float
    ) -> TabulatedRadianceSpectrum | Literal["zero"] | RadianceStatus:
        """Compute at the supplied ray and elapsed time in the common UTC epoch.

        Returns:
            The native table, `"zero"` for established zero at all wavelengths, or a status
            if a spectrum is unavailable. A missing portion of a table is not zero.
        """
        ...


type PupilRadiance = PointwisePupilRadiance | TabulatedPupilRadiance


@runtime_checkable
class HasRadianceTerms(Protocol):
    """Expose the additive contributions of a pointwise field for spectral integration.

    The nonempty tuple contains the original fields, without nested sums. All use
    the same ray and time. The enclosing field declares their combined time breaks.
    """

    @property
    def radiance_terms(self) -> tuple[PupilRadiance, ...]:
        """Return the contributions in evaluation order, preserving native tables."""
        ...


@dataclass(frozen=True, slots=True)
class PupilTimeBreaks:
    """Shared time coordinate and declared temporal breaks of a pupil field.

    Attributes:
        epoch: Timezone-aware UTC origin for the field's elapsed SI seconds.
        times_s: Finite, strictly increasing break times. Each marks a change of
            temporal law or support. An empty tuple declares only the epoch.

    These are breaks at fixed times, independent of the ray. A moving footprint
    crossing a static map boundary does not create a break in this contract.

    Raises:
        ValueError: The epoch is not UTC or the break times are invalid.
    """

    epoch: datetime
    times_s: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        validate_utc_epoch(self.epoch)
        times = tuple(float(t) for t in self.times_s)
        if not all(map(isfinite, times)) or any(a >= b for a, b in pairwise(times)):
            raise ValueError("pupil time breaks must be finite and strictly increasing")
        object.__setattr__(self, "times_s", times)


@runtime_checkable
class HasPupilTimeBreaks(Protocol):
    """Optional timing metadata for either representation of `PupilRadiance`."""

    @property
    def time_breaks(self) -> PupilTimeBreaks | None:
        """Return the field's time metadata, or None to use the caller's epoch."""
        ...


def pupil_ray(
    pose: PoseTrack,
    direction_i: Vector3,
    t_s: float,
    *,
    optical_frame: OpticalFrame,
    epoch: datetime,
) -> PupilRay:
    """Transform a unit optical direction to a pupil ray at the declared epoch.

    Returns:
        The pupil origin and direction in ITRF at `t_s` elapsed SI seconds.
    Raises:
        ValueError: The frames or epochs disagree, the direction is invalid, or the time is
            outside the closed pose interval.
    """
    if optical_frame is not pose.optical_frame or pose.earth_frame != "ITRF":
        raise ValueError("the ray and pose must use the same optical frame and ITRF")
    if epoch != pose.validity.epoch:
        raise ValueError("the ray and pose must use the same UTC epoch")
    if not pose.validity.contains_time(t_s):
        raise ValueError("time must lie in the closed pose interval")
    if direction_i.dtype != np.float64 or direction_i.shape != (3,):
        raise ValueError("optical directions must be float64 vectors of shape (3,)")
    origin, rotation = pose.at(t_s)
    return PupilRay(origin, rotation @ direction_i, pose.earth_frame)


def _snapshot[A: np.ndarray](array: A) -> A:
    retained = array.copy(order="C")
    retained.flags.writeable = False
    return retained
