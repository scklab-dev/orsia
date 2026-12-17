"""Check supplied platform slews and tracking laws over closed time intervals."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from orsia_foundations.time import TimeInterval
from orsia_geometry.frames import frame_rotations

from .pointing import Nadir
from .pose import OpticalMount

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from orsia_foundations.pose import Rotation3

    from .pose import AttitudeAt, Platform

_BODY = OpticalMount(np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))


@dataclass(frozen=True, slots=True, eq=False)
class PlatformState:
    """Available state at one instant.

    Attributes:
        epoch: UTC origin.
        time_s: Elapsed SI seconds.
        body_to_gcrs: Owned read-only float64 (3,3) rotation.
        rate_rad_s: Body angular velocity relative to GCRS in body XYZ.
        settled: Stabilization attested for the current law.
    """

    epoch: datetime
    time_s: float
    body_to_gcrs: Rotation3
    rate_rad_s: tuple[float, float, float]
    settled: bool

    def __post_init__(self):
        TimeInterval(self.epoch, self.time_s, self.time_s)
        rotation = OpticalMount(_BODY.offset_p_m, self.body_to_gcrs).optical_to_platform
        object.__setattr__(self, "body_to_gcrs", rotation)
        object.__setattr__(self, "rate_rad_s", tuple(self.rate_rad_s))
        if len(self.rate_rad_s) != 3 or not all(map(isfinite, self.rate_rad_s)):
            raise ValueError("require finite body rates")


@dataclass(frozen=True, slots=True)
class Slew:
    """A commanded transition from availability until tracking begins.

    Attributes:
        end_s: Join time in elapsed SI seconds.
        attitude: Platform-to-trajectory rotation law, as for Platform.
    """

    end_s: float
    attitude: AttitudeAt


@dataclass(frozen=True, slots=True)
class MotionBounds:
    """Guaranteed enclosure over one complete phase, with the axes of PlatformAgility.

    Attributes:
        angle_min_rad: Lower bounds on relative roll, pitch and yaw.
        angle_max_rad: Corresponding upper bounds.
        max_rate_rad_s: Upper bounds on absolute body rates relative to GCRS.
        max_acceleration_rad_s2: Upper bounds on absolute accelerations.
    """

    angle_min_rad: tuple[float, float, float]
    angle_max_rad: tuple[float, float, float]
    max_rate_rad_s: tuple[float, float, float]
    max_acceleration_rad_s2: tuple[float, float, float]

    def __post_init__(self):
        _validate_limits(self)


@dataclass(frozen=True, slots=True)
class MotionProfile:
    """Kinematics of one specific commanded law over the requested interval.

    Attributes:
        derivatives: At elapsed SI seconds, return GCRS angular rate and
            acceleration in body XYZ (rad/s and rad/s²), including endpoints.
        times_s: Interior regime boundaries, extrema or additional samples.
        exhaustive: Model guarantees continuous attitude and rate and all
            extrema of relative angles, rates and accelerations, including
            one-sided limits. False for sampled evidence alone.
        bounds: Guaranteed enclosure for the whole interval, if available.
    """

    derivatives: Callable[[float], tuple[tuple[float, float, float], tuple[float, float, float]]]
    times_s: tuple[float, ...] = ()
    exhaustive: bool = False
    bounds: MotionBounds | None = None


@dataclass(frozen=True, slots=True)
class PlatformAgility:
    """Inclusive limits and optional stable command models.

    Attributes:
        angle_min_rad: Minimum roll, pitch, yaw relative to simultaneous nadir.
        angle_max_rad: Corresponding maxima (intrinsic ZYX, radians).
        max_rate_rad_s: Absolute GCRS angular rates in body XYZ.
        max_acceleration_rad_s2: Absolute GCRS angular accelerations in body XYZ.
        settling_time_s: Required tracking duration after the slew.
        profile: Exact law and phase interval to kinematics, if available.
        transition: Supplied slew for initial state, destination and first
            integration time, or None to continue the law without a slew.
    """

    angle_min_rad: tuple[float, float, float]
    angle_max_rad: tuple[float, float, float]
    max_rate_rad_s: tuple[float, float, float]
    max_acceleration_rad_s2: tuple[float, float, float]
    settling_time_s: float
    profile: Callable[[Platform, TimeInterval], MotionProfile | None] | None = None
    transition: Callable[[PlatformState, Platform, float], Slew | None] | None = None

    def __post_init__(self):
        _validate_limits(self)
        if not 0 <= self.settling_time_s < np.inf:
            raise ValueError("invalid settling time")


@dataclass(frozen=True, slots=True)
class PlatformCheck:
    """Decision for a command, including idle time before integration.

    Attributes:
        status: Passed only with complete evidence.
        reason: First violation or missing guarantee, if any.
        final_state: Chainable state at last integration end on success.
        phases: Ordered interval and nominal platform pairs for replay.
    """

    status: Literal["passed", "failed", "unverified"]
    reason: str | None
    final_state: PlatformState | None = None
    phases: tuple[tuple[TimeInterval, Platform], ...] = ()


def check_platform(
    platform: Platform, initial: PlatformState | None, integrations: TimeInterval | None
) -> PlatformCheck:
    """Check `platform` from `initial` through the span of `integrations`.

    Returns:
        A tri-state decision. A missing transition or model leaves the command
        unverified. A demonstrated violation takes precedence.
    Raises:
        ValueError: Incompatible epochs or malformed model data.
    """
    if integrations is None:
        return PlatformCheck("unverified", "empty command")
    law = replace(platform, jitter=None)
    limits = law.agility
    if limits is None:
        return PlatformCheck("unverified", f"missing agility over {integrations}")
    first = integrations.start_s
    if initial is None:
        status, reason, _, _ = _phase(law, integrations, "tracking")
        return PlatformCheck(
            "failed" if status == "failed" else "unverified", reason or "missing initial state"
        )
    if initial.epoch != integrations.epoch:
        raise ValueError("initial state epoch mismatch")
    if initial.time_s > first:
        return PlatformCheck(
            "failed", f"available at {initial.time_s} s after integration at {first} s"
        )
    slew = limits.transition(initial, law, first) if limits.transition else None
    join = initial.time_s if slew is None else slew.end_s
    if not initial.time_s <= join <= first:
        return PlatformCheck("failed", f"slew ends at {join} s outside [{initial.time_s}, {first}]")
    if (slew is not None or not initial.settled) and first - join < limits.settling_time_s:
        return PlatformCheck(
            "failed", f"settling at {first} s: {first - join} s < {limits.settling_time_s} s"
        )
    phases = []
    if slew is not None:
        phases.append(
            (
                TimeInterval(initial.epoch, initial.time_s, join),
                replace(law, pointing=None, attitude=slew.attitude),
            )
        )
    phases.append((TimeInterval(initial.epoch, join, integrations.stop_s), law))
    return _chain(initial, tuple(phases), slew is not None)


def _chain(initial, phases, has_slew):
    previous = initial
    missing = None
    for interval, law in phases:
        phase = "tracking" if law is phases[-1][1] else "slew"
        status, reason, start, end = _phase(law, interval, phase)
        if status == "failed":
            return PlatformCheck("failed", reason)
        if previous is not None and start is not None and not _matches(previous, start):
            if has_slew:
                return PlatformCheck(
                    "failed", f"{phase} attitude or rate mismatch at {interval.start_s} s"
                )
            missing = f"missing transition at {interval.start_s} s"
        missing = missing or reason
        previous = end
    if missing:
        return PlatformCheck("unverified", missing)
    return PlatformCheck("passed", None, previous, phases)


def _matches(a, b):
    return np.allclose(a.body_to_gcrs, b.body_to_gcrs, rtol=0, atol=1e-12) and np.allclose(
        a.rate_rad_s, b.rate_rad_s, rtol=0, atol=1e-12
    )


def _phase(law, interval, name):
    limits = law.agility
    if not law.validity.contains(interval):
        return "unverified", f"{name} outside validity: {interval}", None, None
    profile = limits.profile(law, interval) if limits.profile else None
    interior = profile.times_s if profile else ()
    if not all(interval.contains_time(t) for t in interior):
        raise ValueError("extremum outside phase")
    times = np.unique(np.array([interval.start_s, *interior, interval.stop_s], dtype=np.float64))
    _, axes = law.optical_pose(_BODY).evaluate(times)
    _, nadir = replace(law, pointing=Nadir(), attitude=None).optical_pose(_BODY).evaluate(times)
    angles = Rotation.from_matrix(nadir.transpose(0, 2, 1) @ axes).as_euler("ZYX")[:, ::-1]
    if isinstance(law.pointing, Nadir):
        angles.fill(0)
    rates = []
    for i, t in enumerate(times):
        violation = _outside(angles[i], limits.angle_min_rad, limits.angle_max_rad, "angle")
        if profile:
            rate, acc = profile.derivatives(float(t))
            rates.append(tuple(rate))
            for values, bounds, label in (
                (rate, limits.max_rate_rad_s, "rate"),
                (acc, limits.max_acceleration_rad_s2, "acceleration"),
            ):
                violation = violation or _outside(values, [-v for v in bounds], bounds, label)
        if violation:
            return "failed", f"{name} at {t} s: {violation}", None, None
    if not profile:
        return "unverified", f"{name} missing derivatives over {interval}", None, None
    rotations = (
        frame_rotations(times[[0, -1]], validity=law.validity, from_frame="ITRF", to_frame="GCRS")
        @ axes[[0, -1]]
    )
    endpoints = [
        PlatformState(interval.epoch, float(times[i]), rotations[i], rates[i], True)
        for i in (0, -1)
    ]
    if (
        not profile.exhaustive
        and interval.start_s != interval.stop_s
        and not _enclosed(profile.bounds, limits)
    ):
        return "unverified", f"{name} missing extrema over {interval}", *endpoints
    return "passed", None, *endpoints


def _outside(values, lower, upper, label):
    for axis, value, a, b in zip("XYZ", values, lower, upper, strict=True):
        if not isfinite(value):
            raise ValueError("nonfinite motion")
        if not a <= value <= b:
            return f"{label} {axis} = {value} outside [{a}, {b}]"
    return None


def _validate_limits(limits):
    for name in ("angle_min_rad", "angle_max_rad", "max_rate_rad_s", "max_acceleration_rad_s2"):
        values = tuple(getattr(limits, name))
        if len(values) != 3 or not all(map(isfinite, values)):
            raise ValueError("require finite XYZ limits")
        object.__setattr__(limits, name, values)
    if (
        any(a > b for a, b in zip(limits.angle_min_rad, limits.angle_max_rad, strict=True))
        or min(*limits.max_rate_rad_s, *limits.max_acceleration_rad_s2) < 0
    ):
        raise ValueError("invalid angle or derivative limits")


def _enclosed(bounds, limits):
    if bounds is None:
        return False
    for name in ("angle_min_rad", "angle_max_rad", "max_rate_rad_s", "max_acceleration_rad_s2"):
        for value, limit in zip(getattr(bounds, name), getattr(limits, name), strict=True):
            within = value >= limit if name == "angle_min_rad" else value <= limit
            if not within:
                return False
    return True
