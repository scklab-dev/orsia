"""Integrate one reusable GCRS orbit arc."""

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Literal

from orsia_foundations.time import validate_times
from orsia_geometry.orbit.propagation.satkit_backend import integrate_arc, required_eop_interval

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from numpy.typing import NDArray

    from orsia_foundations.time import TimeInterval
    from orsia_geometry.frames import CartesianStates

__all__ = ["NumericalPropagator"]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class NumericalPropagator:
    """Integrate a single GCRS state at the beginning of a closed validity interval.

    The force model is EGM96 Earth gravity, with optional solar and lunar
    gravity. Drag, radiation pressure, tides and relativity are not modelled.
    The active Earth orientation table must cover the padded integration arc;
    deciding whether to accept predicted values is the caller's responsibility.
    """

    frame: ClassVar[Literal["GCRS"]] = "GCRS"
    validity: TimeInterval
    evaluate_arc: Callable[[NDArray[np.float64]], CartesianStates] = field(repr=False)

    def __init__(
        self,
        initial_state: CartesianStates,
        validity: TimeInterval,
        *,
        gravity_degree: int = 4,
        gravity_order: int | None = None,
        use_sun_gravity: bool = True,
        use_moon_gravity: bool = True,
        abs_error: float = 1e-6,
        rel_error: float = 1e-12,
    ) -> None:
        """Validate the inputs, check coverage and integrate once.

        EGM96 degree and order are integers with 0 <= order <= degree <= 70.
        An omitted order uses the degree. Both tolerances must be finite and
        positive: the absolute tolerance applies in the units of each state
        component (m or m/s), and the relative tolerance is dimensionless.
        These control local integration error, not physical accuracy.

        Raises:
            ValueError: Invalid initial state, time support or force settings.
            RuntimeError: Required data are unavailable or integration failed.
        """
        if (
            initial_state.frame != "GCRS"
            or initial_state.epoch != validity.epoch
            or initial_state.times_s.size != 1
            or initial_state.times_s[0] != validity.start_s
        ):
            raise ValueError("initial state must be one GCRS state at the validity start and epoch")
        if not initial_state.positions_m[0].any():
            raise ValueError("initial position must not be at the Earth's centre")
        order = gravity_degree if gravity_order is None else gravity_order
        if (
            not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (gravity_degree, order)
            )
            or not 0 <= order <= gravity_degree <= 70
        ):
            raise ValueError(
                "EGM96 requires integer degree and order with 0 <= order <= degree <= 70"
            )
        if not isinstance(use_sun_gravity, bool) or not isinstance(use_moon_gravity, bool):
            raise ValueError("Sun and Moon gravity switches must be boolean")
        if not all(isfinite(value) and value > 0 for value in (abs_error, rel_error)):
            raise ValueError("integration tolerances must be finite and positive")

        evaluate_arc = integrate_arc(
            initial_state,
            validity,
            gravity_degree=gravity_degree,
            gravity_order=order,
            use_sun_gravity=use_sun_gravity,
            use_moon_gravity=use_moon_gravity,
            abs_error=abs_error,
            rel_error=rel_error,
        )
        object.__setattr__(self, "validity", validity)
        object.__setattr__(self, "evaluate_arc", evaluate_arc)

    @staticmethod
    def required_eop_interval(validity: TimeInterval) -> TimeInterval:
        """Return the closed EOP interval required for the arc, without reading data.

        Returns:
            The interval `[start_s - 240, stop_s + 7560]` in elapsed SI seconds
            from `validity.epoch`. The margin includes frame precomputations but
            adds no output support.

        Raises:
            ValueError: The arc duration is not finite and strictly positive.
        """
        return required_eop_interval(validity)

    def __call__(self, times_s: NDArray[np.float64]) -> CartesianStates:
        """Interpolate GCRS states without re-integrating or consulting EOPs.

        Supply a finite float64 vector of elapsed SI seconds from the arc epoch.
        Both validity endpoints are supported. Dates are rounded to the engine's
        microsecond resolution.

        Returns:
            Independent state snapshots in request order, including repetitions
            and empty requests.
        Raises:
            ValueError: Invalid time array or unsupported dates.
            RuntimeError: The engine could not interpolate the arc.
        """
        validate_times(times_s, self.validity)
        return self.evaluate_arc(times_s)
