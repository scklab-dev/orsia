"""Evaluate SGP4 in its native Earth-centred TEME frame."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

from orsia_geometry.orbit.propagation.satkit_backend import prepare_sgp4

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from numpy.typing import NDArray

    from orsia_foundations.time import TimeInterval
    from orsia_geometry.frames import CartesianStates
    from orsia_geometry.orbit.elements import SGP4MeanElements

__all__ = ["SGP4Propagator"]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class SGP4Propagator:
    """Propagate scalar GP mean elements with WGS72/AFSPC, without Earth orientation data.

    Attributes:
        elements: Mean elements at the element epoch.
        validity: Closed query interval. Its UTC epoch can differ from the
            element epoch. Elapsed SI seconds include leap seconds.
        evaluate: Prepared evaluator used when calling the propagator.

    Raises:
        ValueError: The elements or epoch cannot initialise SGP4.
    """

    elements: SGP4MeanElements
    frame: ClassVar[Literal["TEME"]] = "TEME"
    validity: TimeInterval
    evaluate: Callable[[NDArray[np.float64]], CartesianStates] = field(repr=False)

    def __init__(self, elements: SGP4MeanElements, validity: TimeInterval) -> None:
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "validity", validity)
        object.__setattr__(self, "evaluate", prepare_sgp4(elements, validity))

    def __call__(self, times_s: NDArray[np.float64]) -> CartesianStates:
        """Propagate at elapsed times in the caller-selected interval.

        Args:
            times_s: Float64 vector of elapsed SI seconds from the validity epoch.
        Returns:
            Native TEME states in request order, including repetitions.
        Raises:
            ValueError: Unsupported times or failed SGP4 propagation.
        """
        return self.evaluate(times_s)
