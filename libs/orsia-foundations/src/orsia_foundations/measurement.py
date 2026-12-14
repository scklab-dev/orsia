"""Share C-order measurement spaces and prediction interfaces."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .arrays import FloatVector, MaskVector, UInt8Vector
    from .indexing import Positions
    from .radiometry import PupilRadiance


@dataclass(frozen=True, slots=True)
class MeasurementSpace:
    """Ordered axes, shape, physical quantity and canonical unit of measurements."""

    axis_names: tuple[str, ...]
    shape: tuple[int, ...]
    quantity: str
    unit: str

    def __post_init__(self) -> None:
        axes, shape = tuple(self.axis_names), tuple(self.shape)
        if len(axes) != len(shape) or any(type(size) is not int or size < 0 for size in shape):
            raise ValueError("measurement shape must have one nonnegative size per axis")
        if any(
            not isinstance(label, str) or not label for label in (*axes, self.quantity, self.unit)
        ):
            raise ValueError("axis names, quantity and unit must be nonempty strings")
        object.__setattr__(self, "axis_names", axes)
        object.__setattr__(self, "shape", shape)


class MeasurementResponse(Protocol):
    """Predict an established measurement operator from incident pupil radiance."""

    @property
    def space(self) -> MeasurementSpace:
        """The space of the full output before selecting any positions."""
        ...

    @property
    def domain(self) -> MaskVector:
        """Read-only mask of available response rows on the full C-order axis."""
        ...

    def predict(
        self, field: PupilRadiance, positions: Positions | None = None
    ) -> tuple[FloatVector, UInt8Vector]:
        """Predict on the requested positions, or all positions in C order by default.

        Returns:
            Aligned vectors of values and `PredictionStatus` codes in request order.
            Code `VALID` implies a finite value.
        """
        ...
