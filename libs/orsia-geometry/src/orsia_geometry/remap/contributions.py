"""Terms in linear combinations of source values, addressed by index or ID."""

from dataclasses import dataclass
from math import isfinite
from operator import index


@dataclass(frozen=True, slots=True)
class IdentifiedContribution:
    """Describe one source value addressed by ID in a linear spatial combination.

    Attributes:
        source_id: ID assigned by the caller's source data, independent of array position.
        coefficient: Finite nonzero signed dimensionless processing coefficient.
        overlap_m2: Positive planar intersection area in m² if computed, otherwise `None`.
    """

    source_id: int
    coefficient: float
    overlap_m2: float | None = None

    def __post_init__(self) -> None:
        _check_contribution(self.coefficient, self.overlap_m2)


@dataclass(frozen=True, slots=True)
class IndexedContribution:
    """Describe one source array element in a linear spatial combination.

    Attributes:
        source_index: Nonnegative flat index into the source values in C order.
        coefficient: Finite nonzero signed dimensionless processing coefficient.
        overlap_m2: Positive planar intersection area in m² if computed, otherwise `None`.
    """

    source_index: int
    coefficient: float
    overlap_m2: float | None = None

    def __post_init__(self) -> None:
        position = index(self.source_index)
        if position < 0:
            raise ValueError("source index must be nonnegative")
        object.__setattr__(self, "source_index", position)
        _check_contribution(self.coefficient, self.overlap_m2)


def _check_contribution(coefficient: float, area: float | None) -> None:
    if not isfinite(coefficient) or coefficient == 0:
        raise ValueError("a spatial coefficient must be finite and nonzero")
    if area is not None and (not isfinite(area) or area <= 0):
        raise ValueError("overlap area must be finite and positive when supplied")
