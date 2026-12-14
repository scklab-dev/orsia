"""Describe physical state coordinates and the model supplied by the caller."""

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.precision import require_float_dtype

if TYPE_CHECKING:
    from collections.abc import Callable

    from orsia_foundations.arrays import FloatDenseMatrix, FloatVector

type Predict = Callable[[FloatVector], tuple[FloatVector, FloatDenseMatrix] | None]


@dataclass(frozen=True, slots=True)
class StateParameter:
    """One physical state coordinate with its numerical scale and optional bounds.

    `name` is only a display label. Bounds and scale are in the declared physical unit.
    """

    unit: str
    scale: float
    lower: float | None = None
    upper: float | None = None
    name: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("a state parameter requires a nonempty unit")
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("parameter scale must be finite and positive")
        if any(bound is not None and not isfinite(bound) for bound in (self.lower, self.upper)):
            raise ValueError("parameter bounds must be finite when provided")
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            raise ValueError("the lower bound must be strictly below the upper bound")


@dataclass(frozen=True, slots=True, eq=False)
class StatePrior:
    """A quadratic prior with both arrays in physical state coordinates.

    `reference` is `(P,)` and `precision_root` is `(K,P)`. The prior may constrain
    fewer than P directions. Both inputs are held as independent read-only snapshots.
    """

    reference: FloatVector
    precision_root: FloatDenseMatrix

    def __post_init__(self) -> None:
        state, root = self.reference, self.precision_root
        require_float_dtype(state.dtype)
        require_float_dtype(root.dtype)
        if state.ndim != 1 or root.ndim != 2 or root.shape[1] != state.size:
            raise ValueError("prior state and precision root must align on their state axes")
        if not np.isfinite(state).all() or not np.isfinite(root).all():
            raise ValueError("prior state and precision root must be finite")
        for name, array in (("reference", state), ("precision_root", root)):
            retained = array.copy(order="C")
            retained.flags.writeable = False
            object.__setattr__(self, name, retained)
