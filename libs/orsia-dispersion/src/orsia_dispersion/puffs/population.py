"""Validate and retain an instantaneous Gaussian puff field."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector, FloatCube, FloatDenseMatrix


@dataclass(frozen=True, slots=True, eq=False)
class GaussianPuffs:
    """Independent read-only float64 snapshots of a Gaussian mixture at `time_s` seconds.

    `masses_kg` has shape `(P,)` and contains positive masses. `centres_m` has
    shape `(P, 3)`, in local Cartesian order `(x, y, z)`. SPD `covariances_m2`
    have shape `(P, 3, 3)` in the same coordinate basis. An empty field is valid.
    Reflection at `z = 0` requires nonnegative source altitudes and covariance
    that separates the horizontal and vertical coordinates.
    """

    time_s: float
    masses_kg: Float64Vector
    centres_m: FloatDenseMatrix[np.float64]
    covariances_m2: FloatCube[np.float64]
    boundary: Literal["free", "reflecting"] = "free"

    def __post_init__(self) -> None:
        if not isfinite(self.time_s):
            raise ValueError("puff time must be finite")
        validate_boundary(self.boundary, self.centres_m, self.covariances_m2, self.masses_kg.size)
        _retain_population(self)


@dataclass(frozen=True, slots=True, eq=False)
class PuffReleases:
    """Finite releases with the same spatial arrays and units as `GaussianPuffs`.

    `release_times_s` is a nondecreasing float64 vector in the same elapsed SI
    seconds as the outputs. Releases at equal times are inserted in input order.
    The arrays are copied and marked read-only. An empty history is valid.
    """

    release_times_s: Float64Vector
    masses_kg: Float64Vector
    centres_m: FloatDenseMatrix[np.float64]
    covariances_m2: FloatCube[np.float64]

    def __post_init__(self) -> None:
        t = self.release_times_s
        if t.dtype != np.float64 or t.shape != (self.masses_kg.size,):
            raise ValueError("release times must be a float64 vector with one time per puff")
        if not np.isfinite(t).all() or np.any(t[1:] < t[:-1]):
            raise ValueError("release times must be finite and nondecreasing")
        _retain_population(self)
        _retain(self, "release_times_s", t)


def validate_boundary(
    boundary: Literal["free", "reflecting"],
    centres: FloatDenseMatrix[np.float64],
    covariance: FloatCube[np.float64],
    size: int,
) -> None:
    """Validate the common boundary and reflection constraints on spatial arrays.

    Raises:
        ValueError: The boundary, shapes or reflection conditions are invalid.
    """
    if boundary not in ("free", "reflecting"):
        raise ValueError("boundary must be 'free' or 'reflecting'")
    if centres.shape != (size, 3) or covariance.shape != (size, 3, 3):
        raise ValueError("puff arrays must have the declared shapes")
    if boundary == "reflecting" and (
        np.any(centres[:, 2] < 0) or np.any(covariance[:, :2, 2] != 0)
    ):
        raise ValueError(
            "reflection requires nonnegative heights and vertically separable covariance"
        )


def _retain_population(population: GaussianPuffs | PuffReleases) -> None:
    m, c, cov = population.masses_kg, population.centres_m, population.covariances_m2
    for array, shape in ((m, (m.size,)), (c, (m.size, 3)), (cov, (m.size, 3, 3))):
        if array.dtype != np.float64 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError("puff arrays must be finite float64 with the declared shapes")
    if np.any(m <= 0) or not isfinite(sum(map(float, m))):
        raise ValueError("puff masses must be positive with finite total")
    if not np.array_equal(cov, cov.swapaxes(1, 2)):
        raise ValueError("puff covariance must be symmetric")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise ValueError("puff covariance must be positive definite") from error
    _retain(population, "masses_kg", m)
    _retain(population, "centres_m", c)
    _retain(population, "covariances_m2", cov)


def _retain(
    population: GaussianPuffs | PuffReleases,
    name: str,
    array: Float64Vector | FloatDenseMatrix[np.float64] | FloatCube[np.float64],
) -> None:
    retained = array.copy(order="C")
    retained.setflags(write=False)
    object.__setattr__(population, name, retained)
