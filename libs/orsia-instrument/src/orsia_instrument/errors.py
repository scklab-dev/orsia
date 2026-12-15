"""Propagate signed bias and shared error sources through fixed product operators."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.indexing import checked_positions

if TYPE_CHECKING:
    from collections.abc import Mapping

    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, IndexVector
    from orsia_foundations.indexing import Positions


@dataclass(frozen=True, slots=True, eq=False)
class ErrorSource:
    """Linear effect of one standardized random variable on a product.

    Attributes:
        signal: One signed standard deviation per signal, in product units.
        coordinates: Coordinate sensitivities keyed by (coordinate, unit, frame),
            indexed by support point. Keep the same source name across stages.
            Arrays are retained as read-only float64 snapshots.
    """

    signal: Float64Vector
    coordinates: Mapping[tuple[str, str, str], Float64Vector] | None = None

    def __post_init__(self):
        object.__setattr__(self, "signal", _vector(self.signal))
        object.__setattr__(
            self,
            "coordinates",
            MappingProxyType({k: _vector(v) for k, v in (self.coordinates or {}).items()}),
        )


@dataclass(frozen=True, slots=True, eq=False)
class JointErrors:
    """Joint signal errors conditional on the specified support and error budget.

    Attributes:
        bias: Signed estimate minus reference in signal units. NaN denotes unknown.
        residual: Covariance in squared units independent of named sources, or
            None if unknown. Unknown entries can also be marked with NaN.
        sources: Additional independent standardized sources. Equal keys across
            levels denote the same variable. Arrays are read-only snapshots.
        coordinate_bias: Signed errors on the original support axes, keyed by
            coordinate, unit and frame. An absent key means no bias estimate.
    """

    bias: Float64Vector
    residual: FloatDenseMatrix[np.float64] | csr_array | None = None
    sources: Mapping[str, ErrorSource] | None = None
    coordinate_bias: Mapping[tuple[str, str, str], Float64Vector] | None = None

    def __post_init__(self):
        b = _vector(self.bias)
        object.__setattr__(self, "bias", b)
        if self.residual is not None:
            object.__setattr__(self, "residual", _covariance(self.residual, b.size))
        sources = dict(self.sources or {})
        if any(s.signal.shape != b.shape for s in sources.values()):
            raise ValueError("source does not match signal axis")
        object.__setattr__(self, "sources", MappingProxyType(sources))
        coordinates = {k: _vector(v) for k, v in (self.coordinate_bias or {}).items()}
        sizes = {k: v.size for k, v in coordinates.items()}
        for source in sources.values():
            for key, delta in (source.coordinates or {}).items():
                if sizes.setdefault(key, delta.size) != delta.size:
                    raise ValueError("incompatible coordinate axes")
        object.__setattr__(self, "coordinate_bias", MappingProxyType(coordinates))

    @property
    def covariance(self) -> FloatDenseMatrix[np.float64] | None:
        """Total signal covariance, or None when the residual is unknown."""
        return self.submatrix(np.arange(self.bias.size, dtype=np.intp))

    def select(self, positions: Positions) -> JointErrors:
        """Select signals at distinct `positions` without changing coordinate support.

        Returns:
            Read-only snapshots in request order, retaining the residual representation,
            signed bias, shared source names and unknown entries.
        Raises:
            ValueError: Invalid, repeated or out-of-range positions.
        """
        p = checked_positions(positions, self.bias.size)
        residual = self.residual
        if isinstance(residual, csr_array):
            residual = cast(csr_array, residual[np.ix_(p, p)])
        elif residual is not None:
            residual = residual[np.ix_(p, p)]
        return JointErrors(
            self.bias[p],
            residual,
            {
                name: ErrorSource(source.signal[p], source.coordinates)
                for name, source in (self.sources or {}).items()
            },
            self.coordinate_bias,
        )

    def submatrix(self, positions: IndexVector) -> FloatDenseMatrix[np.float64] | None:
        """Materialize the joint covariance only at requested signal `positions`.

        Returns:
            Dense matrix in request order, or None for unknown residual errors.
        """
        if self.residual is None:
            return None
        if isinstance(self.residual, csr_array):
            c = self.residual[positions, :][:, positions].toarray()
        else:
            c = self.residual[np.ix_(positions, positions)]
        for source in (self.sources or {}).values():
            v = source.signal[positions]
            c += np.outer(v, v)
        missing = np.isnan(c.diagonal())
        c[missing, :] = np.nan
        c[:, missing] = np.nan
        return c

    def coordinate_covariance(
        self, key: tuple[str, str, str], *, with_signal: bool = False
    ) -> FloatDenseMatrix[np.float64] | None:
        """Compute the covariance of coordinate `key` from characterized sources.

        Returns:
            Coordinate by coordinate, or signal by coordinate with `with_signal`.
            None means that the coordinate has no characterization.
        """
        result = None
        for source in (self.sources or {}).values():
            if key in (source.coordinates or {}):
                delta = (source.coordinates or {})[key]
                block = np.outer(source.signal if with_signal else delta, delta)
                result = block if result is None else result + block
        return result

    def project(self, weights: csr_array) -> JointErrors:
        """Apply signed `weights` with fixed support to the signal axis.

        Returns:
            Transformed errors with unknown entries on rows without contributors.
        """
        missing = np.diff(weights.indptr) == 0
        b = weights @ self.bias
        b[missing] = np.nan
        c = None
        if self.residual is not None:
            c = (weights @ self.residual) @ weights.T
            if isinstance(c, csr_array):
                if missing.any():
                    c.setdiag(np.where(missing, np.nan, c.diagonal()))
            else:
                c[missing, :] = np.nan
                c[:, missing] = np.nan
        return JointErrors(
            b,
            c,
            {
                name: ErrorSource(weights @ source.signal, source.coordinates)
                for name, source in (self.sources or {}).items()
            },
            self.coordinate_bias,
        )

    def include(self, extra: JointErrors) -> JointErrors:
        """Add `extra` processing errors on the same axis, respecting shared sources.

        Returns:
            Combined bias, independent residual and joint sensitivities.
        Raises:
            ValueError: Different signal axes.
        """
        if self.bias.shape != extra.bias.shape:
            raise ValueError("error axes differ")
        sources = dict(self.sources or {})
        for key, source in (extra.sources or {}).items():
            if key in sources:
                before = sources[key]
                coordinates = _combine_coordinates(before.coordinates, source.coordinates)
                source = ErrorSource(before.signal + source.signal, coordinates)
            sources[key] = source
        c = (
            None
            if self.residual is None or extra.residual is None
            else csr_array(self.residual) + csr_array(extra.residual)
        )
        return JointErrors(
            self.bias + extra.bias,
            c,
            sources,
            _combine_coordinates(self.coordinate_bias, extra.coordinate_bias),
        )


def _combine_coordinates(previous, additional):
    coordinates = dict(previous or {})
    for key, delta in (additional or {}).items():
        if key in coordinates:
            if delta.shape != coordinates[key].shape:
                raise ValueError("incompatible coordinate axes")
            delta = coordinates[key] + delta
        coordinates[key] = delta
    return coordinates


def _vector(values):
    if values.dtype != np.float64 or values.ndim != 1 or np.isinf(values).any():
        raise ValueError("error vectors must be float64, finite or unknown")
    out = values.copy()
    out.flags.writeable = False
    return out


def _covariance(matrix, n):
    if matrix.dtype != np.float64 or matrix.shape != (n, n) or np.any(matrix.diagonal() < 0):
        raise ValueError("invalid covariance on signal axis")
    c = matrix.copy()
    if isinstance(c, csr_array):
        c.sum_duplicates()
        c.eliminate_zeros()
        c.sort_indices()
        transpose = c.T.tocsr()
        if not (
            np.array_equal(c.indptr, transpose.indptr)
            and np.array_equal(c.indices, transpose.indices)
            and np.allclose(c.data, transpose.data, equal_nan=True)
            and not np.isinf(c.data).any()
        ):
            raise ValueError("invalid sparse covariance")
        for array in (c.data, c.indices, c.indptr):
            array.flags.writeable = False
    else:
        if not np.allclose(c, c.T, equal_nan=True) or np.isinf(c).any():
            raise ValueError("invalid covariance")
        c.flags.writeable = False
    return c
