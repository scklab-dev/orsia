"""Transport centered covariance and signed bias through supplied linear maps."""

from dataclasses import dataclass
from typing import Literal, Protocol, final

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.sparse import csr_array

from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix, FloatVector
from orsia_foundations.precision import Float, FloatArray, require_float_dtype

__all__ = [
    "Covariance",
    "Whitening",
    "WhiteningFailure",
    "empirical_covariance",
    "propagate",
    "propagate_bias",
    "sample_gaussian",
]

# Only small projected covariances use dense whitening. Propagation and draws
# have no such limit and never form the output square matrix.
_DENSE_WHITENING_LIMIT = 512


type WhiteningFailure = Literal[
    "singular_covariance", "ill_conditioned_covariance", "whitening_unavailable"
]


class Whitening(Protocol):
    """The same covariance whitening operator on vectors and matrix columns."""

    def apply(self, values: FloatVector) -> Float64Vector:
        """Apply whitening in covariance order.

        Returns:
            The whitened vector in float64.
        """
        ...

    def apply_columns(self, values: FloatDenseMatrix) -> FloatDenseMatrix[np.float64]:
        """Apply whitening to every column in covariance order.

        Returns:
            The whitened matrix in float64, with the original shape.
        """
        ...

    def apply_transpose_columns(self, values: FloatDenseMatrix) -> FloatDenseMatrix[np.float64]:
        """Apply the transpose of the whitening operator to every column.

        Returns:
            The transformed matrix in float64 without materializing the operator.
        """
        ...


@final
class Covariance:
    """Centered errors on one ordered vector, with logical shape (N, N).

    Entry (i, j) has the product of the units of coordinates i and j. A diagonal
    representation declares zero cross terms. Inputs are copied; application code
    establishes coordinate correspondence before passing a covariance or map.
    """

    __slots__ = ("_dtype", "_projection", "_source")

    def __init__(self, matrix: FloatDenseMatrix) -> None:
        """Snapshot a dense covariance. See `from_matrix` for validation."""
        self._source = _dense_covariance(matrix)
        self._dtype = matrix.dtype
        self._projection: FloatDenseMatrix[np.float64] | csr_array | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Logical square shape, independent of storage."""
        size = (self._source if self._projection is None else self._projection).shape[0]
        return size, size

    @property
    def dtype(self) -> np.dtype[Float]:
        """Precision of the stored covariance or its projected result."""
        return self._dtype

    @classmethod
    def from_matrix(cls, matrix: FloatDenseMatrix) -> Covariance:
        """Snapshot a centered covariance specified as a dense matrix.

        Args:
            matrix: Float32 or float64 (N, N), finite, symmetric and positive semidefinite.
        Returns:
            Independent covariance at the input precision. Symmetry and PSD checks use
            a tolerance of 32 dtype epsilons relative to the largest absolute entry.
        Raises:
            ValueError: Shape, dtype or numerical covariance properties are invalid.
        """
        return cls(matrix)

    @classmethod
    def from_variances(cls, variances: FloatVector) -> Covariance:
        """Snapshot a diagonal covariance.

        Args:
            variances: Float32 or float64 (N,), finite and nonnegative, in squared units.
        Returns:
            Independent covariance at the input precision, with zero cross terms.
        Raises:
            ValueError: Shape, dtype or variance values are invalid.
        """
        require_float_dtype(variances.dtype)
        if variances.ndim != 1 or not np.isfinite(variances).all() or np.any(variances < 0):
            raise ValueError("variances must be a finite nonnegative vector")
        return cls._from_parts(variances.copy(), None, variances.dtype)

    @classmethod
    def from_factor(cls, factor: FloatDenseMatrix | csr_array) -> Covariance:
        """Represent covariance as L L.T, including singular covariance.

        Args:
            factor: Finite float32 or float64 (N, K) dense or CSR loading matrix L.
                Its K columns multiply independent, standardized errors.
        Returns:
            Independent factored covariance at the input precision.
        Raises:
            ValueError: Shape or dtype are invalid, or the result is not finite.
        """
        projection = _matrix_snapshot(factor)
        source = np.ones(projection.shape[1], dtype=projection.dtype)
        return cls._from_parts(source, projection, factor.dtype)

    def apply(self, v: FloatVector) -> FloatVector:
        """Multiply by the covariance in its declared coordinate order.

        Args:
            v: Finite (N,) float32 or float64 vector aligned to both covariance axes.
        Returns:
            C @ v, accumulated in float64 and rounded to the common operand dtype,
            or float64 if the operand dtypes differ.
        Raises:
            ValueError: The vector shape or dtype is invalid, or a value is nonfinite.
        """
        require_float_dtype(v.dtype)
        if v.shape != (self.shape[0],) or not np.isfinite(v).all():
            raise ValueError("operand must be a finite vector in covariance order")
        return _finite_result(self._apply(v), np.result_type(self.dtype, v.dtype))

    def variances(self) -> FloatVector:
        """Read the marginal error variances.

        Returns:
            New diagonal vector in coordinate order and covariance precision.
        Raises:
            ValueError: A projected variance is negative or outside finite support.
        """
        source, projection = self._source, self._projection
        if projection is None:
            return (source if source.ndim == 1 else source.diagonal()).copy()
        with np.errstate(over="ignore", invalid="ignore"):
            values = _projected_variances(projection.astype(np.float64, copy=False), source)
        if np.any(values < 0):
            raise ValueError("projected marginal variance is negative")
        return _finite_result(values, self.dtype)

    def to_dense(self, *, max_bytes: int) -> FloatDenseMatrix:
        """Materialize a fresh covariance matrix in the declared precision.

        Args:
            max_bytes: Maximum bytes for the returned array, excluding workspace.
        Returns:
            Writable (N, N) array with both axes in the covariance order.
        Raises:
            MemoryError: The output exceeds the budget.
            ValueError: Products are outside finite numerical support.
        """
        size = self.shape[0]
        if size * size * self.dtype.itemsize > max_bytes:
            raise MemoryError("dense covariance exceeds max_bytes")
        if self._projection is None:
            return np.diag(self._source) if self._source.ndim == 1 else self._source.copy()
        # Column-wise products avoid a second square array, as in historical Orsia.
        result = np.empty((size, size), dtype=self.dtype)
        basis = np.zeros(size, dtype=np.float64)
        for j in range(size):
            basis[j] = 1
            result[:, j] = _finite_result(self._apply(basis), self.dtype)
            basis[j] = 0
        for j in range(size):
            left, right = result[j, :j], result[:j, j]
            values = np.where(left == right, left, left * 0.5 + right * 0.5)
            result[j, :j] = result[:j, j] = values
        np.fill_diagonal(result, self.variances())
        return result

    def whitening(self, *, min_correlation_eigenvalue_ratio: float) -> Whitening | WhiteningFailure:
        """Prepare whitening without a diagonal approximation or regularization.

        Args:
            min_correlation_eigenvalue_ratio: Finite threshold in [0, 1). The
                smallest-to-largest eigenvalue ratio of the correlation matrix must exceed it.
        Returns:
            An operator B with B C B.T equal to the identity, or a failure reason.
            Dense whitening of projected covariance is limited to 512 coordinates.
            With diagonal source covariance, rank is assessed on row-normalized
            loadings in float64, without forming a rounded covariance matrix.
            Relative loading singular values at or below float64 epsilon times
            the larger loading dimension are treated as numerically singular.
        Raises:
            ValueError: The axis is empty or the threshold is invalid.
        """
        if not 0 <= min_correlation_eigenvalue_ratio < 1:
            raise ValueError("min_correlation_eigenvalue_ratio must be in [0, 1)")
        n = self.shape[0]
        if n == 0:
            raise ValueError("whitening requires a nonempty covariance axis")
        if self._projection is None and self._source.ndim == 1:
            if np.any(self._source == 0):
                return "singular_covariance"
            return _CorrelationWhitening(np.sqrt(self._source.astype(np.float64)), None)
        if (projection := self._projection) is not None:
            if n > _DENSE_WHITENING_LIMIT:
                return "whitening_unavailable"
            if projection.shape[1] < n:
                return "singular_covariance"
        try:
            if projection is not None and self._source.ndim == 1:
                return _loading_whitening(
                    projection, self._source, min_correlation_eigenvalue_ratio
                )
            matrix = self.to_dense(max_bytes=n * n * self.dtype.itemsize)
            return _correlation_whitening(matrix, min_correlation_eigenvalue_ratio)
        except ValueError, FloatingPointError, np.linalg.LinAlgError:
            return "whitening_unavailable"

    @classmethod
    def _from_parts(
        cls,
        source: FloatArray[Float],
        projection: FloatDenseMatrix[np.float64] | csr_array | None,
        dtype: np.dtype[Float],
    ) -> Covariance:
        covariance = object.__new__(cls)
        covariance._source = source
        covariance._projection = projection
        covariance._dtype = dtype
        if projection is not None:
            covariance.variances()
        return covariance

    def _apply(self, values: FloatArray[Float]) -> NDArray[np.float64]:
        # C = M Q M.T; retain Q in its source coordinates after composition.
        projection = self._projection
        source = self._source
        v = values.astype(np.float64, copy=False)
        with np.errstate(over="ignore", invalid="ignore"):
            if projection is not None:
                v = projection.T @ v
            weighted = source * v if source.ndim == 1 else source @ v
            return weighted if projection is None else projection @ weighted


def propagate(covariance: Covariance, weights: FloatDenseMatrix | csr_array) -> Covariance:
    """Transport both covariance axes with the same supplied linear map.

    Args:
        covariance: Covariance in column order of `weights`.
        weights: Dense or CSR coefficients, in units of output per input coordinate.
    Returns:
        W C W.T in row order and output units, without an output-square allocation.
        Compositions use float64. The result uses the common operand dtype, or float64
        if the operand dtypes differ.
    Raises:
        ValueError: The shape or coefficients are incompatible, or the projection
            has negative or nonfinite marginal variance.
    """
    projection = _matrix_snapshot(weights)
    if covariance.shape[0] != projection.shape[1]:
        raise ValueError("covariance shape must match the coordinate order of the map")
    if covariance._projection is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            projection = _matrix_snapshot(projection @ covariance._projection)
    return Covariance._from_parts(
        covariance._source,
        projection,
        np.result_type(covariance.dtype, weights.dtype),
    )


def propagate_bias(bias: FloatVector, weights: FloatDenseMatrix | csr_array) -> FloatVector:
    """Transport a signed bias independently of random errors.

    Args:
        bias: Finite float32 or float64 vector of offsets in the input order and
            units for the columns of `weights`. The caller establishes the alignment and units.
        weights: Fixed coefficients from input columns to output rows.
    Returns:
        Read-only W b in output order and units. Precision follows `propagate`.
    Raises:
        ValueError: Input dtype, shape, values or map coefficients are invalid, or
            the output is nonfinite in the result dtype.
    """
    require_float_dtype(bias.dtype)
    matrix = _matrix_snapshot(weights)
    if bias.shape != (matrix.shape[1],):
        raise ValueError("signed bias must match the input coordinate order of the map")
    if not np.isfinite(bias).all():
        raise ValueError("signed bias must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        result = (matrix @ bias).astype(np.result_type(bias.dtype, weights.dtype))
    if not np.isfinite(result).all():
        raise ValueError("propagated signed bias must be finite")
    return np.frombuffer(result.tobytes(), dtype=result.dtype)


def sample_gaussian(
    covariance: Covariance, count: int, *, rng: Generator
) -> FloatDenseMatrix[np.float64]:
    """Draw centered Gaussian errors, including on singular support.

    Args:
        covariance: Covariance in the requested output order and units.
        count: Positive number of realizations.
        rng: Caller-owned generator advanced by the draws in source coordinates.
    Returns:
        Float64 (count, N) samples with realizations in rows.
    Raises:
        ValueError: Count is not positive, factorization fails or samples are nonfinite.
    """
    if count < 1:
        raise ValueError("sample count must be positive")
    source = covariance._source
    if source.ndim == 1:
        samples = rng.standard_normal((count, source.size)) * np.sqrt(source.astype(np.float64))
    else:
        normalized, scale = _normalize(source)
        try:
            eigenvalues, basis = np.linalg.eigh(normalized)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance factorization failed") from exc
        root = basis * (np.sqrt(np.maximum(eigenvalues, 0)) * np.sqrt(scale))
        samples = rng.standard_normal((count, source.shape[0])) @ root.T
    if (projection := covariance._projection) is not None:
        samples = (projection @ samples.T).T
    return _finite_result(samples, np.dtype(np.float64))


def empirical_covariance(samples: FloatDenseMatrix) -> Covariance:
    """Estimate centered sample covariance with the sample-count-minus-one divisor.

    Args:
        samples: Finite float32 or float64 (count, N) array, with at least two rows.
    Returns:
        Float64 covariance in sample-column order.
    Raises:
        ValueError: Samples are invalid, or the estimate is not finite.
    """
    require_float_dtype(samples.dtype)
    if samples.ndim != 2 or samples.shape[0] < 2 or not np.isfinite(samples).all():
        raise ValueError("ensemble must have at least two finite sample rows")
    # Binary column scaling and centering relative to one row preserve constant
    # coordinates exactly and avoid overflow when large offsets are repeated.
    _, exponents = np.frexp(np.max(np.abs(samples), axis=0))
    scaled = np.ldexp(samples.astype(np.float64), -exponents)
    deviations = scaled - scaled[0]
    deviations -= np.mean(deviations, axis=0)
    matrix = deviations.T @ deviations / (samples.shape[0] - 1)
    with np.errstate(over="ignore", under="ignore"):
        matrix = np.ldexp(matrix, exponents[:, None] + exponents[None, :])
    return Covariance.from_matrix(matrix)


@dataclass(frozen=True, slots=True, eq=False)
class _CorrelationWhitening:
    deviations: Float64Vector
    lower_factor: FloatDenseMatrix[np.float64] | None

    def apply(self, values: FloatVector) -> Float64Vector:
        if values.shape != self.deviations.shape:
            raise ValueError("whitening requires a vector in covariance order")
        return self._apply(values[:, None])[:, 0]

    def apply_columns(self, values: FloatDenseMatrix) -> FloatDenseMatrix[np.float64]:
        if values.ndim != 2 or values.shape[0] != self.deviations.size:
            raise ValueError("whitening requires matrix rows in covariance order")
        return self._apply(values)

    def apply_transpose_columns(self, values: FloatDenseMatrix) -> FloatDenseMatrix[np.float64]:
        if values.ndim != 2 or values.shape[0] != self.deviations.size:
            raise ValueError("whitening transpose requires matrix rows in covariance order")
        require_float_dtype(values.dtype)
        if not np.isfinite(values).all():
            raise ValueError("whitening operands must be finite")
        if self.lower_factor is not None:
            values = solve_triangular(
                self.lower_factor, values, lower=True, trans="T", check_finite=False
            )
        with np.errstate(over="raise", invalid="raise"):
            return values / self.deviations[:, None]

    def _apply(self, values: FloatDenseMatrix) -> FloatDenseMatrix[np.float64]:
        require_float_dtype(values.dtype)
        if not np.isfinite(values).all():
            raise ValueError("whitening operands must be finite")
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = values / self.deviations[:, None]
        if not np.isfinite(normalized).all():
            raise FloatingPointError("normalizing whitening operands overflowed")
        if self.lower_factor is not None:
            normalized = solve_triangular(
                self.lower_factor, normalized, lower=True, check_finite=False
            )
        if not np.isfinite(normalized).all():
            raise FloatingPointError("whitening produced nonfinite values")
        return normalized


def _loading_whitening(
    projection: FloatDenseMatrix[np.float64] | csr_array, source: FloatVector, minimum: float
) -> Whitening | WhiteningFailure:
    deviations = np.sqrt(_projected_variances(projection, source))
    if np.any(deviations == 0):
        return "singular_covariance"
    upper, mode_count = _normalized_loading_qr(projection, source, deviations)
    if upper.shape[0] < deviations.size:
        return "singular_covariance"
    singular = np.linalg.svd(upper, compute_uv=False)
    relative = singular[-1] / singular[0]
    if relative <= max(deviations.size, mode_count) * np.finfo(np.float64).eps:
        return "singular_covariance"
    if relative <= np.sqrt(minimum):
        return "ill_conditioned_covariance"
    # L_norm L_norm.T = R.T R, so R.T is a lower whitening factor regardless
    # of the signs on the diagonal of R.
    return _CorrelationWhitening(deviations, upper.T)


def _normalized_loading_qr(
    projection: FloatDenseMatrix[np.float64] | csr_array,
    source: FloatVector,
    deviations: Float64Vector,
) -> tuple[FloatDenseMatrix[np.float64], int]:
    # Compress occupied sparse columns before transposing so even sparse
    # workspace does not grow with the number of unoccupied modes.
    if isinstance(projection, csr_array):
        columns, indices = np.unique(projection.indices, return_inverse=True)
        compact = csr_array(
            (projection.data, indices, projection.indptr), shape=(deviations.size, columns.size)
        )
        transposed = compact.T.tocsr()
        count = columns.size
    else:
        columns = None
        transposed = projection.T
        count = source.size
    upper = np.empty((0, deviations.size), dtype=np.float64)
    for start in range(0, count, _DENSE_WHITENING_LIMIT):
        block = slice(start, start + _DENSE_WHITENING_LIMIT)
        loadings = transposed[block]
        if isinstance(loadings, csr_array):
            loadings = loadings.toarray()
        variances = source[block if columns is None else columns[block]]
        roots = np.sqrt(variances.astype(np.float64, copy=False))
        normalized = (loadings * roots[:, None]) / deviations
        upper = np.linalg.qr(np.concatenate((upper, normalized), axis=0), mode="r")
    return upper, count


def _correlation_whitening(
    matrix: FloatDenseMatrix, minimum: float
) -> Whitening | WhiteningFailure:
    scales = np.sqrt(matrix.diagonal().astype(np.float64))
    if np.any(scales == 0):
        return "singular_covariance"
    # Divide by the smaller scale first to avoid premature underflow. The two
    # operations use the same order on both sides of the diagonal.
    left, right = scales[:, None], scales[None, :]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        correlation = (matrix / np.minimum(left, right)) / np.maximum(left, right)
    if not np.isfinite(correlation).all():
        return "whitening_unavailable"
    np.fill_diagonal(correlation, 1.0)
    eigenvalues = np.linalg.eigvalsh(correlation)
    lo, hi = eigenvalues[0], eigenvalues[-1]
    if lo < 0:
        return "whitening_unavailable"
    if lo == 0:
        return "singular_covariance"
    factor = np.linalg.cholesky(correlation)
    if lo / hi <= minimum:
        return "ill_conditioned_covariance"
    return _CorrelationWhitening(scales, factor)


def _normalize(matrix: FloatArray[Float]) -> tuple[NDArray[np.float64], float]:
    scale = float(np.max(np.abs(matrix), initial=0)) or 1.0
    return matrix.astype(np.float64) / scale, scale


def _dense_covariance(matrix: FloatArray[Float]) -> FloatArray[Float]:
    require_float_dtype(matrix.dtype)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("covariance matrix must be finite and square")
    snapshot = matrix.copy()
    diagonal = snapshot.diagonal()
    if np.any(diagonal < 0):
        raise ValueError("covariance must be positive semidefinite")
    if np.count_nonzero(snapshot) == np.count_nonzero(diagonal):
        return diagonal.copy()
    normalized, _ = _normalize(snapshot)
    tolerance = 32 * np.finfo(snapshot.dtype).eps
    if np.max(np.abs(normalized - normalized.T)) > tolerance:
        raise ValueError("covariance matrix must be symmetric")
    if not np.array_equal(snapshot, snapshot.T):
        snapshot = snapshot * 0.5 + snapshot.T * 0.5
        np.fill_diagonal(snapshot, diagonal)
        normalized, _ = _normalize(snapshot)
    try:
        minimum = np.linalg.eigvalsh(normalized)[0]
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance eigenvalue check failed") from exc
    if minimum < -tolerance:
        raise ValueError("covariance must be positive semidefinite")
    return snapshot


def _finite_result[P: Float](values: FloatArray[Float], dtype: np.dtype[P]) -> FloatArray[P]:
    with np.errstate(over="ignore", invalid="ignore"):
        result = values.astype(dtype, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("covariance operation produced a nonfinite result")
    return result


def _matrix_snapshot(
    matrix: FloatDenseMatrix | csr_array,
) -> FloatDenseMatrix[np.float64] | csr_array:
    if not isinstance(matrix, (np.ndarray, csr_array)) or matrix.ndim != 2:
        raise ValueError("expected a two-dimensional dense or CSR coefficient matrix")
    require_float_dtype(matrix.dtype)
    if isinstance(matrix, csr_array):
        result = matrix.copy()
        result.check_format(full_check=True)
        # Sum duplicate entries only after promotion, like the other accumulations.
        result.data = result.data.astype(np.float64, copy=False)
        result.sum_duplicates()
        result.eliminate_zeros()
        if not np.isfinite(result.data).all():
            raise ValueError("coefficients must be finite")
        return result
    if not np.isfinite(matrix).all():
        raise ValueError("coefficients must be finite")
    return matrix.astype(np.float64)


def _projected_variances(
    matrix: NDArray[np.float64] | csr_array, source: FloatArray[Float]
) -> NDArray[np.float64]:
    # Adapted from projected_variances in historical Orsia; use only the
    # relevant source submatrix for a sparse row and bound dense workspace.
    if source.ndim == 1:
        if isinstance(matrix, csr_array):
            return np.asarray(matrix.multiply(source).multiply(matrix).sum(axis=1)).ravel()
        return np.einsum("ij,j,ij->i", matrix, source, matrix)
    result = np.zeros(matrix.shape[0], dtype=np.float64)
    if isinstance(matrix, csr_array):
        for i in range(matrix.shape[0]):
            start, end = matrix.indptr[i : i + 2]
            columns, row = matrix.indices[start:end], matrix.data[start:end]
            result[i] = row @ source[np.ix_(columns, columns)] @ row
    else:
        rows = max(1, 262_144 // max(1, source.shape[0]))
        for start in range(0, len(matrix), rows):
            block = matrix[start : start + rows]
            result[start : start + rows] = np.einsum("ij,ij->i", block @ source, block)
    return result
