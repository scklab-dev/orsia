"""Exercise covariance contracts on ordered vectors and source projections."""

from typing import Any, cast

import numpy as np
import pytest
from scipy.sparse import csr_array, eye_array

from orsia_foundations.covariance import (
    Covariance,
    empirical_covariance,
    propagate,
    propagate_bias,
    sample_gaussian,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sparse", [False, True])
def test_common_source_projection_preserves_cross_terms_and_precision(dtype, sparse):
    # Read noise and gain are correlated here. Both observations use the same gain.
    q = np.array([[4.0, -0.5], [-0.5, 1.0]], dtype=dtype)
    s = np.array([[1.0, 2.0], [0.0, 3.0], [0.0, 0.0]], dtype=dtype)
    source = Covariance.from_matrix(q)
    weights = csr_array(s) if sparse else s
    projected = propagate(source, weights)
    expected = s @ q @ s.T
    q[:] = 0
    s[:] = 0
    assert projected.shape == (3, 3)
    assert projected.dtype == dtype and projected.variances().dtype == dtype
    assert projected.apply(np.ones(3, dtype=dtype)).dtype == dtype
    np.testing.assert_allclose(projected.apply(np.ones(3, dtype=np.float64)), expected.sum(axis=1))
    np.testing.assert_allclose(projected.variances(), expected.diagonal())
    with pytest.raises(MemoryError):
        projected.to_dense(max_bytes=expected.nbytes - 1)
    dense = projected.to_dense(max_bytes=expected.nbytes)
    assert dense.dtype == dtype
    np.testing.assert_allclose(dense, expected)
    dense[:] = 0
    np.testing.assert_allclose(projected.variances(), expected.diagonal())


def test_product_controls_order_and_missing_covariance():
    c = np.array([[4.0, 1.0], [1.0, 9.0]], dtype=np.float64)  # Known for A and C only.
    known = Covariance.from_matrix(c)
    y = np.array([3.0, 7.0, 12.0], dtype=np.float64)

    def covariance_for(positions: list[int]) -> Covariance | None:
        by_position = {0: 0, 2: 1}
        if any(position not in by_position for position in positions):
            return None
        selection = np.eye(2, dtype=np.float64)[[by_position[position] for position in positions]]
        return propagate(known, csr_array(selection))

    positions = [2, 0]
    covariance = covariance_for(positions)
    assert covariance is not None
    np.testing.assert_array_equal(y[positions], [12, 3])
    np.testing.assert_array_equal(covariance.to_dense(max_bytes=32), [[9, 1], [1, 4]])
    assert covariance_for([2, 1, 0]) is None
    np.testing.assert_array_equal(y, [3, 7, 12])


def test_sparse_factor_composes_and_draws_without_dense_materialization():
    # The 20,000 x 20,000 covariance has a single retained mode.
    n = 20_000
    i = np.arange(n, dtype=np.intp)
    data = np.full(n, 2, dtype=np.float32)
    factor = csr_array((data, (i, np.zeros_like(i))), shape=(n, 1))
    c = Covariance.from_factor(factor)
    factor.data[:] = 0
    assert c.whitening(min_correlation_eigenvalue_ratio=1e-12) == "whitening_unavailable"
    with pytest.raises(MemoryError):
        c.to_dense(max_bytes=64)
    np.testing.assert_array_equal(c.variances(), 4)
    identity = eye_array(n, dtype=np.float32, format="csr")
    projected = propagate(c, identity)
    np.testing.assert_array_equal(projected.apply(np.ones(n, dtype=np.float32)), 4 * n)
    rng = np.random.default_rng(42)
    samples = sample_gaussian(projected, 3, rng=rng)
    reference = np.random.default_rng(42)
    normals = reference.standard_normal((3, 1))
    expected = np.broadcast_to(2 * normals, (3, n))
    assert samples.dtype == np.float64
    np.testing.assert_array_equal(samples, expected)
    assert rng.standard_normal() == reference.standard_normal()


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bias_transports_signed_offsets_in_output_order(sparse, dtype):
    bias = np.array([-3.0, 5.0, 2.0], dtype=np.float32)
    w = np.array([[2, 0, 1], [0, -1, 0], [0, 0, 0]], dtype=dtype)
    result = propagate_bias(bias, csr_array(w) if sparse else w)
    assert result.dtype == dtype
    np.testing.assert_array_equal(bias, [-3, 5, 2])
    np.testing.assert_array_equal(result, [-4, -5, 0])
    assert not result.flags.writeable


def test_bias_rejects_nonfinite_output_in_result_dtype():
    w = np.array([[2]], dtype=np.float32)
    bias = np.array([np.finfo(np.float32).max], dtype=np.float32)
    with pytest.raises(ValueError, match="propagated signed bias must be finite"):
        propagate_bias(bias, w)


def test_sparse_duplicates_accumulate_at_working_precision_and_leave_empty_rows():
    m = np.finfo(np.float32).max
    weights = csr_array(
        (
            np.array([m, m, -m, -m, 1], dtype=np.float32),
            np.array([0, 0, 0, 0, 2], dtype=np.intp),
            np.array([0, 5, 5], dtype=np.intp),
        ),
        shape=(2, 3),
    )
    c = Covariance.from_variances(np.array([2, 5, 7], dtype=np.float32))
    out = propagate(c, weights)
    assert weights.nnz == 5
    weights.data[:] = 0
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out.variances(), [7, 0])
    empty = propagate(c, np.empty((0, 3), dtype=np.float64))
    assert empty.variances().shape == (0,) and empty.to_dense(max_bytes=0).shape == (0, 0)
    with pytest.raises(ValueError, match="nonempty"):
        empty.whitening(min_correlation_eigenvalue_ratio=0)


@pytest.mark.parametrize("storage", ["dense", "diagonal", "projected"])
def test_whitening_vector_and_columns_share_the_same_operator(storage):
    if storage == "dense":
        c = Covariance.from_matrix(np.array([[4.0, 2.0], [2.0, 9.0]], dtype=np.float64))
    elif storage == "diagonal":
        c = Covariance.from_variances(np.array([1e-250, 1e250], dtype=np.float64))
    else:
        c = Covariance.from_factor(np.array([[2, 0], [1, 3]], dtype=np.float32))
    w = c.whitening(min_correlation_eigenvalue_ratio=0.01)
    assert not isinstance(w, str)
    eye = np.eye(2, dtype=np.float64)
    b = w.apply_columns(eye)
    np.testing.assert_array_equal(w.apply(eye[:, 0]), b[:, 0])
    np.testing.assert_allclose(b @ c.to_dense(max_bytes=32) @ b.T, eye, atol=1e-14)


def test_covariance_whitening_is_invariant_to_positive_row_conversion():
    c = np.array([[4, 2], [2, 9]], dtype=np.float64)
    v = np.array([0.3, -0.6], dtype=np.float64)
    j = np.array([[0.3, -2, 3], [-0.6, 3, 5]], dtype=np.float64)
    scale = np.array([1e10, 1e-10], dtype=np.float64)
    w = Covariance.from_matrix(c).whitening(min_correlation_eigenvalue_ratio=0.2)
    w_scaled = Covariance.from_matrix(c * scale[:, None] * scale).whitening(
        min_correlation_eigenvalue_ratio=0.2
    )
    assert not isinstance(w, str) and not isinstance(w_scaled, str)
    np.testing.assert_allclose(w_scaled.apply(v * scale), w.apply(v))
    np.testing.assert_allclose(w_scaled.apply_columns(j * scale[:, None]), w.apply_columns(j))
    with pytest.raises(ValueError, match="vector"):
        w.apply(v[:1])
    with pytest.raises(ValueError, match="rows"):
        w.apply_columns(j.T)
    with pytest.raises(ValueError, match="finite"):
        w.apply(np.array([np.nan, 0], dtype=np.float64))


def test_whitening_distinguishes_singular_ill_conditioned_and_unavailable():
    diagonal = Covariance.from_variances(np.array([0, 1], dtype=np.float64))
    assert diagonal.whitening(min_correlation_eigenvalue_ratio=0) == "singular_covariance"
    factor = Covariance.from_factor(np.ones((2, 1), dtype=np.float64))
    assert factor.whitening(min_correlation_eigenvalue_ratio=0) == "singular_covariance"
    # Correlation eigenvalues are 0.5 and 1.5, so equality with the threshold is a rejection.
    almost = Covariance.from_matrix(np.array([[1, 0.5], [0.5, 1]], dtype=np.float64))
    assert almost.whitening(min_correlation_eigenvalue_ratio=1 / 3) == "ill_conditioned_covariance"
    # Tolerated as PSD to the input precision but not demonstrably positive definite.
    near = Covariance.from_matrix(np.array([[1, 1.000001], [1.000001, 1]], dtype=np.float32))
    assert near.whitening(min_correlation_eigenvalue_ratio=0) == "whitening_unavailable"
    tiny = Covariance.from_variances(np.array([1e-300], dtype=np.float64))
    w = tiny.whitening(min_correlation_eigenvalue_ratio=0)
    assert not isinstance(w, str)
    with pytest.raises(FloatingPointError, match="overflowed"):
        w.apply(np.array([1e300], dtype=np.float64))


@pytest.mark.parametrize("sparse", [False, True])
def test_whitening_resolves_float32_loading_rank_before_forming_covariance(sparse):
    # The second column is exactly twice the first, but the float32 Gram matrix
    # has a spurious positive eigenvalue. The perturbation is exactly representable.
    factor = np.array([[0.1, 0.2], [0.125, 0.25]], dtype=np.float32)
    c = Covariance.from_factor(csr_array(factor) if sparse else factor)
    assert c.whitening(min_correlation_eigenvalue_ratio=1e-9) == "singular_covariance"
    assert c.whitening(min_correlation_eigenvalue_ratio=0) == "singular_covariance"

    factor[1, 1] += 2**-15  # Correlation eigenvalue ratio is about 6e-10.
    c = Covariance.from_factor(csr_array(factor) if sparse else factor)
    assert c.whitening(min_correlation_eigenvalue_ratio=1e-9) == "ill_conditioned_covariance"
    w = c.whitening(min_correlation_eigenvalue_ratio=1e-10)
    assert not isinstance(w, str)
    whitened = w.apply_columns(factor)
    np.testing.assert_allclose(whitened @ whitened.T, np.eye(2, dtype=np.float64), atol=1e-10)


def test_sparse_whitening_reduces_occupied_modes_across_blocks():
    columns = np.arange(600, dtype=np.intp) * 1000
    loadings = np.ones((2, columns.size), dtype=np.float32)
    loadings[1, -1] = -1  # The independent direction appears only in the second block.
    sparse = csr_array(
        (loadings.ravel(), (np.repeat([0, 1], columns.size), np.tile(columns, 2))),
        shape=(2, 1_000_000),
    )
    whitening = Covariance.from_factor(sparse).whitening(min_correlation_eigenvalue_ratio=1e-4)
    assert not isinstance(whitening, str)
    whitened = whitening.apply_columns(loadings)
    np.testing.assert_allclose(whitened @ whitened.T, np.eye(2, dtype=np.float64), atol=1e-13)


def test_singular_dense_sampling_and_empirical_cross_covariance():
    c = Covariance.from_matrix(np.array([[1, 2], [2, 4]], dtype=np.float64))
    assert c.whitening(min_correlation_eigenvalue_ratio=1e-12) == "singular_covariance"
    samples = sample_gaussian(c, 3, rng=np.random.default_rng(123))
    np.testing.assert_allclose(samples[:, 1], 2 * samples[:, 0])
    np.testing.assert_allclose(
        empirical_covariance(samples).to_dense(max_bytes=32), np.cov(samples, rowvar=False)
    )
    # A huge constant component has exactly zero variance and covariance.
    measured = np.array([[1e308, 1.0], [1e308, 3.0], [1e308, 5.0]], dtype=np.float64)
    np.testing.assert_equal(empirical_covariance(measured).variances(), [0, 4])


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1, 2], [0, 1]], "symmetric"),
        ([[1, 2], [2, 1]], "semidefinite"),
        ([[-1, 0], [0, 1]], "semidefinite"),
        ([[np.inf, 0]], "finite and square"),
    ],
)
def test_dense_factory_rejects_bad_covariance(matrix, message):
    with pytest.raises(ValueError, match=message):
        Covariance.from_matrix(np.array(matrix, dtype=np.float64))


def test_dense_near_symmetry_and_nonnegative_diagonal():
    a = np.array([[2, 0.25], [0.25 + 1e-6, 3]], dtype=np.float32)
    c = Covariance.from_matrix(a).to_dense(max_bytes=16)
    np.testing.assert_array_equal(c, c.T)
    np.testing.assert_array_equal(np.diag(c), [2, 3])
    with pytest.raises(ValueError, match="nonnegative"):
        Covariance.from_variances(np.array([1, -1], dtype=np.float64))


def test_validation_rejects_shape_and_nonfinite_results():
    v = np.ones(2, dtype=np.float64)
    c = Covariance.from_variances(v)
    with pytest.raises(ValueError, match="coordinate order"):
        propagate(c, np.eye(3, dtype=np.float64))
    with pytest.raises(ValueError, match="finite vector"):
        c.apply(np.array([1, np.inf], dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        propagate(c, np.array([[np.inf]], dtype=np.float64))
    with pytest.raises(ValueError, match="two-dimensional"):
        propagate(c, cast(Any, v))
    with pytest.raises(ValueError, match="finite"):
        propagate_bias(np.array([np.nan], dtype=np.float64), v[:1, None])
    with pytest.raises(ValueError, match="coordinate order"):
        propagate_bias(v, np.eye(3, dtype=np.float64))
    with pytest.raises(ValueError, match="nonfinite"):
        Covariance.from_factor(np.array([[1e20]], dtype=np.float32))
    with pytest.raises(ValueError, match="at least two"):
        empirical_covariance(v[None, :])
    with pytest.raises(ValueError, match="positive"):
        sample_gaussian(c, 0, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="ratio"):
        c.whitening(min_correlation_eigenvalue_ratio=np.nan)
