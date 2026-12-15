"""Verify local uncertainty on selected outputs of the target processing chain."""

import numpy as np
import pytest
from scipy.sparse import block_diag, csr_array

from orsia_foundations.covariance import Covariance
from orsia_geometry.sampling import Bilinear, SamplingStatus, TargetToSourceMap
from orsia_instrument.bands import BandImage
from orsia_instrument.placement import ImagePlacement
from orsia_instrument.reads import MeasurementStatus
from orsia_observations.coaddition import coadd, coadd_coefficients
from orsia_observations.registration_uncertainty import ParameterBlock, propagate_coaddition
from orsia_observations.spatial import resample


def _f64(values):
    return np.array(values, dtype=np.float64)


def _band(values):
    return BandImage(
        values,
        np.ones_like(values, dtype=np.bool_),
        np.zeros_like(values, dtype=np.uint32),
        np.zeros_like(values, dtype=np.uint8),
        ImagePlacement(values.shape),
    )


def _align(band, target, positions, *, rejected=False):
    codes = np.full(
        target.shape_rc,
        SamplingStatus.OUTSIDE_DOMAIN if rejected else SamplingStatus.OK,
        dtype=np.uint8,
    )
    mapping = TargetToSourceMap(
        np.full_like(positions, np.nan) if rejected else positions, codes, band.values_rc.shape
    )
    return resample(band, target=target, interpolator=Bilinear(mapping)).band, mapping


@pytest.mark.parametrize("sparse", [False, True])
def test_coadd_chain_with_shared_map_coordinates_and_reordered_cross_terms(sparse):
    a, b = _band(_f64([[2, 8], [5, 15]])), _band(_f64([[1, 5], [2, 9]]))
    target = ImagePlacement((1, 2))
    rc = _f64([[[0.25, 0.5], [0.75, 0.25]]])
    a0, mapping = _align(a, target, rc)
    b0, _ = _align(b, target, rc)
    rows = slice(0, 1)
    stencil = Bilinear(mapping).prepare(a.values_rc, admit=a.valid_rc).coefficients(rows)
    blend = coadd_coefficients(target, [(a0.valid_rc, 3.0), (b0.valid_rc, 1.0)], rows)
    # One shared map coordinate shifts both repeat maps; the second shifts only A.
    order = np.array([1, 0], dtype=np.intp)
    w = (blend @ block_diag((stencil, stencil), format="csr"))[order, :]
    jac = _f64([[4.375, 5.25], [3.4375, 6.75]])[order]

    def estimate(delta_row, delta_col_a):
        a_result, _ = _align(a, target, rc + _f64([delta_row, delta_col_a]))
        b_result, _ = _align(b, target, rc + _f64([delta_row, 0]))
        return coadd([(a_result, 3.0), (b_result, 1.0)]).values_rc.ravel()[order]

    step = 1e-5
    derivative = np.column_stack(
        (
            (estimate(step, 0) - estimate(-step, 0)) / (2 * step),
            (estimate(0, step) - estimate(0, -step)) / (2 * step),
        )
    )
    np.testing.assert_allclose(derivative, jac, atol=1e-9)
    np.testing.assert_allclose(estimate(0, 0), w @ np.r_[a.values_rc.ravel(), b.values_rc.ravel()])
    c = np.eye(10, dtype=np.float64)
    c[0, 8] = c[8, 0] = 0.4
    c[8, 9] = c[9, 8] = -0.3
    bias = np.linspace(-1, 1, 10, dtype=np.float64)
    result = propagate_coaddition(
        w if sparse else w.toarray(),
        parameter_blocks=tuple(
            ParameterBlock(1, jac[:, i : i + 1], Covariance.from_variances(_f64([1])))
            for i in range(2)
        ),
        joint_covariance=Covariance.from_matrix(c),
        signed_bias=bias,
    )
    design = np.column_stack((w.toarray(), jac))
    assert result.radiometric is not None and result.joint is not None
    np.testing.assert_allclose(
        result.radiometric.to_dense(max_bytes=32), w.toarray() @ w.toarray().T
    )
    np.testing.assert_allclose(result.joint.to_dense(max_bytes=32), design @ c @ design.T)
    assert result.signed_bias is not None
    np.testing.assert_allclose(result.signed_bias, design @ bias)
    for i, projected in enumerate(result.by_parameter_block):
        assert projected is not None
        np.testing.assert_allclose(projected.to_dense(max_bytes=32), np.outer(jac[:, i], jac[:, i]))


def test_unknown_derivatives_keep_only_supported_marginals():
    weights = csr_array(_f64([[0.5, 0.5]]))
    jac = _f64([[2]])
    zero = Covariance.from_variances(_f64([0]))
    blocks = (ParameterBlock(1, None), ParameterBlock(1, jac, zero), ParameterBlock(1, jac))
    jac[:] = 99
    assert blocks[1].jacobian is not None and blocks[1].jacobian.item() == 2
    assert not blocks[1].jacobian.flags.writeable
    result = propagate_coaddition(
        weights,
        parameter_blocks=blocks,
        joint_covariance=Covariance.from_variances(_f64([4, 4, 3, 0, 1])),
        signed_bias=_f64([0, 0, 0, 0, 0]),
    )
    assert result.joint is None and result.signed_bias is None
    assert result.radiometric is not None and result.radiometric.variances().item() == 2
    assert result.by_parameter_block[0] is None and result.by_parameter_block[2] is None
    known = result.by_parameter_block[1]
    assert known is not None and known.variances().item() == 0


def test_first_order_model_rejects_misaligned_inputs():
    w = _f64([[0.5, 0.5]])
    c = Covariance.from_variances(_f64([1, 1]))
    with pytest.raises(ValueError, match="separately"):
        propagate_coaddition(w, native_covariance=c, joint_covariance=c)
    with pytest.raises(ValueError, match="coordinate order"):
        propagate_coaddition(w, parameter_blocks=(ParameterBlock(1, None),), joint_covariance=c)
    with pytest.raises(ValueError, match="signed bias"):
        propagate_coaddition(
            w, parameter_blocks=(ParameterBlock(1, None),), signed_bias=_f64([0, 0, np.nan])
        )
    with pytest.raises(ValueError, match="output order"):
        propagate_coaddition(w, parameter_blocks=(ParameterBlock(1, _f64([[0], [1]])),))


def test_native_radiometric_errors_without_registration_parameters():
    # One selected cell combines two reads, the second is three times as sensitive.
    weights = _f64([[0.25, 0.75]])
    native = Covariance.from_matrix(_f64([[4, 1], [1, 8]]))
    result = propagate_coaddition(weights, native_covariance=native, signed_bias=_f64([2, -2]))
    assert result.radiometric is not None and result.joint is None
    np.testing.assert_array_equal(result.radiometric.to_dense(max_bytes=8), [[5.125]])
    np.testing.assert_array_equal(result.signed_bias, [-1])


def test_map_uncertainty_requires_matching_parameter_axes():
    with pytest.raises(ValueError, match="covariance"):
        ParameterBlock(2, None, Covariance.from_matrix(_f64([[1]])))
    with pytest.raises(ValueError, match="columns"):
        ParameterBlock(2, _f64([[1]]))
    with pytest.raises(ValueError, match="finite"):
        ParameterBlock(2, _f64([[1, np.nan]]))


def test_rejected_mapping_has_no_fallback_in_coadd():
    band = _band(_f64([[5, 8]]))
    target = ImagePlacement((1, 1))
    good, _ = _align(band, target, _f64([[[0, 1]]]))
    failed, _ = _align(band, target, _f64([[[0, 0]]]), rejected=True)
    assert failed.status_rc.item() == MeasurementStatus.OUTSIDE_DOMAIN
    assert coadd([(good, 1.0), (failed, 99.0)]).values_rc.item() == 8
    empty = coadd([(failed, 1.0)])
    assert empty.status_rc.item() == MeasurementStatus.NO_CONTRIBUTION
    assert np.isnan(empty.values_rc.item())
