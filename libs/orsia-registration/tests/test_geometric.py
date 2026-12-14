"""Test phase initialization and absolute affine and projective image maps."""

import numpy as np
import pytest
from scipy.ndimage import fourier_shift, gaussian_filter, map_coordinates

from orsia_registration import (
    Affine,
    CorrespondenceCoregistration,
    FitRejection,
    Homography,
    ImageView,
    PhaseCorrelation,
    PixelBounds,
    PointCorrespondences,
    PyramidalLucasKanade,
    RegistrationSequence,
    RobustAffine,
    RobustHomography,
    ShiTomasi,
    TransformEstimate,
    TransformFit,
    TransformLinearization,
)


def arr(values):
    return np.array(values, dtype=np.float64)


def view(values):
    return ImageView(values, np.isfinite(values))


def test_geometric_maps_direction_precision_and_poles():
    matrix = np.array([[2, 0.5, 1], [0, 1, -3], [0.25, 0, 1]], dtype=np.float32)
    affine, projective = Affine(matrix[:2]), Homography(matrix)
    positions = np.array([[[0, 1], [4, 8]]], dtype=np.float32)
    matrix[:] = 0
    np.testing.assert_equal(affine(positions), [[[1.5, -2], [13, 5]]])
    np.testing.assert_allclose(projective(positions), [[[1.5, -2], [6.5, 2.5]]], rtol=1e-7)
    assert projective(positions).dtype == np.float32
    assert not projective.matrix.flags.writeable
    assert not affine.matrix.flags.writeable
    assert projective(arr([2, 1])).dtype == np.float64
    with pytest.raises(ValueError, match="pole"):
        projective(arr([-4, 1]))
    with pytest.raises(ValueError, match="crosses"):
        TransformEstimate(projective, PixelBounds((-8, 0), (2, 5)))
    fit = TransformEstimate(projective, PixelBounds((-12, 0), (-8, 5)))
    assert fit.linearization is None and fit.covariance is None
    # A valid projective gauge need not have a nonzero bottom-right entry.
    zero_origin = Homography(arr([[1, 0, 0], [0, 0, 1], [0, 1, 0]]))
    np.testing.assert_allclose(zero_origin(arr([6, 2])), [3, 0.5])


@pytest.mark.parametrize(
    "kind,matrix,error",
    [
        (Affine, [[1, 0], [0, 1]], "finite affine"),
        (Affine, [[1, 0, 0], [2, 0, 1]], "nonsingular"),
        (Homography, [[1, 0, 0], [0, 1, 0]], "finite homography"),
        (Homography, [[0, 0, 0], [0, 0, 0], [0, 0, 0]], "nonsingular"),
        (Homography, [[1, 0, 0], [0, 1, 0], [1, 1, 0]], "nonsingular"),
    ],
)
def test_invalid_matrices(kind, matrix, error):
    with pytest.raises(ValueError, match=error):
        kind(arr(matrix))


def test_bad_uncertainty_basis():
    with pytest.raises(ValueError, match="unique"):
        TransformLinearization(("x", "x"), ("pixel", "pixel"), lambda rc: rc)


@pytest.mark.parametrize("projective", [False, True])
def test_robust_geometry_rejects_outliers_and_recovers_map(projective):
    rng = np.random.default_rng(200)
    p = rng.uniform(2, 60, (60, 2))
    matrix = arr([[1.03, 0.07, 4.2], [-0.04, 0.92, -3.6], [0.0025, -0.001, 1]])
    truth = Homography(matrix) if projective else Affine(matrix[:2])
    estimator = RobustHomography if projective else RobustAffine
    q = truth(p)
    q[::3] += arr([10, -15])
    fit = estimator(0.02, rng=rng, min_inliers=30).fit(PointCorrespondences(p, q))
    assert isinstance(fit, TransformFit)
    assert isinstance(fit.estimate.transform, type(truth))
    np.testing.assert_equal(fit.inliers, np.arange(len(p)) % 3 != 0)
    controls = arr([[10, 25], [34, 42], [48, 18]])
    np.testing.assert_allclose(fit.estimate.transform(controls), truth(controls), atol=1e-9)
    assert fit.estimate.support.contains(controls).all()
    assert fit.estimate.covariance is None


@pytest.mark.parametrize("fitter", [RobustAffine, RobustHomography])
def test_geometric_rejections(fitter):
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="positive"):
        fitter(np.inf, rng=rng)
    method = fitter(0.1, rng=rng, min_inliers=6)
    p = arr([[0, 1], [0, 2], [0, 3], [0, 4], [1, 0], [1, 1]])
    fit = method.fit(PointCorrespondences(p[:2], p[:2]))
    assert isinstance(fit, FitRejection) and fit.reason == "insufficient_overlap"
    q = p.copy()
    q[:, 0] = 0
    fit = method.fit(PointCorrespondences(p, q))
    assert isinstance(fit, FitRejection) and fit.reason == "unidentifiable"
    p[-1] = [12, 24]
    fit = method.fit(
        PointCorrespondences(p, q + arr([[0, 1], [0, 0], [0, 0], [0, 0], [5, 4], [1, 0]]))
    )
    assert isinstance(fit, FitRejection) and fit.reason == "insufficient_overlap"


def test_homography_fitter_rejects_degenerate_samples_and_pole_crossing():
    rng = np.random.default_rng(0)
    method = RobustHomography(0.1, rng=rng, max_trials=10)
    line_and_point = arr([[1, 1], [1, 2], [1, 3], [2, 5]])
    fit = method.fit(PointCorrespondences(line_and_point, line_and_point))
    assert isinstance(fit, FitRejection) and fit.reason == "unidentifiable"
    p = arr([[0, 0], [0, 8], [7, 0], [8, 8], [1, 2], [6, 3]])
    q = Homography(arr([[1, 0, 0], [0, 1, 0], [1, 0, -2.7]]))(p)
    fit = method.fit(PointCorrespondences(p, q))
    assert isinstance(fit, FitRejection) and "pole" in fit.detail


def test_phase_initializer_subpixel_sign_and_input_contract():
    r = np.random.default_rng(3).normal(size=(49, 57))
    offset = arr([5.4, -3.25])
    m = np.fft.ifftn(fourier_shift(np.fft.fftn(r), offset)).real
    method = PhaseCorrelation(upsample_factor=20)
    fit = method.estimate(view(r), view(m))
    assert isinstance(fit, TransformEstimate) and isinstance(fit.transform, Affine)
    np.testing.assert_allclose(fit.transform(arr([10, 12])), [15.4, 8.75], atol=1e-12)
    np.testing.assert_equal(fit.support.contains(arr([[2, 2], [10, 12], [45, 20]])), [0, 1, 0])
    assert fit.covariance is None
    with pytest.raises(ValueError, match="unseeded"):
        method.estimate(view(r), view(m), initial=fit)
    with pytest.raises(ValueError, match="equal shapes"):
        method.estimate(view(r), view(m[:10]))
    assert isinstance(method.estimate(view(r), view(np.ones_like(r))), FitRejection)
    with pytest.raises(ValueError, match="positive"):
        PhaseCorrelation(0)


@pytest.mark.parametrize("position", [(0, 0), (30, 24)])
def test_phase_initializer_fills_isolated_defects_without_changing_views(position):
    r = gaussian_filter(np.random.default_rng(3).normal(size=(65, 73)), 2.5, mode="wrap")
    offset = arr([5.4, -3.25])
    m = np.fft.ifftn(fourier_shift(np.fft.fftn(r), offset)).real
    valid = np.ones(r.shape, dtype=np.bool_)
    valid[position] = False
    r[position], m[position] = np.nan, np.inf
    reference, moving = ImageView(r.astype(np.float32), valid), ImageView(m, valid)

    fit = PhaseCorrelation(20).estimate(reference, moving)

    assert isinstance(fit, TransformEstimate)
    np.testing.assert_allclose(fit.transform(arr([10, 12])), [15.4, 8.75], rtol=0, atol=0.05)
    np.testing.assert_array_equal(reference.values, r.astype(np.float32))
    np.testing.assert_array_equal(moving.values, m)
    np.testing.assert_array_equal(reference.valid, valid)
    np.testing.assert_array_equal(moving.valid, valid)


@pytest.mark.parametrize("defect", ["column", "hole", "border", "diagonal", "too_many", "empty"])
def test_phase_initializer_refuses_masks_outside_isolated_defect_rule(defect):
    r = np.random.default_rng(3).normal(size=(65, 73))
    valid = np.ones(r.shape, dtype=np.bool_)
    match defect:
        case "column":
            valid[:47, 26] = False  # Below 1%; rejected for shape, not count.
        case "hole":
            valid[24:30, 26:33] = False
        case "border":
            valid[:20, 0] = False
        case "diagonal":
            valid[10, 10] = valid[11, 11] = False
        case "too_many":
            valid[1:13:2, 1:17:2] = False  # 48 separate pixels; the limit is 47.
        case "empty":
            valid[:] = False
    with pytest.raises(ValueError, match="NormalizedCrossCorrelation"):
        PhaseCorrelation().estimate(view(r), ImageView(r, valid))


def test_phase_initializer_requires_measured_directional_variation():
    r = np.broadcast_to(np.arange(15, dtype=np.float64), (15, 15)).copy()
    valid = np.ones(r.shape, dtype=np.bool_)
    valid[0, 0] = False  # Filling the corner would introduce artificial row variation.
    r[0, 0] = np.nan
    fit = PhaseCorrelation().estimate(ImageView(r, valid), ImageView(r, valid))
    assert isinstance(fit, FitRejection) and fit.reason == "unidentifiable"


def test_phase_initializer_rejects_missing_common_modes_after_filling():
    row, col = np.indices((65, 73), dtype=np.float64)
    phase = 2 * np.pi * (row / 65 + col / 73)
    reference, moving = np.cos(phase), np.cos(4 * phase)
    valid = np.ones(reference.shape, dtype=np.bool_)
    valid[20, 20] = False
    fit = PhaseCorrelation().estimate(ImageView(reference, valid), view(moving))
    assert isinstance(fit, FitRejection) and fit.reason == "unidentifiable"
    assert "common modes" in fit.detail


@pytest.mark.parametrize("projective", [False, True])
def test_phase_shi_tomasi_lk_geometric_sequence_returns_full_map(projective):
    rng = np.random.default_rng(18)
    moving = gaussian_filter(rng.normal(size=(124, 132)), 1.45)
    matrix = arr([[1.003, 0.009, 8.4], [-0.01, 0.999, -6.4], [0.00008, -0.00013, 1]])
    expected = Homography(matrix) if projective else Affine(matrix[:2])
    rc = np.moveaxis(np.indices(moving.shape, dtype=np.float64), 0, -1)
    reference = map_coordinates(moving, np.moveaxis(expected(rc), -1, 0), order=1)
    estimator = RobustHomography if projective else RobustAffine
    method = RegistrationSequence(
        (
            PhaseCorrelation(10),
            CorrespondenceCoregistration(
                ShiTomasi(2, 10, 0.00005),
                PyramidalLucasKanade(5, 2, 1.4, 0.35),
                estimator(0.3, rng=rng, min_inliers=12),
            ),
        )
    )
    result = method.estimate(view(reference), view(moving))
    assert isinstance(result, TransformEstimate), result
    assert isinstance(result.transform, type(expected))
    controls = arr([[22, 25], [40, 100], [65, 81], [99, 22], [94, 101]])
    assert result.support.contains(controls).all()
    np.testing.assert_allclose(result.transform(controls), expected(controls), atol=0.14)
