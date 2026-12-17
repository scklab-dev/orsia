"""Test reference-to-moving direction, staged fits and conditional covariances."""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, map_coordinates

from orsia_registration import (
    Affine,
    CorrespondenceCoregistration,
    FitRejection,
    ImageView,
    NormalizedCrossCorrelation,
    PhotometricTranslation,
    PixelBounds,
    PointCorrespondences,
    PyramidalLucasKanade,
    ReferencePoints,
    RegistrationSequence,
    RobustTranslation,
    ShiTomasi,
    TransformEstimate,
    TransformFit,
    WindowCorrelation,
)


def arr(values):
    return np.asarray(values, dtype=np.float64)


def view(values):
    return ImageView(values, np.isfinite(values))


def test_photometric_rank_uses_only_current_cell():
    r, c = np.indices((6, 6), dtype=np.float64)
    moving = c.copy()
    moving[1] += 1
    valid = (r >= 2) & (r <= 3) & (c >= 2) & (c <= 3)
    fit = PhotometricTranslation(0.1, 4, residual_sigma=1.0).estimate(
        ImageView(c + 0.25, valid), view(moving), initial=seed([2e-6, 0.25])
    )
    assert isinstance(fit, FitRejection) and fit.reason == "unidentifiable"


def test_correspondences_reject_negative_variance_within_eigenvalue_tolerance():
    points = arr([[0, 0]])
    block = np.diag(np.array([-1e-6, 1, 1.01e-6, 1], dtype=np.float32))
    with pytest.raises(ValueError, match="variance"):
        PointCorrespondences(points, points, block[None])


def seed(delta, covariance=None):
    return TransformEstimate.from_translation(
        arr(delta), PixelBounds((0, 0), (100, 100)), covariance
    )


def test_ownership_axes_and_translation_parameter_basis():
    data = arr([[1, np.nan, 2], [5, 4, 3]])
    mask = np.isfinite(data)
    image = ImageView(data, mask)
    data[0, 0] = 8
    mask[0, 1] = True
    assert image.values[0, 0] == 1 and not image.valid[0, 1]
    assert not image.values.flags.writeable and not image.valid.flags.writeable
    delta = arr([2, -3])
    fit = seed(delta)
    t = Affine.from_translation(delta)
    delta[0] = 99
    np.testing.assert_array_equal(t(arr([[[0, 0], [2, 4]]])), [[[2, -3], [4, 1]]])
    assert fit.linearization is not None
    assert fit.linearization.parameter_names == ("delta_row", "delta_column")
    assert fit.linearization.parameter_units == ("pixel", "pixel")
    np.testing.assert_equal(
        fit.linearization.coordinate_jacobian(arr([[2, 3], [4, 5]])), [np.eye(2)] * 2
    )
    assert not t.matrix.flags.writeable
    np.testing.assert_equal(
        PixelBounds((2, -3), (4, 1)).contains(arr([[2, -3], [0, 0]])), [True, False]
    )
    with pytest.raises(ValueError, match="ordered"):
        PixelBounds((4, 1), (2, -3))
    with pytest.raises(ValueError, match="two offset"):
        Affine.from_translation(arr([[2, -3]]))
    with pytest.raises(ValueError, match="finite pixel"):
        t(arr([np.nan, 1]))


@pytest.mark.parametrize(
    "values,mask", [([0, 1], [True, True]), ([[1]], [[1]]), ([[np.nan]], [[True]])]
)
def test_invalid_view(values, mask):
    with pytest.raises(ValueError):
        ImageView(arr(values), np.asarray(mask))


@pytest.mark.parametrize(
    "cov,error",
    [([[1]], "shape|match"), ([[1, 1], [0, 1]], "symmetric"), ([[1, 2], [2, 1]], "semidefinite")],
)
def test_estimate_rejects_unqualified_covariance(cov, error):
    with pytest.raises(ValueError, match=error):
        seed([0, 0], arr(cov))


def test_stage_seed_replacement_and_rejection():
    first, second = seed([2, -1], np.eye(2)), seed([2.2, -1.2])
    rejection = FitRejection("ambiguous", "tie")
    reference, moving = view(arr([[0, 1]])), view(arr([[1], [0]]))
    calls: list[TransformEstimate | None] = []
    expected_ref, expected_mov = reference, moving

    @dataclass
    class Stage:
        result: TransformEstimate | FitRejection

        def estimate(self, reference, moving, *, initial=None):
            assert reference is expected_ref and moving is expected_mov
            calls.append(initial)
            return self.result

    chain = RegistrationSequence((Stage(first), Stage(second)))
    assert chain.estimate(reference, moving) is second
    assert calls[-2:] == [None, first]
    failure = RegistrationSequence((Stage(first), Stage(rejection), Stage(second)))
    assert failure.estimate(reference, moving) is rejection
    assert calls[-2:] == [None, first]
    with pytest.raises(ValueError):
        RegistrationSequence(())


def test_translation_consensus_and_covariance_from_residuals():
    ref = arr([[0, 0], [2, 3], [3, 5], [2, 7]])
    offsets = arr([[1, 2], [1.1, 2], [0.9, 2.1], [9, 9]])
    fit = RobustTranslation(0.25, min_inliers=3, estimate_iid_covariance=True).fit(
        PointCorrespondences(ref, ref + offsets)
    )
    assert isinstance(fit, TransformFit)
    np.testing.assert_array_equal(fit.inliers, [1, 1, 1, 0])
    np.testing.assert_allclose(fit.estimate.transform(arr([0, 0])), offsets[:3].mean(axis=0))
    assert fit.estimate.covariance is not None
    np.testing.assert_allclose(fit.estimate.covariance, np.cov(offsets[:3].T) / 3)
    assert not fit.inliers.flags.writeable
    assert not bool(fit.estimate.support.contains(ref[-1]))


@pytest.mark.parametrize("correlated", [False, True])
def test_gls_with_pair_noise_in_both_views(correlated):
    ref = arr([[0, 0], [1, 2]])
    joint = np.zeros((8, 8), dtype=np.float64)
    joint[:4, :4] = np.eye(4) * 0.5
    joint[4:, 4:] = np.eye(4) * 1.5
    if correlated:
        joint[2:4, 6:8] = joint[6:8, 2:4] = np.eye(2) * 0.5
    cov = joint if correlated else np.stack([joint[:4, :4], joint[4:, 4:]])
    pairs = PointCorrespondences(ref, ref + arr([[0, 1], [2, 3]]), cov)
    fit = RobustTranslation(3, require_covariance=True).fit(pairs)
    assert isinstance(fit, TransformFit)
    d = arr([[1, 0.5 if correlated else 0], [0.5 if correlated else 0, 3]])
    weights = np.linalg.solve(d, np.ones(2, dtype=np.float64))
    np.testing.assert_allclose(
        fit.estimate.transform(arr([0, 0])), weights @ arr([[0, 1], [2, 3]]) / weights.sum()
    )
    assert fit.estimate.covariance is not None
    np.testing.assert_allclose(fit.estimate.covariance, np.eye(2) / weights.sum())


@pytest.mark.parametrize(
    "count,offsets,cov,required,expected",
    [
        (2, [], None, False, "insufficient_overlap"),
        (3, [[0, 0], [0, 0], [9, 9]], None, False, "insufficient_overlap"),
        (1, [[0, 0], [2, 2]], None, False, "ambiguous"),
        (1, [[2, 2]], None, True, "covariance_unavailable"),
        (1, [[2, 2]], np.zeros((1, 4, 4), dtype=np.float64), True, "unidentifiable"),
    ],
)
def test_rejection_reasons(count, offsets, cov, required, expected):
    dr = arr(offsets).reshape(-1, 2)
    fit = RobustTranslation(0.1, count, required).fit(
        PointCorrespondences(np.zeros_like(dr), dr, cov)
    )
    assert isinstance(fit, FitRejection) and fit.reason == expected


def test_pair_validation_and_small_success_without_covariance():
    ref = arr([[1, 2]])
    with pytest.raises(ValueError):
        PointCorrespondences(ref, arr([[1, 2], [0, 0]]))
    with pytest.raises(ValueError):
        ReferencePoints(arr([0, 0]))
    with pytest.raises(ValueError):
        RobustTranslation(0)
    with pytest.raises(ValueError):
        TransformFit(seed([0, 0]), np.array([[True]], dtype=np.bool_))
    fit = RobustTranslation(2).fit(PointCorrespondences(ref, ref + 1))
    assert isinstance(fit, TransformFit) and fit.estimate.covariance is None


def test_masked_coarse_distinct_crop_origins_and_window_refinement():
    x = np.random.default_rng(4).normal(size=(36, 48))
    ref = x[4:28, 8:40].copy()
    mov = x[2:34, 11:43] * 2 + 7
    mov[10:12, 11:17] = np.nan
    coarse = NormalizedCrossCorrelation(5, 250, 0.8, 0.05)
    refview, movview = view(ref), view(mov)
    seed_map = coarse.estimate(refview, movview)
    assert isinstance(seed_map, TransformEstimate)
    np.testing.assert_equal(seed_map.transform(arr([0, 0])), [2, -3])
    fine = CorrespondenceCoregistration(
        ShiTomasi(2, 7, 0.003),
        WindowCorrelation(3, NormalizedCrossCorrelation(2, 36, 0.8, 0.04), False),
        RobustTranslation(0.25, min_inliers=3),
    )
    final = fine.estimate(refview, movview, initial=seed_map)
    assert isinstance(final, TransformEstimate)
    np.testing.assert_equal(final.transform(arr([0, 0])), [2, -3])
    assert final.covariance is None


def test_global_rejects_no_overlap_constant_and_periodicity():
    period = np.tile(arr([[0, 2], [4, 1]]), (8, 8))
    config = NormalizedCrossCorrelation(4, 100, 0.95, 0.01)
    for moving, reason in (
        (np.full_like(period, np.nan), "insufficient_overlap"),
        (np.ones_like(period), "unidentifiable"),
        (period, "ambiguous"),
    ):
        fit = config.estimate(view(period), view(moving))
        assert isinstance(fit, FitRejection) and fit.reason == reason
    assert isinstance(
        config.estimate(view(period), view(period), initial=seed([1000, 0])), FitRejection
    )
    small = view(arr([[2, 3]]))
    assert len(ShiTomasi(1, 4, 0.01).select(small, small).reference_rc) == 0
    with pytest.raises(ValueError):
        WindowCorrelation(2, config).match(small, small, ReferencePoints(arr([[0.5, 0]])))


def test_window_subpixel_and_direct_photometric_with_gain_and_offset():
    mov = gaussian_filter(np.random.default_rng(17).normal(size=(45, 46)), 1.3)
    rc = np.indices(mov.shape, dtype=np.float64)
    delta = arr([1.28, -0.38])
    ref = 2.1 * map_coordinates(mov, rc + delta[:, None, None], order=1) + 0.2
    r, m = view(ref), view(mov)
    fit = PhotometricTranslation(0.9, 400, 0.02, fit_gain_offset=True).estimate(
        r, m, initial=seed([1, 0])
    )
    assert isinstance(fit, TransformEstimate) and fit.covariance is not None
    np.testing.assert_allclose(fit.transform(arr([0, 0])), delta, atol=1e-6)
    assert np.linalg.eigvalsh(fit.covariance)[0] > 0
    pairs = WindowCorrelation(5, NormalizedCrossCorrelation(2, 100, 0.7, 0.05)).match(
        r, m, ReferencePoints(arr([[10, 12], [21, 24], [32, 32], [0, 0]])), initial=seed([1, 0])
    )
    assert len(pairs.reference_rc) == 3
    np.testing.assert_allclose(
        pairs.moving_rc - pairs.reference_rc, np.tile(delta, (3, 1)), atol=0.25
    )
    missing = view(np.full_like(ref, np.nan))
    assert isinstance(PhotometricTranslation(1, 10).estimate(r, missing), FitRejection)


@pytest.mark.parametrize("gain_offset", [False, True])
def test_photometric_without_sigma_is_invariant_to_intensity_units(gain_offset):
    mov = np.random.default_rng(42).normal(size=(24, 26))
    delta = arr([0.25, -0.25])
    ref = map_coordinates(
        mov, np.indices(mov.shape, dtype=np.float64) + delta[:, None, None], order=1
    )
    if gain_offset:
        ref = 1.6 * ref + 0.25
    estimator = PhotometricTranslation(0.8, 100, fit_gain_offset=gain_offset)
    for scale in (1, 1e-5, 1e12):
        fit = estimator.estimate(view(scale * ref), view(scale * mov))
        assert isinstance(fit, TransformEstimate) and fit.covariance is None
        np.testing.assert_allclose(fit.transform(arr([0, 0])), delta, atol=1e-6, rtol=0)


@dataclass(frozen=True)
class OrbLike:
    reference_rc: NDArray[np.float64]
    descriptors: NDArray[np.uint8]


def test_lk_ignores_descriptors_and_uses_absolute_seed():
    mov = gaussian_filter(np.random.default_rng(7).normal(size=(71, 75)), 1.8)
    delta = arr([3.37, -2.25])
    ref = map_coordinates(
        mov, np.indices(mov.shape, dtype=np.float64) + delta[:, None, None], order=1
    )
    mov[12:19, 7:18] = np.nan
    points = arr([[15, 12], [24, 22], [41, 28], [49, 46]])
    lk = PyramidalLucasKanade(4, 3, 1.1, 0.3)
    orb = OrbLike(points, np.full((4, 16), 127, dtype=np.uint8))
    matches = lk.match(view(ref), view(mov), orb, initial=seed([3, -2]))
    same = lk.match(view(ref), view(mov), ReferencePoints(points), initial=seed([3, -2]))
    assert len(matches.reference_rc) >= 2
    np.testing.assert_equal(matches.moving_rc, same.moving_rc)
    np.testing.assert_allclose(
        matches.moving_rc - matches.reference_rc,
        np.tile(delta, (len(matches.reference_rc), 1)),
        atol=0.05,
    )
    assert matches.covariance is None
