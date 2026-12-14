"""Robust affine and projective fits from point correspondences."""

from dataclasses import dataclass
from itertools import combinations
from warnings import catch_warnings, filterwarnings

import numpy as np
from numpy.typing import NDArray
from skimage.measure import ransac
from skimage.transform import AffineTransform, ProjectiveTransform

from .correspondences import PointCorrespondences, TransformFit
from .transforms import Affine, FitRejection, Homography, PixelBounds, TransformEstimate


@dataclass(frozen=True, slots=True, eq=False)
class RobustAffine:
    """Fit a complete affine map via RANSAC and unweighted consensus refitting.

    `inlier_radius` is the strict forward reprojection threshold in moving
    pixels (Euclidean distance); `min_inliers` must be at least three.
    `max_trials` bounds the search, which advances the supplied `rng`.
    Point covariance is not used and fit covariance is unknown.
    """

    inlier_radius: float
    rng: np.random.Generator
    min_inliers: int = 3
    max_trials: int = 1000

    def __post_init__(self) -> None:
        _check_settings(self.inlier_radius, self.min_inliers, self.max_trials, 3)

    def fit(self, pairs: PointCorrespondences) -> TransformFit | FitRejection:
        """Fit a full reference-to-moving affine map.

        Returns:
            The fit and its inliers, or a rejection for unusable pairs.
        """
        return _fit_geometric(
            pairs,
            AffineTransform,
            3,
            self.inlier_radius,
            self.rng,
            self.min_inliers,
            self.max_trials,
        )


@dataclass(frozen=True, slots=True, eq=False)
class RobustHomography:
    """Fit a complete homography via RANSAC and unweighted consensus refitting.

    The threshold is a strict Euclidean distance in moving pixels; `min_inliers`
    must be at least four. Minimal samples cannot contain collinear triples in
    either image. The search advances `rng` and is bounded by `max_trials`.
    A pole in the retained reference rectangle is a rejection. Point covariance
    is not used and fit covariance is unknown.
    """

    inlier_radius: float
    rng: np.random.Generator
    min_inliers: int = 4
    max_trials: int = 1000

    def __post_init__(self) -> None:
        _check_settings(self.inlier_radius, self.min_inliers, self.max_trials, 4)

    def fit(self, pairs: PointCorrespondences) -> TransformFit | FitRejection:
        """Fit a full reference-to-moving homography.

        Returns:
            The fit and its inliers, or a rejection for unusable pairs.
        """
        return _fit_geometric(
            pairs,
            ProjectiveTransform,
            4,
            self.inlier_radius,
            self.rng,
            self.min_inliers,
            self.max_trials,
        )


def _check_settings(radius: float, count: int, trials: int, sample_size: int) -> None:
    if not 0 < radius < np.inf or count < sample_size or trials < 1:
        raise ValueError(
            f"need a positive finite radius, at least {sample_size} inliers and positive trials"
        )


def _spans_plane(rc: NDArray[np.float64]) -> bool:
    return bool(np.linalg.matrix_rank(rc - rc.mean(axis=0)) == 2)


def _valid_sample(ref: NDArray[np.float64], mov: NDArray[np.float64]) -> bool:
    triples = np.array(list(combinations(range(len(ref)), 3)), dtype=np.intp)
    return all(
        np.all(np.linalg.matrix_rank(rc[triples] - rc[triples[:, :1]]) == 2) for rc in (ref, mov)
    )


def _fit_geometric(
    pairs: PointCorrespondences,
    model: type[ProjectiveTransform],
    sample_size: int,
    radius: float,
    rng: np.random.Generator,
    min_inliers: int,
    max_trials: int,
) -> TransformFit | FitRejection:
    ref = pairs.reference_rc.astype(np.float64)
    mov = pairs.moving_rc.astype(np.float64)
    if len(ref) < min_inliers:
        return FitRejection("insufficient_overlap", "not enough correspondences")
    if not _spans_plane(ref) or not _spans_plane(mov):
        return FitRejection("unidentifiable", "correspondences do not span both image planes")
    with catch_warnings():
        filterwarnings("ignore", message=r"No inliers found\. Model not fitted")
        fitted, consensus = ransac(
            (ref, mov),
            model,
            min_samples=sample_size,
            residual_threshold=radius,
            is_data_valid=_valid_sample,
            max_trials=max_trials,
            rng=rng,
        )
    if not fitted or consensus is None:
        return FitRejection("unidentifiable", "no nondegenerate geometric consensus")
    if np.count_nonzero(consensus) < min_inliers:
        return FitRejection("insufficient_overlap", "not enough consistent correspondences")
    try:
        matrix = np.asarray(fitted.params, dtype=np.float64)
        transform = Affine(matrix[:2]) if model is AffineTransform else Homography(matrix)
        inliers = consensus.copy()
        inliers[consensus] = (
            np.linalg.norm(transform(ref[consensus]) - mov[consensus], axis=1) < radius
        )
        if np.count_nonzero(inliers) < min_inliers:
            return FitRejection("insufficient_overlap", "too few inliers after consensus refit")
        kept = ref[inliers]
        if not _spans_plane(kept) or not _spans_plane(mov[inliers]):
            return FitRejection("unidentifiable", "refitted inliers do not span both image planes")
        lower, upper = kept.min(axis=0), kept.max(axis=0)
        support = PixelBounds(
            (float(lower[0]), float(lower[1])), (float(upper[0]), float(upper[1]))
        )
        return TransformFit(TransformEstimate(transform, support), inliers)
    except ValueError as exc:
        return FitRejection("unidentifiable", str(exc))
