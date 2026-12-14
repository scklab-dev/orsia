"""Select and match reference points, then fit a complete pixel map from the pairs."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import minimum_filter, uniform_filter

from orsia_foundations.precision import Float, FloatArray

from .correlation import correlation_shift
from .direct import NormalizedCrossCorrelation
from .estimation import ImageView
from .photometric import InterpolationView, fit_local_translation
from .transforms import (
    FitRejection,
    PixelBounds,
    TransformEstimate,
    check_pixel_coordinates,
    snapshot_covariance,
    snapshot_float_array,
)


class HasReferencePoints(Protocol):
    """Candidates exposing reference positions, independently of any descriptors."""

    @property
    def reference_rc(self) -> FloatArray[Float]:
        """Finite (N, 2) coordinates in reference pixel (row, column) order."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class ReferencePoints:
    """Points in reference pixel coordinates, copied and kept read-only."""

    reference_rc: FloatArray[Float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference_rc", _points(self.reference_rc))


@dataclass(frozen=True, slots=True, eq=False)
class PointCorrespondences:
    """Aligned read-only (N, 2) point tables, with optional localization covariance.

    Covariance is either dense (4N, 4N) or independent blocks (N, 4, 4),
    in repeated order (reference row, reference column, moving row, moving column).
    """

    reference_rc: FloatArray[Float]
    moving_rc: FloatArray[Float]
    covariance: FloatArray[Float] | None = None

    def __post_init__(self) -> None:
        ref, mov = _points(self.reference_rc), _points(self.moving_rc)
        if ref.shape != mov.shape:
            raise ValueError("point tables must have the same shape")
        object.__setattr__(self, "reference_rc", ref)
        object.__setattr__(self, "moving_rc", mov)
        cov = self.covariance
        if cov is not None:
            if cov.shape == (len(ref), 4, 4):
                for block in cov:
                    snapshot_covariance(block, 4)
                cov = snapshot_float_array(cov)
            else:
                cov = snapshot_covariance(cov, 4 * len(ref))
            object.__setattr__(self, "covariance", cov)


@dataclass(frozen=True, slots=True, eq=False)
class TransformFit:
    """Estimated transform with a read-only inlier mask in input pair order."""

    estimate: TransformEstimate
    inliers: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if self.inliers.ndim != 1 or self.inliers.dtype != np.dtype(np.bool_):
            raise ValueError("inliers must be a one-dimensional boolean array")
        inliers = self.inliers.copy()
        inliers.setflags(write=False)
        object.__setattr__(self, "inliers", inliers)


class PointSelector[C](Protocol):
    """Produce candidates of type C from a masked pair of views."""

    def select(
        self, reference: ImageView, moving: ImageView, *, initial: TransformEstimate | None = None
    ) -> C:
        """Select candidates, optionally guided by an initial transform."""
        ...


class PointMatcher[C](Protocol):
    """Match candidates of type C to form paired observations in both image frames."""

    def match(
        self,
        reference: ImageView,
        moving: ImageView,
        candidates: C,
        *,
        initial: TransformEstimate | None = None,
    ) -> PointCorrespondences:
        """Match candidates, optionally guided by an initial transform."""
        ...


class TransformEstimator(Protocol):
    """Fit a geometric model independently of how the pairs were obtained."""

    def fit(self, pairs: PointCorrespondences) -> TransformFit | FitRejection:
        """Fit pairs or report an expected estimation failure."""
        ...


@dataclass(frozen=True, slots=True)
class CorrespondenceCoregistration[C]:
    """Estimate by selecting candidates, matching them and fitting absolute point pairs."""

    selector: PointSelector[C]
    matcher: PointMatcher[C]
    estimator: TransformEstimator

    def estimate(
        self, reference: ImageView, moving: ImageView, *, initial: TransformEstimate | None = None
    ) -> TransformEstimate | FitRejection:
        """Fit the full map, not a correction to the initial transform.

        Returns:
            The accepted estimate or rejection from the configured fitter.
        Raises:
            ValueError: The fitter returns a mask not aligned to the input pairs.
        """
        candidates = self.selector.select(reference, moving, initial=initial)
        pairs = self.matcher.match(reference, moving, candidates, initial=initial)
        fit = self.estimator.fit(pairs)
        if isinstance(fit, FitRejection):
            return fit
        if len(fit.inliers) != len(pairs.reference_rc):
            raise ValueError("fit mask must be aligned to the input pairs")
        return fit.estimate


@dataclass(frozen=True, slots=True)
class RobustTranslation:
    """Fit a translation with deterministic consensus and optionally GLS.

    Test each observed displacement as a hypothesis, then select and keep the
    consensus fixed. `inlier_radius` is in pixels; `min_inliers` is a count.
    `estimate_iid_covariance` explicitly assumes IID errors on the retained
    displacements when no localization covariance is supplied. Without that
    assumption or supplied covariance, the covariance is unknown.
    """

    inlier_radius: float
    min_inliers: int = 1
    require_covariance: bool = False
    estimate_iid_covariance: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.inlier_radius) or self.inlier_radius <= 0 or self.min_inliers < 1:
            raise ValueError("inlier radius and minimum inlier count must be positive")

    def fit(self, pairs: PointCorrespondences) -> TransformFit | FitRejection:
        """Fit moving minus reference, conditional on selected pairs and the model.

        The support bounds the retained reference point centres. Covariance treats
        the selection and any supplied localization covariance as fixed.

        Returns:
            A complete translation with its inliers or an expected rejection.
        """
        dr = pairs.moving_rc.astype(np.float64) - pairs.reference_rc
        if len(dr) < self.min_inliers:
            return FitRejection("insufficient_overlap", "not enough correspondences")
        inliers = _consensus(dr, self.inlier_radius)
        if inliers is None:
            return FitRejection("ambiguous", "competing translation consensuses")
        if np.count_nonzero(inliers) < self.min_inliers:
            return FitRejection("insufficient_overlap", "not enough consistent correspondences")
        selected = dr[inliers]
        displacement = _displacement_covariance(pairs.covariance, inliers)
        theta = np.mean(selected, axis=0)
        cov = None
        if displacement is not None:
            weighted = _gls(selected, displacement)
            if weighted is None:
                return FitRejection("unidentifiable", "displacement covariance must be invertible")
            theta, cov = weighted
        elif self.estimate_iid_covariance and len(selected) > 1:
            residual = selected - theta
            cov = (residual.T @ residual) / (len(selected) * (len(selected) - 1))
        if cov is None and self.require_covariance:
            return FitRejection("covariance_unavailable", "no qualified displacement covariance")
        r0, c0 = np.min(pairs.reference_rc[inliers], axis=0)
        r1, c1 = np.max(pairs.reference_rc[inliers], axis=0)
        support = PixelBounds((float(r0), float(c0)), (float(r1), float(c1)))
        return TransformFit(TransformEstimate.from_translation(theta, support, cov), inliers)


@dataclass(frozen=True, slots=True)
class ShiTomasi:
    """Select the strongest corner per tile using the smaller gradient-tensor eigenvalue.

    `tile_size` spreads points over the reference. The tensor window has radius
    `radius`; windows intersecting invalid pixels or the image border are excluded.
    `min_eigenvalue` is in squared image intensity per pixel squared (window mean).
    """

    radius: int
    tile_size: int
    min_eigenvalue: float

    def __post_init__(self) -> None:
        if min(self.radius, self.tile_size) < 1 or not 0 < self.min_eigenvalue < np.inf:
            raise ValueError("positive corner radius, tile size and texture threshold required")

    def select(
        self,
        reference: ImageView,
        moving: ImageView,
        *,
        initial: TransformEstimate | None = None,
    ) -> ReferencePoints:
        """Select well-constrained corners.

        Returns:
            Selected positions in reference pixel coordinates.
        """
        if min(reference.values.shape) < 3 or not reference.valid.any():
            return ReferencePoints(np.empty((0, 2), dtype=np.float64))
        values = np.where(reference.valid, reference.values, 0).astype(np.float64)
        dy, dx = np.gradient(values)
        width = 2 * self.radius + 1
        yy, yx, xx = (uniform_filter(tensor, size=width) for tensor in (dy**2, dy * dx, dx**2))
        score = (yy + xx - np.hypot(yy - xx, 2 * yx)) / 2
        valid = minimum_filter(reference.valid, size=width + 2, mode="constant", cval=0)
        rc = np.argwhere(valid & (score >= self.min_eigenvalue)).astype(np.float64)
        if initial is not None:
            pred = initial.transform(rc)
            rc = rc[np.all((pred >= 0) & (pred < moving.values.shape), axis=1)]
        best: dict[tuple[int, int], tuple[int, int]] = {}
        for r, c in rc.astype(np.int64):
            cell, point = (int(r) // self.tile_size, int(c) // self.tile_size), (int(r), int(c))
            if cell not in best or score[point] > score[best[cell]]:
                best[cell] = point
        return ReferencePoints(np.asarray(tuple(best.values()), dtype=np.float64).reshape(-1, 2))


@dataclass(frozen=True, slots=True)
class WindowCorrelation:
    """Match local windows at integer candidate centres by masked normalized correlation.

    The configuration's radius is relative to each predicted moving centre.
    Optional subpixel refinement uses a local quadratic fit to the peak;
    localization covariance is not inferred from the peak height or curvature.
    """

    radius: int
    correlation: NormalizedCrossCorrelation
    subpixel: bool = True

    def __post_init__(self) -> None:
        if self.radius < 1:
            raise ValueError("window radius must be positive")

    def match(
        self,
        reference: ImageView,
        moving: ImageView,
        candidates: HasReferencePoints,
        *,
        initial: TransformEstimate | None = None,
    ) -> PointCorrespondences:
        """Match windows around the candidate centres.

        Returns:
            Successful pairs in the original view coordinate frames.
        Raises:
            ValueError: Candidate positions are not integer centres in a (N, 2) table.
        """
        rc = candidates.reference_rc
        check_pixel_coordinates(rc)
        if rc.ndim != 2 or not np.array_equal(rc, np.rint(rc)):
            raise ValueError("window candidates must be integer centres of shape (N, 2)")
        inside = np.all(
            (rc >= self.radius) & (rc < np.array(reference.values.shape) - self.radius), axis=1
        )
        rc = rc[inside].astype(np.float64)
        if initial is not None:
            rc = rc[initial.support.contains(rc)]
        predicted = initial.transform(rc) if initial is not None else rc
        matches = [self._point(reference, moving, p, q) for p, q in zip(rc, predicted, strict=True)]
        keep = [i for i, q in enumerate(matches) if q is not None]
        return PointCorrespondences(
            rc[keep], np.asarray([matches[i] for i in keep], dtype=np.float64).reshape(-1, 2)
        )

    def _point(
        self,
        reference: ImageView,
        moving: ImageView,
        p: NDArray[np.float64],
        q: NDArray[np.float64],
    ) -> NDArray[np.float64] | None:
        p0 = p.astype(np.int64) - self.radius
        rpatch = _patch(reference, p0, p0 + 2 * self.radius + 1)
        extent = self.radius + self.correlation.search_radius
        centre = np.rint(q)
        low, high = (
            np.maximum(0, centre - extent),
            np.minimum(moving.values.shape, centre + extent + 1),
        )
        if np.any(low >= high):
            return None
        m0 = low.astype(np.int64)
        mpatch = _patch(moving, m0, high.astype(np.int64))
        shift = correlation_shift(
            rpatch,
            mpatch,
            centre - self.radius - m0,
            search_radius=self.correlation.search_radius,
            min_overlap=self.correlation.min_overlap,
            min_score=self.correlation.min_score,
            peak_margin=self.correlation.peak_margin,
            subpixel=self.subpixel,
        )
        return None if isinstance(shift, FitRejection) else shift + m0 + self.radius


@dataclass(frozen=True, slots=True)
class PyramidalLucasKanade:
    """Track reference positions by local translation least squares, coarse to fine.

    The pyramid averages 2×2 blocks and marks the result valid only if all four
    pixels are valid. Pixel-centre offsets are carried between pyramid levels.
    At each scale a bounded Lucas–Kanade intensity fit refines the predicted
    centre, assuming unchanged photometry. Track acceptance also requires the
    reverse fit to agree within `cycle_tolerance` native pixels. No localization
    covariance is claimed. Descriptors, if present on candidates, are ignored.
    """

    radius: int
    levels: int
    search_radius: float
    cycle_tolerance: float

    def __post_init__(self) -> None:
        if min(self.radius, self.levels) < 1 or not (
            0 < self.search_radius < np.inf and 0 < self.cycle_tolerance < np.inf
        ):
            raise ValueError("positive pyramid and Lucas–Kanade search parameters required")

    def match(
        self,
        reference: ImageView,
        moving: ImageView,
        candidates: HasReferencePoints,
        *,
        initial: TransformEstimate | None = None,
    ) -> PointCorrespondences:
        """Track positions (not descriptors) and return accepted pairs in the input frames.

        Returns:
            Aligned source and destination positions, possibly empty.
        Raises:
            ValueError: Reference coordinates or initial predictions are malformed.
        """
        points = candidates.reference_rc.astype(np.float64)
        check_pixel_coordinates(points)
        if points.ndim != 2:
            raise ValueError("expected reference points of shape (N, 2)")
        if initial is not None:
            points = points[initial.support.contains(points)]
        pred = points if initial is None else initial.transform(points).astype(np.float64)
        check_pixel_coordinates(pred)
        if pred.shape != points.shape:
            raise ValueError("initial predictions must align with reference points")
        a, b = _pyramid(reference, self.levels), _pyramid(moving, self.levels)
        positions = np.arange(-self.radius, self.radius + 1, dtype=np.float64)
        r, c = np.meshgrid(positions, positions, indexing="ij")
        offsets = np.column_stack((r.ravel(), c.ravel()))
        ref, mov = [], []
        for p, q in zip(points, pred, strict=True):
            dst = self._track(a, b, p, q, offsets)
            if dst is None:
                continue
            back = self._track(b, a, dst, p, offsets)
            if back is not None and np.linalg.norm(back - p) <= self.cycle_tolerance:
                ref.append(p)
                mov.append(dst)
        return PointCorrespondences(
            np.asarray(ref, dtype=np.float64).reshape(-1, 2),
            np.asarray(mov, dtype=np.float64).reshape(-1, 2),
        )

    def _track(
        self,
        a: tuple[InterpolationView, ...],
        b: tuple[InterpolationView, ...],
        p: NDArray[np.float64],
        q: NDArray[np.float64],
        offsets: NDArray[np.float64],
    ) -> NDArray[np.float64] | None:
        result = q
        min_overlap = max(5, len(offsets) // 2)
        for level in reversed(range(min(len(a), len(b)))):
            scale = 2**level
            ref = (p + 0.5) / scale - 0.5
            mov = (result + 0.5) / scale - 0.5
            local_rc, template = _template(a[level], ref, offsets)
            fit = fit_local_translation(
                template, b[level], mov + local_rc, self.search_radius, min_overlap, 1.0, False
            )
            if isinstance(fit, FitRejection):
                if level == 0:
                    return None
                continue
            result = result + scale * fit.delta
        return result


def _points(rc: FloatArray[Float]) -> FloatArray[Float]:
    check_pixel_coordinates(rc)
    if rc.ndim != 2:
        raise ValueError("expected a point table of shape (N, 2)")
    return snapshot_float_array(rc)


def _consensus(dr: FloatArray[np.float64], radius: float) -> NDArray[np.bool_] | None:
    best_count = 0
    best_error = np.inf
    best = None
    ambiguous = False
    for centre in dr:
        distance = np.linalg.norm(dr - centre, axis=1)
        inside = distance <= radius
        count = int(np.count_nonzero(inside))
        error = float(np.sum(distance[inside] ** 2))
        tied = bool(np.isclose(error, best_error, rtol=1e-12, atol=0))
        if count > best_count or (count == best_count and error < best_error and not tied):
            best_count, best_error, best, ambiguous = count, error, inside, False
        elif count == best_count and tied and not np.array_equal(best, inside):
            ambiguous = True
    return None if ambiguous else best


def _displacement_covariance(
    covariance: FloatArray[Float] | None, inliers: NDArray[np.bool_]
) -> FloatArray[np.float64] | None:
    if covariance is None:
        return None
    if covariance.ndim == 3:
        blocks = covariance[inliers].astype(np.float64)
        return blocks[:, 2:, 2:] + blocks[:, :2, :2] - blocks[:, 2:, :2] - blocks[:, :2, 2:]
    ref = (4 * np.flatnonzero(inliers)[:, None] + np.arange(2)).ravel()
    mov = ref + 2
    c = covariance.astype(np.float64)
    return c[np.ix_(mov, mov)] + c[np.ix_(ref, ref)] - c[np.ix_(ref, mov)] - c[np.ix_(mov, ref)]


def _gls(
    dr: FloatArray[np.float64], cov: FloatArray[np.float64]
) -> tuple[FloatArray[np.float64], FloatArray[np.float64]] | None:
    cov = (cov + np.swapaxes(cov, -1, -2)) / 2
    try:
        root = np.linalg.cholesky(cov)
        if cov.ndim == 3:
            design = np.linalg.solve(root, np.broadcast_to(np.eye(2), cov.shape)).reshape(-1, 2)
            observed = np.linalg.solve(root, dr[..., None]).ravel()
        else:
            design = np.linalg.solve(root, np.tile(np.eye(2), (len(dr), 1)))
            observed = np.linalg.solve(root, dr.ravel())
        theta, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
        if rank != 2:
            return None
        return theta, np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None


def _patch(image: ImageView, lo: NDArray[np.int64], hi: NDArray[np.int64]) -> ImageView:
    rows, cols = (slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    return ImageView(image.values[rows, cols], image.valid[rows, cols])


def _pyramid(image: ImageView, levels: int) -> tuple[InterpolationView, ...]:
    views = [image]
    while len(views) < levels:
        prev = views[-1]
        r, c = (n // 2 for n in prev.values.shape)
        if not r or not c:
            break
        valid = prev.valid[: 2 * r, : 2 * c].reshape(r, 2, c, 2).all(axis=(1, 3))
        data = np.where(prev.valid, prev.values, 0).astype(np.float64)
        values = data[: 2 * r, : 2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))
        views.append(ImageView(values, valid))
    return tuple(InterpolationView.prepare(view) for view in views)


def _template(
    image: InterpolationView,
    centre: NDArray[np.float64],
    offsets: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rc = centre + offsets
    valid = image.fixed_support(rc, 0)
    return offsets[valid], image.sample(rc[valid])
