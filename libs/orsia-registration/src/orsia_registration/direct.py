"""Estimate a complete translation directly from two masked images."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.fft import fftn
from skimage.registration import phase_cross_correlation

from orsia_foundations.precision import Float, FloatArray

from .correlation import correlation_shift
from .estimation import ImageView
from .photometric import InterpolationView, fit_local_translation
from .transforms import Affine, FitRejection, PixelBounds, TransformEstimate


@dataclass(frozen=True, slots=True)
class NormalizedCrossCorrelation:
    """Estimate an integer translation via normalized cross-correlation of valid pixel pairs.

    Both grids must have the same scale and axes but may differ in shape and
    origin. Search is centred on zero or on the rounded initial translation.
    `search_radius` is a per-axis radius in pixels. `min_overlap` is a valid
    pixel count; a peak needs `min_score` and must beat nonadjacent lags by
    more than `peak_margin`. The score is not a covariance.
    """

    search_radius: int
    min_overlap: int
    min_score: float
    peak_margin: float

    def __post_init__(self) -> None:
        if self.search_radius < 0 or self.min_overlap < 3:
            raise ValueError("expected nonnegative radius and at least three overlap pixels")
        if not -1 <= self.min_score <= 1 or not 0 <= self.peak_margin <= 2:
            raise ValueError("correlation thresholds outside their admissible intervals")

    def estimate(
        self,
        reference: ImageView,
        moving: ImageView,
        *,
        initial: TransformEstimate | None = None,
    ) -> TransformEstimate | FitRejection:
        """Search for a complete reference-to-moving translation.

        Returns:
            The coarse translation or a rejection of the search.
        Raises:
            ValueError: The method received a non-translation seed.
        """
        predicted = _translation_seed(initial)
        delta = correlation_shift(
            reference,
            moving,
            predicted.astype(np.float64),
            search_radius=self.search_radius,
            min_overlap=self.min_overlap,
            min_score=self.min_score,
            peak_margin=self.peak_margin,
        )
        if isinstance(delta, FitRejection):
            return delta
        return _overlap_estimate(reference, moving, delta)


@dataclass(frozen=True, slots=True)
class PhaseCorrelation:
    """Estimate a global translation from the phase-only cross-power spectrum.

    Use as a first stage on images of equal shape, with the same pixel scale and
    axes. Each view may have up to 1% invalid pixels (or one on a small grid),
    with no two touching even diagonally. Fill each defect with the mean of the
    in-bounds axial neighbours on a copy used only for the FFT. When filling is
    needed, use only common non-DC modes whose amplitude in each spectrum exceeds
    10% of its largest non-DC amplitude. This limits the influence of weak modes
    affected by filling. Use `NormalizedCrossCorrelation` for other masks.

    The FFT selects a principal (wrapped) lag, at a step of `1 / upsample_factor`
    pixels. A returned lag does not certify a unique physical shift for periodic,
    weakly textured or poorly overlapping images. No covariance is inferred.
    """

    upsample_factor: int = 1

    def __post_init__(self) -> None:
        if self.upsample_factor < 1:
            raise ValueError("upsample factor must be positive")

    def estimate(
        self,
        reference: ImageView,
        moving: ImageView,
        *,
        initial: TransformEstimate | None = None,
    ) -> TransformEstimate | FitRejection:
        """Estimate the relative lag from the full image pair.

        Returns:
            A coarse affine estimate or a rejection for insufficient directional information.
        Raises:
            ValueError: The views have different shapes, the masks fall outside the
                isolated-defect rule, or an initial estimate was supplied.
        """
        if initial is not None:
            raise ValueError("phase correlation is an unseeded initializer")
        if reference.values.shape != moving.values.shape:
            raise ValueError("phase correlation needs equal shapes")
        fully_valid = reference.valid.all() and moving.valid.all()
        a = reference.values if fully_valid else _filled_phase_values(reference)
        b = moving.values if fully_valid else _filled_phase_values(moving)
        if not all(
            _has_measured_variation(image, fully_valid=fully_valid) for image in (reference, moving)
        ):
            return FitRejection(
                "unidentifiable", "phase correlation needs measured variation along both axes"
            )
        if not fully_valid:
            spectra = _common_phase_spectra(a, b)
            if isinstance(spectra, FitRejection):
                return spectra
            a, b = spectra
        # skimage reports the shift to apply to the moving image, not its sampling map.
        shift, _, _ = phase_cross_correlation(
            a,
            b,
            upsample_factor=self.upsample_factor,
            normalization="phase",
            space="real" if fully_valid else "fourier",
        )
        return _overlap_estimate(reference, moving, -np.asarray(shift, dtype=np.float64))


def _filled_phase_values(image: ImageView) -> FloatArray[Float]:
    """Fill eligible single-pixel defects using only originally valid neighbours.

    Returns:
        The original values if fully valid, or a filled copy of the same dtype.
    Raises:
        ValueError: The mask falls outside the isolated-defect rule.
    """
    r, c = np.nonzero(~image.valid)
    if not r.size:
        return image.values
    unsupported = (
        "phase correlation supports only sparse isolated defects; use NormalizedCrossCorrelation"
    )
    if r.size > max(1, image.valid.size // 100) or r.size == image.valid.size:
        raise ValueError(unsupported)
    padded = np.pad(image.valid, 1, constant_values=True)
    if any(
        not padded[r + 1 + dr, c + 1 + dc].all()
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0)
    ):
        raise ValueError(unsupported)

    height, width = image.values.shape
    count = (r > 0).astype(np.intp) + (r < height - 1) + (c > 0) + (c < width - 1)
    mean = np.zeros(r.size, dtype=np.float64)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        inside = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
        mean[inside] += image.values[rr[inside], cc[inside]] / count[inside]
    values = image.values.copy()
    values[r, c] = mean
    return values


def _has_measured_variation(image: ImageView, *, fully_valid: bool) -> bool:
    """Check measured variation before using the filled view.

    Returns:
        Whether each axis has a valid adjacent pair with unequal intensities.
    """
    a, v = image.values, image.valid
    for lo, hi in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        left, right = a[lo], a[hi]
        if not fully_valid:
            pairs = v[lo] & v[hi]
            left, right = left[pairs], right[pairs]
        if not np.any(left != right):
            return False
    return True


def _common_phase_spectra(
    a: FloatArray[Float], b: FloatArray[Float]
) -> (
    tuple[NDArray[np.complex64 | np.complex128], NDArray[np.complex64 | np.complex128]]
    | FitRejection
):
    """Keep the common strong non-DC modes before phase normalization.

    Returns:
        Both filtered spectra or a rejection when the modes miss either axis.
    """
    fa, fb = fftn(a), fftn(b)
    fa[0, 0] = fb[0, 0] = 0
    amp_a, amp_b = np.abs(fa), np.abs(fb)
    keep = (amp_a > 0.10 * amp_a.max()) & (amp_b > 0.10 * amp_b.max())
    if not (keep[1:, :].any() and keep[:, 1:].any()):
        return FitRejection("unidentifiable", "phase correlation lacks common modes on both axes")
    fa[~keep] = 0
    fb[~keep] = 0
    return fa, fb


@dataclass(frozen=True, slots=True)
class PhotometricTranslation:
    """Refine a translation by bounded least squares on fixed bilinear support.

    Both images use the same pixel scale and axes. An optional initial estimate
    defines the centre of the search and must be a translation. A local optimum
    is not evidence of global uniqueness. If `fit_gain_offset` is true, compare
    reference intensity against gain times interpolated moving intensity plus offset.

    Supply `residual_sigma` only under a fixed IID intensity-residual model on
    the selected support. It is the standard deviation *after differencing* the
    two views under that model, not per-read noise. Without it, both views use a
    common numerical intensity scale, not a noise estimate. Covariance is
    linearized at the solution and remains unknown without `residual_sigma` or
    within 1e-6 pixels of a bilinear interpolation knot along either axis.
    Interpolation or shared readings can invalidate the IID model.
    """

    search_radius: float
    min_overlap: int
    residual_sigma: float | None = None
    fit_gain_offset: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.search_radius < np.inf or self.min_overlap < (
            5 if self.fit_gain_offset else 3
        ):
            raise ValueError("positive search radius and sufficient overlap count required")
        if self.residual_sigma is not None and not 0 < self.residual_sigma < np.inf:
            raise ValueError("residual standard deviation must be finite and positive")

    def estimate(
        self,
        reference: ImageView,
        moving: ImageView,
        *,
        initial: TransformEstimate | None = None,
    ) -> TransformEstimate | FitRejection:
        """Fit a complete subpixel translation without borrowing initial covariance.

        Returns:
            A local estimate or an expected rejection for loss of support, rank or convergence.
        Raises:
            ValueError: An initial transform is supplied that is not a translation.
        """
        predicted = _translation_seed(initial)
        rc = np.argwhere(reference.valid).astype(np.float64)
        fit = fit_local_translation(
            reference.values[reference.valid].astype(np.float64),
            InterpolationView.prepare(moving),
            rc + predicted,
            self.search_radius,
            self.min_overlap,
            self.residual_sigma,
            self.fit_gain_offset,
        )
        if isinstance(fit, FitRejection):
            return fit
        delta = predicted + fit.delta
        covariance = None
        if self.residual_sigma is not None and not np.any(np.abs(delta - np.rint(delta)) <= 1e-6):
            _, s, vh = np.linalg.svd(fit.jac, full_matrices=False)
            kin = vh[:, :2].T / s
            covariance = kin @ kin.T
        r0, c0 = np.asarray(fit.support.lower_rc) - predicted
        r1, c1 = np.asarray(fit.support.upper_rc) - predicted
        return TransformEstimate.from_translation(
            delta,
            PixelBounds((float(r0), float(c0)), (float(r1), float(c1))),
            covariance,
        )


def _translation_seed(initial: TransformEstimate | None) -> FloatArray[np.float64]:
    if initial is None:
        return np.zeros(2, dtype=np.float64)
    transform = initial.transform
    if not isinstance(transform, Affine) or not np.array_equal(
        transform.matrix[:, :2], np.eye(2, dtype=transform.matrix.dtype)
    ):
        raise ValueError("translation search requires an affine seed with identity linear part")
    return transform.matrix[:, 2].astype(np.float64)


def _overlap_estimate(
    reference: ImageView, moving: ImageView, delta: FloatArray[Float]
) -> TransformEstimate:
    r0, c0 = np.maximum(0, -delta)
    r1, c1 = np.minimum(
        np.asarray(reference.values.shape) - 1, np.asarray(moving.values.shape) - 1 - delta
    )
    return TransformEstimate.from_translation(
        delta, PixelBounds((float(r0), float(c0)), (float(r1), float(c1)))
    )
