"""Masked normalized cross-correlation on images or windows."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.signal import correlate

from .transforms import FitRejection

if TYPE_CHECKING:
    from .estimation import ImageView


def correlation_shift(
    reference: ImageView,
    moving: ImageView,
    predicted: NDArray[np.float64],
    *,
    search_radius: int,
    min_overlap: int,
    min_score: float,
    peak_margin: float,
    subpixel: bool = False,
) -> NDArray[np.float64] | FitRejection:
    """Search for a full reference-to-moving shift near the predicted (row, column).

    Round the prediction and search within `search_radius` pixels per axis.
    Require `min_overlap` valid pairs, `min_score` and separation by more than
    `peak_margin` from nonadjacent peaks. Optionally refine a peak to subpixels.

    Returns:
        The shift in pixels, or the reason the search failed.
    """
    origin = np.asarray(reference.values.shape, dtype=np.int64) - 1
    last = np.asarray(moving.values.shape, dtype=np.int64) - 1
    centre = np.rint(predicted)
    lo = np.maximum(-origin, centre - search_radius)
    hi = np.minimum(last, centre + search_radius)
    if np.any(lo > hi):
        return FitRejection("insufficient_overlap", "search lies outside both views' overlap")
    rs, cs = (slice(int(a), int(b) + 1) for a, b in zip(lo + origin, hi + origin, strict=True))
    scores, overlap = _scores(reference, moving, min_overlap)
    domain = scores[rs, cs]
    peak = _peak(domain, overlap[rs, cs], min_score=min_score, peak_margin=peak_margin)
    if isinstance(peak, FitRejection):
        return peak
    translation = lo + peak
    return translation + _subpixel(domain, *peak) if subpixel else translation


def _normalized(image: ImageView) -> NDArray[np.float64]:
    values = np.where(image.valid, image.values, 0).astype(np.float64)
    scale = np.max(np.abs(values))
    if scale:
        values /= scale
        values[image.valid] -= np.mean(values[image.valid])
    return values


def _scores(
    reference: ImageView,
    moving: ImageView,
    min_overlap: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    ref, mov = _normalized(reference), _normalized(moving)
    a, b = reference.valid.astype(np.float64), moving.valid.astype(np.float64)
    count = np.rint(correlate(b, a, method="fft"))
    overlap = count >= min_overlap
    n = np.maximum(count, 1)
    rs, ms = correlate(b, ref, method="fft"), correlate(mov, a, method="fft")
    rr = correlate(b, ref**2, method="fft") - rs**2 / n
    mm = correlate(mov**2, a, method="fft") - ms**2 / n
    cross = correlate(mov, ref, method="fft") - rs * ms / n
    eps = np.finfo(np.float64).eps
    valid = overlap & (rr > eps * np.sum(ref**2)) & (mm > eps * np.sum(mov**2))
    scores = np.full(count.shape, -np.inf, dtype=np.float64)
    scores[valid] = np.clip(cross[valid] / np.sqrt(rr[valid] * mm[valid]), -1, 1)
    return scores, overlap


def _peak(
    scores: NDArray[np.float64],
    overlap: NDArray[np.bool_],
    *,
    min_score: float,
    peak_margin: float,
) -> tuple[int, int] | FitRejection:
    if not overlap.any():
        return FitRejection("insufficient_overlap", "no shift with enough valid pixel pairs")
    r, c = np.unravel_index(np.argmax(scores), scores.shape)
    row, col = int(r), int(c)
    peak = scores[row, col]
    if not np.isfinite(peak):
        return FitRejection("unidentifiable", "no textured overlap")
    if peak < min_score:
        return FitRejection("ambiguous", "best peak does not meet the minimum correlation")
    competitors = scores.copy()
    competitors[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2] = -np.inf
    if peak - np.max(competitors) <= peak_margin:
        return FitRejection("ambiguous", "competing nonadjacent correlation peaks")
    return row, col


def _subpixel(scores: NDArray[np.float64], r: int, c: int) -> NDArray[np.float64]:
    zero = np.zeros(2, dtype=np.float64)
    if r == 0 or c == 0 or r == scores.shape[0] - 1 or c == scores.shape[1] - 1:
        return zero
    tile = scores[r - 1 : r + 2, c - 1 : c + 2]
    if not np.isfinite(tile).all():
        return zero
    centre = tile[1, 1]
    cross = (tile[2, 2] - tile[2, 0] - tile[0, 2] + tile[0, 0]) / 4
    hessian = np.array(
        [
            [tile[2, 1] + tile[0, 1] - 2 * centre, cross],
            [cross, tile[1, 2] + tile[1, 0] - 2 * centre],
        ],
        dtype=np.float64,
    )
    if np.linalg.eigvalsh(hessian)[-1] >= 0:
        return zero
    gradient = np.array([tile[2, 1] - tile[0, 1], tile[1, 2] - tile[1, 0]], dtype=np.float64) / 2
    delta = -np.linalg.solve(hessian, gradient)
    return delta if np.max(np.abs(delta)) <= 1 else zero
