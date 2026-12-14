"""Compare registration seeds against known subpixel translations on synthetic scenes.

Run from the workspace root with `devbox run -- just python scripts/compare_phase_masks.py`.
Use the locked NumPy, SciPy and scikit-image versions. The 64 seeds per texture are
independent of the exploratory trials. The same scenes and masks go to both methods.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import fourier_shift, gaussian_filter

from orsia_registration import FitRejection, ImageView, NormalizedCrossCorrelation, PhaseCorrelation

_SHAPE = (65, 73)
_TRIALS = 64
_CASES = (
    "complete",
    "single corner",
    "single interior",
    "47 isolated",
    "94 isolated",
    "47 in a column",
    "hole",
    "swath edge",
)


def _mask(rng: np.random.Generator, case: str, *, moving: bool) -> NDArray[np.bool_]:
    valid = np.ones(_SHAPE, dtype=np.bool_)
    match case:
        case "single corner":
            valid[0, 0] = False
        case "single interior":
            valid[(25, 37) if moving else (30, 24)] = False
        case "47 isolated" | "94 isolated":
            count = 47 if case == "47 isolated" else 94
            # Random locations on a stride-two lattice keep all defects isolated.
            sites = valid[1:-1:2, 1:-1:2]
            r, c = np.unravel_index(rng.choice(sites.size, count, replace=False), sites.shape)
            sites[r, c] = False
        case "47 in a column":
            valid[:47, 26] = False
        case "hole":
            valid[24:30, 26:34] = False
        case "swath edge":
            valid[:, : 4 if moving else 3] = False
    return valid


def _phase_error(
    method: PhaseCorrelation, reference: ImageView, moving: ImageView, truth: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    try:
        result = method.estimate(reference, moving)
    except ValueError as error:
        if "sparse isolated defects" not in str(error):
            raise
        return None
    return (
        None if isinstance(result, FitRejection) else result.transform(np.zeros_like(truth)) - truth
    )


def _summarize(errors: list[NDArray[np.float64]]) -> str:
    if not errors:
        return f"{_TRIALS} rejected"
    residuals = np.stack(errors)
    row, col = residuals.mean(axis=0)
    distance = np.linalg.norm(residuals, axis=1)
    return (
        f"bias (r,c) [{row:+.3f}, {col:+.3f}] px, p95 {np.quantile(distance, 0.95):.3f} px, "
        f"false {np.count_nonzero(distance > 1)}/{len(errors)}, rejected {_TRIALS - len(errors)}"
    )


def main() -> None:
    """Print signed bias, 95th-percentile error, false fits and rejections by case."""
    phase = PhaseCorrelation(upsample_factor=20)
    ncc = NormalizedCrossCorrelation(
        search_radius=7, min_overlap=2500, min_score=0.2, peak_margin=0.01
    )
    for crop, sigma in ((False, 0.0), (False, 2.5), (True, 0.8), (True, 2.5)):
        print(f"\n{'cropped' if crop else 'periodic'}, Gaussian sigma={sigma} px")
        scores: dict[str, tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]] = {
            case: ([], []) for case in _CASES
        }
        for seed in range(100, 100 + _TRIALS):
            rng = np.random.default_rng(seed)
            truth = rng.uniform(-5.9, 5.9, 2)
            # Make a Fourier-shifted pair before cropping to model non-periodic boundaries.
            shape = (_SHAPE[0] + 20, _SHAPE[1] + 20) if crop else _SHAPE
            a = gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
            b = np.fft.ifftn(fourier_shift(np.fft.fftn(a), truth)).real
            if crop:
                a, b = a[10:-10, 10:-10], b[10:-10, 10:-10]
            for case, (phase_errors, ncc_errors) in scores.items():
                reference = ImageView(a, _mask(rng, case, moving=False))
                moving = ImageView(b, _mask(rng, case, moving=True))
                phase_error = _phase_error(phase, reference, moving, truth)
                if phase_error is not None:
                    phase_errors.append(phase_error)
                fit = ncc.estimate(reference, moving)
                if not isinstance(fit, FitRejection):
                    ncc_errors.append(fit.transform(np.zeros_like(truth)) - truth)
        for case, (phase_errors, ncc_errors) in scores.items():
            print(
                f"{case:>14s} | phase: {_summarize(phase_errors)} | NCC: {_summarize(ncc_errors)}"
            )


if __name__ == "__main__":
    main()
