"""Bounded translation fitting on fixed valid bilinear support."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .transforms import FitRejection, PixelBounds

if TYPE_CHECKING:
    from .estimation import ImageView


@dataclass(frozen=True, slots=True, eq=False)
class InterpolationView:
    """Masked raster prepared for bilinear sampling and fixed-support checks."""

    raster: NDArray[np.float64]
    invalid_integral: NDArray[np.int64]

    @classmethod
    def prepare(cls, image: ImageView) -> InterpolationView:
        """Prepare bilinear samples from a masked view.

        Returns:
            A raster with invalid values zeroed and an integral count of invalid pixels.
        """
        raster = np.where(image.valid, image.values, 0).astype(np.float64)
        integral = np.pad(
            np.cumsum(np.cumsum(~image.valid, axis=0, dtype=np.int64), axis=1), ((1, 0), (1, 0))
        )
        return cls(raster, integral)

    def fixed_support(self, centres: NDArray[np.float64], radius: float) -> NDArray[np.bool_]:
        """Check the search box of per-axis pixel radius around each (row, column) centre.

        Returns:
            One boolean per centre, true if the whole interpolation stencil stays valid.
        """
        # The rectangle contains every nonzero interpolation neighbour across the search.
        low = np.floor(centres - radius)
        high = np.ceil(centres + radius)
        inside = np.all((low >= 0) & (high < self.raster.shape), axis=1)
        a, b = low[inside].astype(np.int64).T
        c, d = (high[inside].astype(np.int64) + 1).T
        n = self.invalid_integral
        inside[inside] = (n[c, d] - n[a, d] - n[c, b] + n[a, b]) == 0
        return inside

    def sample(self, rc: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate bilinear intensity at (N, 2) pixel coordinates on verified support.

        Returns:
            One interpolated value per coordinate.
        """
        return _sample(self.raster, rc)


@dataclass(frozen=True, slots=True, eq=False)
class LocalTranslationFit:
    """Correction in pixels, residual Jacobian and bounds of the fitted centres."""

    delta: NDArray[np.float64]
    jac: NDArray[np.float64]
    support: PixelBounds


def fit_local_translation(
    template: NDArray[np.float64],
    image: InterpolationView,
    centres: NDArray[np.float64],
    radius: float,
    min_overlap: int,
    sigma: float | None,
    gain_offset: bool,
) -> LocalTranslationFit | FitRejection:
    """Fit a per-axis correction around the given moving interpolation centres.

    Fit `template` on the centres that stay valid throughout the search radius.
    Scale intensity residuals by `sigma`, or fit in common normalized intensity
    units if it is absent. Optionally fit a nonnegative gain and a free offset
    (in the fitted intensity units) along with the correction.

    Returns:
        The fit on the fixed support, or the reason the fit failed.
    """
    valid = image.fixed_support(centres, radius)
    if np.count_nonzero(valid) < min_overlap:
        return FitRejection("insufficient_overlap", "not enough fixed valid interpolation support")
    rc = centres[valid]
    target = template[valid]
    raster = image.raster
    origin = np.zeros(2, dtype=np.intp)
    if sigma is None:
        raster, origin, target = _normalize_intensities(raster, rc, target, radius)
        sigma = 1.0
    if gain_offset:
        start = np.array([0, 0, 1, 0], dtype=np.float64)
        low = [-radius, -radius, 0, -np.inf]
        high = [radius, radius, np.inf, np.inf]
    else:
        start = np.zeros(2, dtype=np.float64)
        low, high = [-radius] * 2, [radius] * 2

    def residual(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        values = _sample(raster, (rc + theta[:2]) - origin)
        if gain_offset:
            values = theta[2] * values + theta[3]
        return (values - target) / sigma

    fit = least_squares(residual, start, bounds=(low, high), jac="3-point")
    if not fit.success or np.any(fit.active_mask):
        return FitRejection("non_convergence", "photometric solution failed or hit a search bound")
    # The solver's finite differences can straddle a knot outside the fitted cell.
    points = (rc + fit.x[:2]) - origin
    jac = _bilinear_gradient(raster, points)
    if gain_offset:
        jac = np.column_stack((fit.x[2] * jac, _sample(raster, points), np.ones_like(target)))
    jac /= sigma
    if np.linalg.matrix_rank(jac) < len(start):
        return FitRejection("unidentifiable", "photometric model is rank deficient")
    return LocalTranslationFit(np.asarray(fit.x[:2], dtype=np.float64), jac, _bounds(rc))


def _bilinear_gradient(raster: NDArray[np.float64], rc: NDArray[np.float64]) -> NDArray[np.float64]:
    # At a knot use the cell on the increasing side, except at the upper edge.
    lower = np.minimum(np.floor(rc).astype(np.intp), np.asarray(raster.shape) - 2)
    r, c = lower.T
    dr, dc = (rc - lower).T
    a, b = raster[r, c], raster[r, c + 1]
    d, e = raster[r + 1, c], raster[r + 1, c + 1]
    return np.column_stack(((1 - dc) * (d - a) + dc * (e - b), (1 - dr) * (b - a) + dr * (e - d)))


def _normalize_intensities(
    raster: NDArray[np.float64],
    rc: NDArray[np.float64],
    target: NDArray[np.float64],
    radius: float,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64]]:
    # Include every moving pixel the fixed centres can sample, but exclude the
    # rest of the raster. Scale before sampling and before applying gain/offset.
    lower = np.floor(np.min(rc, axis=0) - radius).astype(np.intp)
    r0, c0 = lower
    r1, c1 = np.ceil(np.max(rc, axis=0) + radius).astype(np.intp) + 1
    patch = raster[r0:r1, c0:c1]
    scale = max(float(np.max(np.abs(target))), float(np.max(np.abs(patch)))) or 1.0
    return patch / scale, lower, target / scale


def _sample(raster: NDArray[np.float64], rc: NDArray[np.float64]) -> NDArray[np.float64]:
    return map_coordinates(raster, rc.T, order=1, prefilter=False)


def _bounds(points: NDArray[np.float64]) -> PixelBounds:
    r0, c0 = np.min(points, axis=0)
    r1, c1 = np.max(points, axis=0)
    return PixelBounds((float(r0), float(c0)), (float(r1), float(c1)))
