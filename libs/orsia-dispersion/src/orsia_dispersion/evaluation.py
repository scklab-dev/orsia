"""Integrate passive Gaussian mass and its vertical moment over cell-layer volumes."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import log_ndtr, logsumexp

from .puffs.population import GaussianPuffs
from .stationary import StationaryGaussianPlume, _rise_parameters, stationary_shape

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from orsia_foundations.arrays import Float64Vector, FloatCube, FloatDenseMatrix
    from orsia_foundations.precision import FloatArray

_RTOL = 1e-7
_ATOL = 1e-12
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_NODES.setflags(write=False)
_WEIGHTS.setflags(write=False)


def pixel_layer_moments(
    field: StationaryGaussianPlume | GaussianPuffs,
    *,
    x_edges_m: Float64Vector,
    y_edges_m: Float64Vector,
    layer_interfaces_m: Float64Vector,
    relief_z_m: FloatDenseMatrix[np.float64] | None = None,
) -> tuple[FloatCube[np.float64], FloatCube[np.float64]]:
    """Integrate the field above the supplied relief in each horizontal cell and layer.

    All axes and relief use the same local Cartesian frame and vertical datum, in metres.
    For the stationary plume, x points downwind. `relief_z_m` has shape `(y, x)`;
    None applies no terrain cut and NaN marks unknown relief. The model's reflection
    plane remains fixed independently of the terrain.

    Returns:
        Mass per full horizontal cell area (kg/m²) and its first vertical moment per
        area (kg/m), both as independent float64 arrays indexed by `(y, x, layer)`.
        Established zero is distinct from NaN when the unknown relief affects a layer.
    Raises:
        ValueError: Grid coordinates, dimensions or horizontal areas are invalid.
        RuntimeError: A numerical integral fails to converge or is nonfinite.
    """
    for axis in (x_edges_m, y_edges_m, layer_interfaces_m):
        _require_axis(axis)
    x, y = x_edges_m, y_edges_m
    z = layer_interfaces_m
    shape = (y.size - 1, x.size - 1, z.size - 1)
    if relief_z_m is not None and (
        relief_z_m.shape != shape[:2]
        or relief_z_m.dtype != np.float64
        or np.isinf(relief_z_m).any()
    ):
        raise ValueError("relief must match the horizontal grid in float64 with no infinity")
    a, b = _rectangles(x, y)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        area = np.prod(b - a, axis=1)
    if not (np.isfinite(area) & (area > 0)).all():
        raise ValueError("all horizontal areas must be finite and positive")
    relief = (
        np.full(a.shape[0], -np.inf, dtype=np.float64) if relief_z_m is None else relief_z_m.ravel()
    )
    result = _evaluate(field, a, b, z, relief)
    # Subnormal mass does not retain a reliable relative centroid. Zero both quantities.
    result[:, result[0] < np.finfo(np.float64).tiny] = 0
    return result[0].reshape(shape), result[1].reshape(shape)


def _evaluate(
    field: StationaryGaussianPlume | GaussianPuffs,
    a: FloatDenseMatrix[np.float64],
    b: FloatDenseMatrix[np.float64],
    z: Float64Vector,
    relief: Float64Vector,
) -> FloatArray[np.float64]:
    result = np.zeros((2, relief.size, z.size - 1), dtype=np.float64)
    scale = max(1.0, float(np.max(np.abs(z))))
    potential = np.ones(relief.shape, dtype=np.bool_)
    if isinstance(field, StationaryGaussianPlume):
        floor = field.ground_altitude_m
        potential &= (b[:, 0] > field.source_x_m) & (field.emission_rate_kg_s > 0)
    else:
        floor = 0.0 if field.boundary == "reflecting" else -np.inf
        potential &= field.masses_kg.size > 0
    known = ~np.isnan(relief) & potential
    layers = z[1:] > floor
    unknown = np.isnan(relief) & potential
    result[:, unknown[:, None] & layers] = np.nan
    selected = np.flatnonzero(known) if layers.any() else np.empty(0, dtype=np.intp)
    for first in range(0, selected.size, 128):
        block = selected[first : first + 128]
        lo = np.minimum(np.maximum(np.maximum(z[:-1], relief[block, None]), floor), z[1:])
        hi = np.broadcast_to(z[1:], lo.shape)
        if isinstance(field, StationaryGaussianPlume):
            value = _stationary_pixels(field, a[block], b[block], lo, hi, scale)
        else:
            value = _puff_pixels(field, a[block], b[block], lo, hi, scale)
        result[:, block] = value
    if not np.isfinite(result[:, known]).all():
        raise RuntimeError("mass moments must be finite on established support")
    return result


def _rectangles(
    x: Float64Vector, y: Float64Vector
) -> tuple[FloatDenseMatrix[np.float64], FloatDenseMatrix[np.float64]]:
    x0, y0 = np.meshgrid(x[:-1], y[:-1])
    x1, y1 = np.meshgrid(x[1:], y[1:])
    return np.column_stack((x0.ravel(), y0.ravel())), np.column_stack((x1.ravel(), y1.ravel()))


def _require_axis(axis: Float64Vector) -> None:
    if (
        axis.dtype != np.float64
        or axis.ndim != 1
        or axis.size < 2
        or not np.isfinite(axis).all()
        or np.any(axis[1:] <= axis[:-1])
    ):
        raise ValueError("grid axes must be finite strictly increasing float64 vectors")


def _quadrature(
    function: Callable[[float], FloatArray[np.float64]],
    lower: float,
    upper: float,
    rtol: float,
    atol: float,
    points: list[float] | None = None,
) -> FloatArray[np.float64]:
    value, error, info = quad_vec(
        function,
        lower,
        upper,
        epsrel=rtol,
        epsabs=atol,
        norm="max",
        limit=512 + len(points or ()),
        points=points,
        cache_size=8_000_000,
        workers=1,
        full_output=True,
    )
    if not info.success or not np.isfinite(value).all():
        raise RuntimeError(
            f"pixel integration failed: status={info.status}, estimated error={error}"
        )
    return np.asarray(value, dtype=np.float64)


def _kernels(
    field: GaussianPuffs,
) -> Iterator[tuple[Float64Vector, FloatDenseMatrix[np.float64], float]]:
    for centre, chol, mass in zip(
        field.centres_m, np.linalg.cholesky(field.covariances_m2), field.masses_kg, strict=True
    ):
        yield centre, chol, float(mass)
        if field.boundary == "reflecting":
            yield centre * np.array([1, 1, -1], dtype=np.float64), chol, float(mass)


def _puff_pixels(
    field: GaussianPuffs,
    lo: FloatDenseMatrix[np.float64],
    hi: FloatDenseMatrix[np.float64],
    lower: FloatDenseMatrix[np.float64],
    upper: FloatDenseMatrix[np.float64],
    scale: float,
) -> FloatArray[np.float64]:
    result = np.zeros((2, *lower.shape), dtype=np.float64)
    area = np.prod(hi - lo, axis=1)
    count = max(1, field.masses_kg.size * (2 if field.boundary == "reflecting" else 1))
    for centre, chol, mass in _kernels(field):
        if not np.count_nonzero(np.tril(chol, -1)):
            sd_xy = np.diag(chol)[:2]
            probability = np.exp(
                _normal_interval_log_probability(
                    (lo - centre[:2]) / sd_xy, (hi - centre[:2]) / sd_xy
                )
            )
            horizontal = probability.prod(axis=1) * mass / area
            p, j = _normal_moments(np.asarray(centre[2]), np.asarray(chol[2, 2]), lower, upper)
            result += np.stack((p, j)) * horizontal[None, :, None]
            continue
        for i in range(len(area)):
            amplitude = mass / area[i]
            atol = _ATOL / count / max(amplitude, np.finfo(np.float64).tiny)
            cell = _PuffCell(centre, chol, lo[i], hi[i], lower[i], upper[i], scale, float(atol))
            result[:, i] += amplitude * cell.integrate()
    return result


@dataclass(frozen=True, slots=True, eq=False)
class _PuffCell:
    centre: Float64Vector
    chol: FloatDenseMatrix[np.float64]
    lo: Float64Vector
    hi: Float64Vector
    lower: Float64Vector
    upper: Float64Vector
    scale: float
    atol: float

    def integrate(self) -> FloatDenseMatrix[np.float64]:
        centre, chol = self.centre, self.chol
        a, b = (self.lo[0] - centre[0]) / chol[0, 0], (self.hi[0] - centre[0]) / chol[0, 0]
        cuts = np.r_[
            _crossings(
                np.array([self.lo[1], self.hi[1]], dtype=np.float64),
                centre[1],
                chol[1, 0],
                chol[1, 1],
            ),
            _crossings(
                np.r_[self.lower, self.upper],
                centre[2],
                chol[2, 0],
                np.hypot(chol[2, 1], chol[2, 2]),
            ),
        ]
        value = _quadrature(
            self._along_x,
            float(a),
            float(b),
            _RTOL / 4,
            self.atol / 4,
            _breaks(float(a), float(b), cuts),
        )
        value[1] *= self.scale
        return value

    def _along_x(self, x: float) -> FloatDenseMatrix[np.float64]:
        centre, chol = self.centre, self.chol
        mean_y = centre[1] + chol[1, 0] * x
        a, b = (self.lo[1] - mean_y) / chol[1, 1], (self.hi[1] - mean_y) / chol[1, 1]
        mean_z = centre[2] + chol[2, 0] * x
        sigma_z = np.asarray(chol[2, 2])

        def vertical(mean: float) -> FloatDenseMatrix[np.float64]:
            p, j = _normal_moments(
                np.asarray(mean, dtype=np.float64), sigma_z, self.lower, self.upper
            )
            return np.stack((p, j / self.scale))

        if chol[2, 1] == 0:
            probability = np.exp(
                _normal_interval_log_probability(np.asarray([a]), np.asarray([b]))
            )[0]
            value = vertical(float(mean_z)) * probability
        else:

            def along_y(y: float) -> FloatDenseMatrix[np.float64]:
                return vertical(float(mean_z + chol[2, 1] * y)) * _normal_pdf(np.asarray(y))

            cuts = _crossings(np.r_[self.lower, self.upper], mean_z, chol[2, 1], chol[2, 2])
            value = _quadrature(
                along_y,
                float(a),
                float(b),
                _RTOL / 4,
                self.atol / 4,
                _breaks(float(a), float(b), cuts),
            )
        return value * _normal_pdf(np.asarray(x))


def _stationary_pixels(
    field: StationaryGaussianPlume,
    lo: FloatArray[np.float64],
    hi: FloatArray[np.float64],
    lower: FloatArray[np.float64],
    upper: FloatArray[np.float64],
    scale: float,
) -> FloatArray[np.float64]:
    result = np.zeros((2, *lower.shape), dtype=np.float64)
    a = np.maximum(lo[:, 0] - field.source_x_m, 0)
    b = np.maximum(hi[:, 0] - field.source_x_m, a)
    middle = np.clip(field.source_regularization_m, a, b)
    area = np.prod(hi - lo, axis=1)
    length = (
        None
        if field.removal_timescale_s is None
        else field.wind_speed_m_s * field.removal_timescale_s
    )
    mass_per_length = field.emission_rate_kg_s / field.wind_speed_m_s
    for start, stop, decay_length in ((a, middle, None), (middle, b, length)):
        if decay_length == 0 or not np.any(stop > start):
            continue
        width_at_zero, fraction = _stationary_mapping(stop - start, decay_length)
        amount = np.full(start.shape, mass_per_length, dtype=np.float64)
        if decay_length is not None and isfinite(decay_length):
            amount *= np.exp(-np.maximum(start - field.source_regularization_m, 0) / decay_length)

        def integrand(
            t: float,
            start: FloatArray[np.float64] = start,
            width_at_zero: FloatArray[np.float64] = width_at_zero,
            fraction: FloatArray[np.float64] = fraction,
            amount: FloatArray[np.float64] = amount,
        ) -> FloatArray[np.float64]:
            inverse = 1 / (1 - t * fraction)
            centre, sy, sz = stationary_shape(field, start + t * width_at_zero * inverse)
            cross = np.exp(
                _normal_interval_log_probability(
                    (lo[:, 1] - field.source_y_m) / sy, (hi[:, 1] - field.source_y_m) / sy
                )
            )
            jacobian_density = width_at_zero * (inverse**2 * np.exp(-t * fraction * inverse))
            weight = amount * cross * jacobian_density / area
            out = np.zeros((2, *lower.shape), dtype=np.float64)
            for z in (centre, 2 * field.ground_altitude_m - centre):
                p, j = _normal_moments(z[:, None], sz[:, None], lower, upper)
                out[0] += weight[:, None] * p
                out[1] += weight[:, None] * j / scale
            return out

        cuts = _rise_breaks(field, lower, upper, start, stop, width_at_zero, fraction)
        result += _quadrature(integrand, 0.0, 1.0, _RTOL, _ATOL / 2, cuts)
    result[1] *= scale
    return result


def _rise_breaks(
    field: StationaryGaussianPlume,
    lower: FloatArray[np.float64],
    upper: FloatArray[np.float64],
    start: Float64Vector,
    stop: Float64Vector,
    width_at_zero: Float64Vector,
    fraction: Float64Vector,
) -> list[float]:
    """Locate layer crossings and their Gaussian shoulders in the mapped interval.

    Returns:
        Distinct quadrature breaks in increasing order for the cell block.
    """
    coefficient, final = _rise_parameters(field)
    if coefficient == 0 or np.all(stop <= field.source_regularization_m):
        return []
    # Invert the rising part of the Briggs law at each terrain-clipped face.
    base = field.ground_altitude_m + field.stack_height_m
    heights = np.column_stack((lower, upper)) - base
    cells, faces = np.nonzero((heights > 0) & (heights <= final))
    rise = heights[cells, faces]
    distance = (rise / coefficient) ** 1.5
    _, _, sigma = stationary_shape(field, distance)
    # A crossing alone leaves the tails next to a potentially very long interval.
    offsets = np.array([-8, 0, 8], dtype=np.float64)
    levels = np.clip(rise[:, None] + sigma[:, None] * offsets, 0, final)
    delta = (levels / coefficient) ** 1.5 - start[cells, None]
    rows, cols = np.nonzero((delta > 0) & (delta < (stop - start)[cells, None]))
    length = delta[rows, cols]
    indices = cells[rows]
    t = length / (width_at_zero[indices] + length * fraction[indices])
    return np.unique(t).tolist()


def _stationary_mapping(
    width: Float64Vector, decay_length: float | None
) -> tuple[Float64Vector, Float64Vector]:
    if decay_length is None or not isfinite(decay_length):
        return width, np.zeros_like(width)
    # Map distance from the cell's start with u = distance / (L + distance).
    # Quadrature samples u = t * fraction without stretching the exponential's
    # first few e-folds into an undetectably narrow interval in a wide cell.
    small, large = np.minimum(width, decay_length), np.maximum(width, decay_length)
    width_at_zero = small / (1 + small / large)  # L * width / (L + width)
    return width_at_zero, width_at_zero / decay_length


def _breaks(lower: float, upper: float, extra: FloatArray[np.float64] | None = None) -> list[float]:
    values = np.array([-32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32], dtype=np.float64)
    if extra is not None:
        values = np.r_[values, extra]
    return [float(x) for x in np.unique(values) if lower < x < upper]


def _crossings(
    edges: FloatArray[np.float64], mean: float, slope: float, sigma: float
) -> FloatArray[np.float64]:
    if slope == 0:
        return np.empty(0, dtype=np.float64)
    # Seed both faces and shoulders of a narrow conditional Gaussian. Without
    # these breaks a nearly singular tilted kernel can fall between every node.
    shoulders = np.array([-8, -2, 0, 2, 8], dtype=np.float64) * sigma
    return ((edges[:, None] - mean + shoulders) / slope).ravel()


def _normal_interval_log_probability(
    lower: FloatArray[np.float64], upper: FloatArray[np.float64]
) -> FloatArray[np.float64]:
    """Compute stable log probabilities for finite standard-normal intervals.

    Args:
        lower: Lower standardized endpoints, any shape.
        upper: Upper endpoints of the same shape, greater than or equal to lower.
            Internal callers establish finite ordered support before this operation.

    Returns:
        Log probabilities with the input shape. Equal endpoints give negative infinity.
        Tail subtraction uses log CDFs; narrow intervals use positive Gaussian quadrature.
    """
    lo, hi = np.minimum(lower, upper), np.maximum(lower, upper)
    # Use the negative tail in both hemispheres to avoid subtraction of CDFs near one.
    left = np.where(lo > 0, -hi, lo)
    right = np.where(lo > 0, -lo, hi)
    log_left, log_right = log_ndtr(left), log_ndtr(right)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = log_right + np.log(-np.expm1(log_left - log_right))
    width = hi - lo
    middle = lo + width / 2
    narrow = (width > 0) & (width * (1 + np.abs(middle)) < 0.1)
    if np.any(narrow):
        nodes, weights = _NODES, _WEIGHTS
        values = middle[narrow, None] + width[narrow, None] / 2 * nodes
        result[narrow] = (
            np.log(width[narrow] / 2)
            - 0.5 * np.log(2 * np.pi)
            + logsumexp(-0.5 * values**2 + np.log(weights), axis=-1)
        )
    return result


def _normal_pdf(x: FloatArray[np.float64]) -> FloatArray[np.float64]:
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)


def _normal_moments(
    mean: FloatArray[np.float64],
    sigma: FloatArray[np.float64],
    lower: FloatArray[np.float64],
    upper: FloatArray[np.float64],
) -> tuple[FloatArray[np.float64], FloatArray[np.float64]]:
    a, b = (lower - mean) / sigma, (upper - mean) / sigma
    probability = np.exp(_normal_interval_log_probability(a, b))
    # Stable difference of endpoint densities, including same-tail narrow layers.
    la, lb = -0.5 * a**2, -0.5 * b**2
    delta = (
        np.sign(la - lb)
        * np.exp(np.maximum(la, lb))
        * (-np.expm1(-np.abs(la - lb)))
        / np.sqrt(2 * np.pi)
    )
    centroid = mean + sigma * np.divide(
        delta, probability, out=np.zeros_like(delta), where=probability > 0
    )
    # Avoid cancellation in the first moment of very thin layers. The same
    # positive eight-point rule is used for narrow interval probabilities.
    width = b - a
    narrow = (width > 0) & (width * (1 + np.abs((a + b) / 2)) < 0.1)
    if np.any(narrow):
        nodes, weights = _NODES, _WEIGHTS
        z = (
            np.broadcast_to(lower, a.shape)[narrow, None]
            + (np.broadcast_to(upper, a.shape) - lower)[narrow, None] * (nodes + 1) / 2
        )
        standardized = a[narrow, None] + width[narrow, None] * (nodes + 1) / 2
        log_weight = -0.5 * standardized**2
        w = weights * np.exp(log_weight - log_weight.max(axis=-1, keepdims=True))
        centroid[narrow] = np.sum(w * z, axis=-1) / w.sum(axis=-1)
    centroid = np.clip(centroid, lower, upper)
    return probability, probability * centroid
