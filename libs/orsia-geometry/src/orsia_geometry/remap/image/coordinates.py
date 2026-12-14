"""Invert a piecewise bilinear table of horizontal pixel-centre coordinates."""

from dataclasses import dataclass
from math import pi, tau

import numpy as np
from numpy.typing import NDArray
from shapely import STRtree, box, points

from orsia_foundations.precision import Float
from orsia_geometry.remap.status import RemapStatus

CENTRE_TOL = 1e-8  # native pixels
_ANGLE_TOL = 8 * np.finfo(np.float64).eps  # radians


@dataclass(frozen=True, slots=True, eq=False)
class _Support:
    origin: NDArray[np.intp]
    angles: NDArray[np.float64]
    tree: STRtree


@dataclass(frozen=True, slots=True, eq=False)
class ImageCoordinates:
    """Index complete cells and valid edges and centres not already in those cells."""

    cells: _Support
    rows: _Support
    columns: _Support
    centres: _Support

    @classmethod
    def from_centres(
        cls, lat: NDArray[Float], lon: NDArray[Float], valid: NDArray[np.bool_]
    ) -> ImageCoordinates:
        """Prepare inversion from aligned WGS84 angles in radians and their validity mask.

        Returns:
            The indexed cells, edges and isolated centres of the native coordinate table.
        Raises:
            ValueError: Adjacent valid centres span at least half a longitude turn.
        """
        angles = np.empty((*valid.shape, 2), dtype=np.float64)
        angles[..., 0] = _wrap(np.where(valid, lon, 0).astype(np.float64))
        angles[..., 1] = np.clip(lat.astype(np.float64), -pi / 2, pi / 2)
        # Invalid centres never enter the index; polar longitudes have no unique meaning.
        valid = valid & (np.abs(angles[..., 1]) < pi / 2)
        return cls._from_grid(angles, valid, True)

    @classmethod
    def from_planar_centres(
        cls, xy: NDArray[np.float64], valid: NDArray[np.bool_]
    ) -> ImageCoordinates:
        """Index normalized planar centres without periodic longitude treatment.

        Returns:
            Cells, edges and isolated centres for a Cartesian working coordinate system.
        """
        return cls._from_grid(xy, valid, False)

    @classmethod
    def _from_grid(
        cls, xy: NDArray[np.float64], valid: NDArray[np.bool_], periodic: bool
    ) -> ImageCoordinates:
        rows = valid[:-1, :] & valid[1:, :]
        cols = valid[:, :-1] & valid[:, 1:]
        cells = rows[:, :-1] & rows[:, 1:]
        isolated = valid.copy()
        isolated[:-1, :] &= ~rows
        isolated[1:, :] &= ~rows
        isolated[:, :-1] &= ~cols
        isolated[:, 1:] &= ~cols
        rows[:, :-1] &= ~cells
        rows[:, 1:] &= ~cells
        cols[:-1, :] &= ~cells
        cols[1:, :] &= ~cells
        return cls(
            _index(xy, cells, ((0, 0), (1, 0), (0, 1), (1, 1)), periodic),
            _index(xy, rows, ((0, 0), (1, 0)), periodic),
            _index(xy, cols, ((0, 0), (0, 1)), periodic),
            _index(xy, isolated, ((0, 0),), periodic),
        )

    def locate(
        self, lat: NDArray[np.float64], lon: NDArray[np.float64], transformed: NDArray[np.bool_]
    ) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
        """Locate target centres, counting shared edges and centres only once.

        `lat` and `lon` are in radians. `transformed` marks successful CRS conversions.

        Returns:
            Status and fractional (row, column) positions, NaN unless unique.
        """
        usable = transformed & (np.abs(lat) < pi / 2)
        target = np.column_stack((_wrap(lon[usable]), lat[usable]))
        return self._locate(target, usable, (0, -tau, tau))

    def locate_planar(
        self, xy: NDArray[np.float64], valid: NDArray[np.bool_]
    ) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
        """Locate finite targets in the normalized planar working coordinates.

        Returns:
            Status and fractional (row, column) positions in flattened target order.
        """
        return self._locate(xy[valid], valid, (0.0,))

    def _locate(
        self, target: NDArray[np.float64], usable: NDArray[np.bool_], shifts: tuple[float, ...]
    ) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
        smallest = np.full((len(target), 2), np.inf, dtype=np.float64)
        largest = np.full_like(smallest, -np.inf)
        chosen = np.full_like(smallest, np.nan)
        for shift in shifts:
            shifted = target + np.array([shift, 0], dtype=np.float64)
            query = points(shifted)
            for support, axis in (
                (self.cells, None),
                (self.rows, 0),
                (self.columns, 1),
                (self.centres, None),
            ):
                target_indices, patch = support.tree.query(query)
                if target_indices.size == 0:
                    continue
                for relative in _inverse(support.angles[patch], shifted[target_indices], axis):
                    usable_root = np.isfinite(relative[:, 0]) & np.isfinite(relative[:, 1])
                    index = target_indices[usable_root]
                    rc = support.origin[patch[usable_root]] + relative[usable_root]
                    close = np.abs(rc - np.rint(rc)) <= CENTRE_TOL
                    rc = np.where(close, np.rint(rc), rc)
                    np.minimum.at(smallest, index, rc)
                    np.maximum.at(largest, index, rc)
                    chosen[index] = rc
        found = np.isfinite(smallest[:, 0])
        ambiguous = np.any(largest - smallest > CENTRE_TOL, axis=1)
        status = np.full(usable.size, RemapStatus.INDETERMINATE, dtype=np.int8)
        status[usable] = np.where(
            ambiguous,
            RemapStatus.AMBIGUOUS,
            np.where(found, RemapStatus.OK, RemapStatus.OUT_OF_FIELD),
        )
        rc = np.full((usable.size, 2), np.nan, dtype=np.float64)
        rc[usable] = np.where((found & ~ambiguous)[:, None], chosen, np.nan)
        return status, rc


def _wrap(lon: NDArray[np.float64]) -> NDArray[np.float64]:
    # Avoid subtracting large constants from longitudes already in range.
    lon = lon.copy()
    outside = (lon < -pi) | (lon >= pi)
    wrapped = np.remainder(lon[outside], tau)
    lon[outside] = np.where(wrapped >= pi, wrapped - tau, wrapped)
    return lon


def _index(
    xy: NDArray[np.float64],
    mask: NDArray[np.bool_],
    offsets: tuple[tuple[int, int], ...],
    periodic: bool,
) -> _Support:
    r, c = np.nonzero(mask)
    vertices = np.stack([xy[r + dr, c + dc] for dr, dc in offsets], axis=1)
    # Put neighbouring longitudes in the same angular chart before forming each envelope.
    if periodic:
        delta = vertices[:, :, 0] - vertices[:, :1, 0]
        vertices[:, :, 0] += np.where(delta > pi, -tau, np.where(delta < -pi, tau, 0))
    low = np.min(vertices, axis=1)
    high = np.max(vertices, axis=1)
    if periodic and np.any(high[:, 0] - low[:, 0] >= pi - _ANGLE_TOL):
        raise ValueError("adjacent valid centres must span less than half a longitude turn")
    xmin, ymin = (low - _ANGLE_TOL).T
    xmax, ymax = (high + _ANGLE_TOL).T
    return _Support(np.column_stack((r, c)), vertices, STRtree(box(xmin, ymin, xmax, ymax)))


def _inverse(
    vertices: NDArray[np.float64], target: NDArray[np.float64], axis: int | None
) -> list[NDArray[np.float64]]:
    if vertices.shape[1] == 1:
        match = (np.abs(target - vertices[:, 0]) <= _ANGLE_TOL).all(axis=1)
        return [np.where(match[:, None], np.zeros_like(target), np.nan)]
    if axis is not None:
        return _edge_roots(target - vertices[:, 0], vertices[:, 1] - vertices[:, 0], axis)
    return _cell_roots(vertices, target)


def _cross(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _fractions(
    offset: NDArray[np.float64], span: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    # Solve offset = f * span using the component with the largest absolute span.
    axis = np.argmax(np.abs(span), axis=1)
    i = np.arange(len(span))
    denominator = span[i, axis]
    moving = np.abs(denominator) > _ANGLE_TOL
    with np.errstate(over="ignore"):
        f = np.divide(offset[i, axis], denominator, out=np.zeros_like(denominator), where=moving)
    in_range = (f >= -CENTRE_TOL) & (f <= 1 + CENTRE_TOL)
    f = np.clip(f, 0, 1)
    match = (np.abs(offset - f[:, None] * span) <= _ANGLE_TOL).all(axis=1)
    return np.where(in_range & match, f, np.nan), ~moving & match


def _edge_roots(
    offset: NDArray[np.float64], span: NDArray[np.float64], axis: int
) -> list[NDArray[np.float64]]:
    f, collapsed = _fractions(offset, span)
    rc = np.zeros_like(offset)
    rc[:, axis] = f
    other = rc.copy()
    other[:, axis] = np.where(collapsed, 1, np.nan)
    return [rc, other]


def _quadratic_roots(
    a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    quadratic = a != 0
    linear = ~quadratic & (b != 0)
    disc = b * b - 4 * a * c
    # A small negative discriminant can occur at a repeated root through roundoff.
    tolerance = 8 * np.finfo(np.float64).eps * (b * b + np.abs(4 * a * c))
    real = quadratic & (disc >= -tolerance)
    q = -0.5 * (b + np.copysign(np.sqrt(np.maximum(disc, 0)), b))
    first = np.full_like(a, np.nan)
    second = np.full_like(a, np.nan)
    with np.errstate(over="ignore"):
        np.divide(-c, b, out=first, where=linear)
        np.divide(q, a, out=first, where=real)
        np.divide(c, q, out=second, where=real & (q != 0))
    return first, second


def _cell_roots(
    vertices: NDArray[np.float64], target: NDArray[np.float64]
) -> list[NDArray[np.float64]]:
    origin, along_row, along_col, opposite = np.moveaxis(vertices, 1, 0)
    row, col = along_row - origin, along_col - origin
    twist = (opposite - along_row) - col
    offset = target - origin
    # Solve offset = row*r + (col + twist*r)*c by eliminating c with a cross product.
    a = _cross(row, twist)
    b = _cross(row, col) - _cross(offset, twist)
    c = -_cross(offset, col)
    roots = []
    for r in _quadratic_roots(a, b, c):
        # Each candidate must lie within the cell and reproduce both target coordinates.
        inside = (r >= -CENTRE_TOL) & (r <= 1 + CENTRE_TOL)
        r = np.where(inside, np.clip(r, 0, 1), 0)
        f, collapsed = _fractions(offset - r[:, None] * row, col + r[:, None] * twist)
        roots.append(np.column_stack((r, np.where(inside, f, np.nan))))
        roots.append(np.column_stack((r, np.where(inside & collapsed, 1, np.nan))))
    # If the polynomial vanishes identically, a matching level set meets the cell
    # boundary. Distinct boundary matches also detect a continuum of inverse positions.
    flat = (a == 0) & (b == 0) & (c == 0)
    if flat.any():
        p00, p10, p01, p11 = np.moveaxis(vertices[flat], 1, 0)
        for start, stop, axis, shift in (
            (p00, p10, 0, (0, 0)),
            (p01, p11, 0, (0, 1)),
            (p00, p01, 1, (0, 0)),
            (p10, p11, 1, (1, 0)),
        ):
            for edge in _edge_roots(target[flat] - start, stop - start, axis):
                rc = np.full_like(target, np.nan)
                rc[flat] = edge + np.array(shift, dtype=np.float64)
                roots.append(rc)
    return roots
