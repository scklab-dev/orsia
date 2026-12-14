"""Clip footprint candidates, measure coverage and normalize overlap weights."""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import TYPE_CHECKING

import numpy as np
from shapely import area, intersection, union_all

from orsia_geometry.earth.footprints import require_footprint
from orsia_geometry.remap.contributions import IdentifiedContribution
from orsia_geometry.remap.status import RemapStatus

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Set

    from numpy.typing import NDArray
    from shapely import MultiPolygon, Polygon, STRtree

    from orsia_geometry.earth.footprints import ProjectedFootprints

__all__ = ["OverlapStencil", "footprint_overlap_stencil"]

_TILE_PAIRS = 32_768


@dataclass(frozen=True, slots=True)
class OverlapStencil:
    """Source contributions and coverage for a single target polygon.

    Attributes:
        status: `OK` for positive overlap with valid sources, `INVALID_SAMPLE` if
            all sources with positive overlap are invalid, or `NO_COVERAGE` if no
            source overlaps with positive area.
        covered_area_m2: Planar union area of the retained intersections in m².
            Positive for `OK`, zero otherwise.
        contributions: Distinct source IDs and their positive coefficients and
            individual overlap areas. Empty unless `OK`.
    """

    status: RemapStatus
    covered_area_m2: float
    contributions: tuple[IdentifiedContribution, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.status, RemapStatus) or self.status not in (
            RemapStatus.OK,
            RemapStatus.INVALID_SAMPLE,
            RemapStatus.NO_COVERAGE,
        ):
            raise ValueError(f"unsupported polygon overlap status: {self.status!r}")
        ok = self.status is RemapStatus.OK
        if ok != bool(self.contributions):
            raise ValueError("only an OK overlap stencil must contain contributions")
        area = self.covered_area_m2
        if not isfinite(area) or (area <= 0 if ok else area != 0):
            raise ValueError("covered area must be finite and positive at OK, zero otherwise")
        if any(c.overlap_m2 is None or c.coefficient <= 0 for c in self.contributions):
            raise ValueError(
                "overlap contributions require positive coefficients and overlap areas"
            )
        if len({c.source_id for c in self.contributions}) != len(self.contributions):
            raise ValueError("stencil contributors must be unique")


def footprint_overlap_stencil(
    source: ProjectedFootprints,
    *,
    footprint: Polygon | MultiPolygon,
    frame: tuple[float, float] | str,
    valid_source_ids: Set[int],
) -> OverlapStencil:
    """Return area-normalized contributions and planar union area in m².

    Source and target must share the same frame; neither is reprojected.
    Contributors follow `source.polygons` order. Only positive areas contribute.

    Args:
        source: Source polygons keyed by source ID.
        footprint: Target polygon or multipolygon in the source frame.
        frame: Projected frame of the target polygon.
        valid_source_ids: IDs of valid sources. An intersecting source outside this
            set counts as invalid.
    Returns:
        A stencil tagged with its coverage status and the union area in m².
    Raises:
        ValueError: Frame mismatch or invalid target polygon.
        FloatingPointError: A positive coefficient underflows.
    """
    ids, tree = source.indexed_polygons_in(frame)
    require_footprint(footprint)

    def valid(indices: NDArray[np.intp]) -> NDArray[np.bool_]:
        return np.fromiter(
            (ids[i] in valid_source_ids for i in indices), np.bool_, count=indices.size
        )

    tile = next(clip_targets(0, np.array([footprint], dtype=np.object_), tree, valid))
    if not tile.footprint.size:
        status = RemapStatus.INVALID_SAMPLE if tile.invalid_cells.size else RemapStatus.NO_COVERAGE
        return OverlapStencil(status, covered_area_m2=0.0)
    coefficients = normalised_overlap_weights(tile.areas.tolist())
    return OverlapStencil(
        RemapStatus.OK,
        covered_area_m2=float(tile.covered_area_m2(np.arange(tile.areas.size, dtype=np.intp))[0]),
        contributions=tuple(
            IdentifiedContribution(ids[i], coefficient, overlap)
            for i, coefficient, overlap in zip(
                tile.footprint.tolist(), coefficients, tile.areas.tolist(), strict=True
            )
        ),
    )


def normalised_overlap_weights(raw_weights: list[float]) -> list[float]:
    """Normalize a nonempty list of finite positive raw weights without sum overflow.

    Returns:
        Positive coefficients in input order.
    Raises:
        FloatingPointError: A positive coefficient underflows.
    """
    scale = max(raw_weights)
    scaled = [raw / scale for raw in raw_weights]
    total = fsum(scaled)
    coefficients = [raw / total for raw in scaled]
    if min(coefficients) == 0:
        raise FloatingPointError("a normalised overlap weight underflowed")
    return coefficients


@dataclass(frozen=True, slots=True)
class ClippedTile:
    """Positive-area valid clips in (target offset, source footprint) order.

    `start` and `size` locate the tile in the target sequence. `invalid_cells`
    lists target offsets with positive overlap only with invalid sources.
    """

    start: int
    size: int
    cell: NDArray[np.intp]
    footprint: NDArray[np.intp]
    portions: NDArray[np.object_]
    areas: NDArray[np.float64]
    invalid_cells: NDArray[np.intp]

    def covered_area_m2(self, retained: NDArray[np.intp]) -> NDArray[np.float64]:
        """Measure the coverage of an ordered subset of clips.

        Returns:
            The union area in m² for each target, in target order.
        """
        return _union_areas(self.size, self.cell[retained], self.portions[retained])


def clip_targets(
    start: int,
    targets: NDArray[np.object_],
    tree: STRtree,
    valid: Callable[[NDArray[np.intp]], NDArray[np.bool_]] | None,
) -> Iterator[ClippedTile]:
    """Yield ordered clips of indexed footprints against planar target polygons.

    Source and target coordinates share a metre-based frame. `start` is the
    first target's flat index. `valid` maps candidate source indices to a
    Boolean mask, or is None when all sources are valid.

    Yields:
        Clipped tiles in target order.
    """
    candidate_cell, candidate_footprint = tree.query(targets)
    if candidate_cell.size > _TILE_PAIRS and targets.size > 1:
        # Subdivide dense tiles before allocating the more expensive GEOS clips.
        del candidate_cell, candidate_footprint
        half = targets.size // 2
        yield from clip_targets(start, targets[:half], tree, valid)
        yield from clip_targets(start + half, targets[half:], tree, valid)
        return
    cell, footprint = candidate_cell, candidate_footprint
    selected = None if valid is None else valid(footprint)
    if selected is not None:
        cell, footprint = cell[selected], footprint[selected]
    order = np.lexsort((footprint, cell))
    cell, footprint = cell[order], footprint[order]
    keep, portions, areas = _positive_clips(targets[cell], tree.geometries[footprint])
    cell = cell[keep]
    invalid_cells = candidate_cell[:0]
    if selected is not None:
        # Invalid sources only matter where no valid clip has positive area.
        uncovered = np.ones(targets.size, dtype=np.bool_)
        uncovered[cell] = False
        unresolved = ~selected & uncovered[candidate_cell]
        invalid_cells = candidate_cell[unresolved]
        if invalid_cells.size:
            invalid, _, _ = _positive_clips(
                targets[invalid_cells], tree.geometries[candidate_footprint[unresolved]]
            )
            invalid_cells = invalid_cells[invalid]
    yield ClippedTile(start, targets.size, cell, footprint[keep], portions, areas, invalid_cells)


def _positive_clips(
    targets: NDArray[np.object_], sources: NDArray[np.object_]
) -> tuple[NDArray[np.bool_], NDArray[np.object_], NDArray[np.float64]]:
    portions = intersection(sources, targets)
    areas = area(portions)
    if not np.isfinite(areas).all():
        raise ValueError("overlap area must be finite")
    keep = areas > 0
    return keep, portions[keep], areas[keep]


def _union_areas(
    size: int, cells: NDArray[np.intp], portions: NDArray[np.object_]
) -> NDArray[np.float64]:
    covered = np.zeros(size, dtype=np.float64)
    counts = np.bincount(cells, minlength=size)
    starts = counts.cumsum() - counts
    # Group equal counts so a dense cell does not pad every other cell with empty slots.
    for count in np.unique(counts[counts > 0]):
        group = np.flatnonzero(counts == count)
        indices = starts[group, None] + np.arange(count, dtype=np.intp)
        covered[group] = area(union_all(portions[indices], axis=1))
    if not (np.isfinite(covered).all() and (covered >= 0).all()):
        raise ValueError("covered area must be finite and nonnegative")
    return covered
