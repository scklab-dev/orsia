"""Import or assemble radiometric bands in an explicitly identified image frame."""

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.indexing import checked_positions
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.precision import require_float_dtype
from orsia_geometry.footprints import PixelFootprints, PixelFootprintStatus
from orsia_geometry.grids import CenterGrid
from orsia_instrument.reads import MeasurementStatus, ReadFlag

from .measure import MeasurementErrors, ReadProjection, compose_response, project_errors
from .placement import ReadPlacement

if TYPE_CHECKING:
    from orsia_foundations.arrays import FloatDenseMatrix, IndexVector, MaskRC, UInt8RC
    from orsia_foundations.indexing import Positions
    from orsia_foundations.measurement import MeasurementResponse
    from orsia_foundations.timebase import TemporalSupports
    from orsia_geometry.sights import GroundLocations
    from orsia_instrument.reads import CalibratedReads
    from orsia_instrument.scheduling import ReadSchedule

    from .placement import ImagePlacement


@dataclass(frozen=True, slots=True, eq=False)
class BandImage:
    """Equivalent spectral radiance in W m^-2 sr^-1 nm^-1 on an image placement.

    Values, admission, flags and codes are read-only C-order snapshots. Only `valid_rc`
    determines radiometric admission; incomplete support can carry a usable value.
    Optional support, response, errors and read projection use the same flattened
    position order. The projection retains native reads independently of response.
    `band_id` identifies the mounted filter, or is absent for unlabelled imports.
    """

    quantity: ClassVar[str] = "radiance"
    unit: ClassVar[str] = "W m^-2 sr^-1 nm^-1"
    values_rc: FloatDenseMatrix
    valid_rc: MaskRC
    flags_rc: np.ndarray[tuple[int, int], np.dtype[np.uint32]]
    status_rc: UInt8RC
    placement: ImagePlacement
    temporal_support: TemporalSupports | ReadPlacement | None = None
    response: MeasurementResponse | None = None
    errors: MeasurementErrors | None = None
    read_projection: ReadProjection | None = None
    band_id: str | None = None

    def __post_init__(self) -> None:
        space = self.space
        shape = self.placement.shape_rc
        require_float_dtype(self.values_rc.dtype)
        if self.values_rc.shape != shape:
            raise ValueError("values must match the placement shape")
        for name, dtype in (
            ("valid_rc", np.bool_),
            ("flags_rc", np.uint32),
            ("status_rc", np.uint8),
        ):
            array = getattr(self, name)
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(f"{name} must match the placement shape and dtype")
        if np.any(self.status_rc > MeasurementStatus.UNPLACED):
            raise ValueError("unsupported measurement status code")
        if np.any(self.flags_rc & ~np.uint32(sum(ReadFlag))):
            raise ValueError("unsupported read flag bit")
        if not np.isfinite(self.values_rc[self.valid_rc]).all():
            raise ValueError("admitted values must be finite")
        size = prod(shape)
        if self.read_projection is not None and self.read_projection.weights.shape[0] != size:
            raise ValueError("read projection must have one row per cell")
        if self.temporal_support is not None:
            temporal = self.temporal_support
            n = (
                temporal.read_indices.size
                if isinstance(temporal, ReadPlacement)
                else temporal.epoch_index.size
            )
            if n != size:
                raise ValueError("temporal support must have one position per cell")
        if self.response is not None:
            if (
                self.response.space != space
                or self.response.domain.shape != (size,)
                or self.response.domain.dtype != np.bool_
            ):
                raise ValueError("response must share the band measurement space")
        if self.errors is not None and self.errors.space != space:
            raise ValueError("errors must share the band measurement space")
        for name in ("values_rc", "valid_rc", "flags_rc", "status_rc"):
            array = getattr(self, name).copy(order="C")
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def space(self) -> MeasurementSpace:
        """The two-dimensional C-order measurement space of the band."""
        return MeasurementSpace(
            ("row", "column"), self.placement.shape_rc, self.quantity, self.unit
        )


def _assemble_band(
    reads: CalibratedReads,
    placement: ImagePlacement,
    read_indices: IndexVector,
    *,
    band_id: str | None = None,
) -> BandImage:
    """Place calibrated reads, including absent DN, without optical or spatial interpolation.

    `read_indices` maps C-order cells of `placement` into the complete schedule of `reads`.
    An entry of -1 leaves a hole with no response or time support.

    Returns:
        A band on the same placement with aligned response and errors when available.
    Raises:
        ValueError: Indices repeat, lie outside the schedule, or do not fit the placement.
    """
    if (reads.quantity, reads.unit) != (BandImage.quantity, BandImage.unit):
        raise ValueError(f"band radiance requires {BandImage.unit}")
    native = ReadPlacement(reads.timing, read_indices)
    shape = placement.shape_rc
    size = prod(shape)
    if native.read_indices.size != size:
        raise ValueError("read placement must have one index per cell")
    defined = np.flatnonzero(native.read_indices >= 0)
    source = native.read_indices[defined]
    placed = np.full(size, np.nan, dtype=reads.values.dtype)
    valid = np.zeros(size, dtype=np.bool_)
    flags = np.zeros(size, dtype=np.uint32)
    status = np.full(size, MeasurementStatus.UNPLACED, dtype=np.uint8)
    placed[defined], valid[defined] = reads.values[source], reads.valid[source]
    flags[defined], status[defined] = reads.flags[source], reads.status[source]
    output = MeasurementSpace(("row", "column"), shape, reads.quantity, reads.unit)
    input_space = MeasurementSpace(("read",), reads.values.shape, reads.quantity, reads.unit)
    unit = np.ones(defined.size, dtype=np.float64)
    projection = ReadProjection(
        (reads,), csr_array((unit, (defined, source)), shape=(size, reads.values.size))
    )
    weight = projection.weights[defined, :]
    response = compose_response(
        ((input_space, reads.response),), output, weight, output_positions=defined
    )
    source_errors = MeasurementErrors(input_space, reads.native_bias, reads.covariance_provider)
    errors = project_errors(source_errors, output, weight, output_positions=defined)
    return BandImage(
        placed.reshape(shape),
        valid.reshape(shape),
        flags.reshape(shape),
        status.reshape(shape),
        placement,
        native,
        response,
        errors,
        projection,
        band_id=band_id,
    )


def place_centers(
    centers: GroundLocations,
    shape_rc: tuple[int, int],
    read_indices: IndexVector,
    timing: ReadSchedule,
    *,
    center_read_indices: Positions | None = None,
) -> CenterGrid:
    """Place native centres on the same axis as a band, irrespective of radiometric admission.

    Returns:
        A WGS84 centre grid in degrees. Holes, absent centres and non-hits are paired
        NaNs. An unknown altitude alone does not affect a horizontal transformation.
    Raises:
        ValueError: A selection, placement or CRS transformation is invalid.
    """
    matched = _placed_geometries(
        shape_rc, read_indices, timing, len(centers.status), center_read_indices
    )
    use = matched >= 0
    lat = np.full(matched.shape, np.nan, dtype=np.float64)
    lon = np.full_like(lat, np.nan)
    xy = centers.wgs84_xy()
    lon[use], lat[use] = xy[matched[use]].T
    return CenterGrid(lat.reshape(shape_rc), lon.reshape(shape_rc))


def place_regions(
    regions: PixelFootprints,
    shape_rc: tuple[int, int],
    read_indices: IndexVector,
    timing: ReadSchedule,
    *,
    region_read_indices: IndexVector | None = None,
) -> PixelFootprints:
    """Place footprint contours without filling gaps or modifying radiometric validity.

    Returns:
        Footprints on the given shape. Cells without a supplied footprint are
        incomplete. Supplied known-empty footprints remain empty.
    Raises:
        ValueError: The placement or footprint selection does not match the read axis.
    """
    if regions.shape_rc is not None:
        raise ValueError("place_regions requires an unplaced footprint lot")
    matched = _placed_geometries(
        shape_rc, read_indices, timing, len(regions.status), region_read_indices
    )
    observed = matched >= 0
    status = np.full(matched.size, PixelFootprintStatus.INCOMPLETE, dtype=np.uint8)
    status[observed] = regions.status[matched[observed]]
    contours = [regions.contours_at(int(index)) if index >= 0 else () for index in matched]
    return PixelFootprints.from_contours(contours, status, regions.crs, shape_rc=shape_rc)


def _placed_geometries(
    shape: tuple[int, int],
    read_indices: IndexVector,
    timing: ReadSchedule,
    geometry_count: int,
    geometry_reads: Positions | None,
) -> IndexVector:
    native = ReadPlacement(timing, read_indices)
    if (
        len(shape) != 2
        or any(type(n) is not int or n <= 0 for n in shape)
        or len(read_indices) != prod(shape)
    ):
        raise ValueError("placement requires two positive dimensions and one read index per cell")
    size = timing.read_ids.size
    if geometry_reads is None:
        geometry_reads = np.arange(size, dtype=np.intp)
    rows = checked_positions(geometry_reads, size)
    if rows.size != geometry_count:
        raise ValueError("the geometry selection requires one native read index per entry")
    reverse = np.full(size + 1, -1, dtype=np.intp)
    reverse[rows] = np.arange(rows.size, dtype=np.intp)
    return reverse[native.read_indices]  # The final sentinel maps unplaced (-1) to -1.
