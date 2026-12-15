"""Keep spectral and phase characterisation aligned to the native read positions."""

from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_array

from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.precision import require_float_dtype

if TYPE_CHECKING:
    from orsia_foundations.arrays import (
        Float64Vector,
        FloatVector,
        IndexRC,
        IndexVector,
        UInt8Vector,
    )
    from orsia_foundations.grid import SpectralGrid
    from orsia_foundations.precision import Float
    from orsia_instrument.reads import CalibratedReads
    from orsia_instrument.scheduling import ReadSchedule


@dataclass(frozen=True, slots=True, eq=False)
class ReadSpectralCharacterization:
    """Spectral centres and optional relative profiles on the complete native axis.

    Each centre uses the unit of its `coordinates[coordinate_index]`. Index -1 means
    unknown and requires a NaN centre. Profile grids may be shared; a profile uses
    the corresponding slice of `relative_response` given by `profile_offsets`.
    Index -1 with an empty slice means no profile. Profiles specify only relative
    spectral response; they do not represent angular or temporal dependence.
    Arrays retain independent read-only snapshots and preserve their precision.
    """

    centers: Float64Vector
    coordinates: tuple[SpectralCoordinate, ...]
    coordinate_index: IndexVector
    profile_grids: tuple[
        SpectralGrid[np.float32] | SpectralGrid[np.float64] | SpectralGrid[Float], ...
    ]
    profile_grid_index: IndexVector
    profile_offsets: IndexVector
    relative_response: FloatVector

    def __post_init__(self) -> None:
        centers, profiles = self.centers, self.relative_response
        if centers.dtype != np.float64 or centers.ndim != 1:
            raise ValueError("centres must be a float64 vector")
        n = centers.size
        coordinates, grids = tuple(self.coordinates), tuple(self.profile_grids)
        if any(not isinstance(item, SpectralCoordinate) for item in coordinates):
            raise ValueError("the coordinate table must contain SpectralCoordinate members")
        _indices(self.coordinate_index, n, len(coordinates))
        _indices(self.profile_grid_index, n, len(grids))
        present = self.coordinate_index >= 0
        if (
            not (np.isfinite(centers[present]) & (centers[present] > 0)).all()
            or not np.isnan(centers[~present]).all()
        ):
            raise ValueError(
                "known spectral centres must be finite and positive; unknown centres use NaN"
            )
        require_float_dtype(profiles.dtype)
        if profiles.ndim != 1 or not (np.isfinite(profiles) & (profiles >= 0)).all():
            raise ValueError("relative profiles must be finite nonnegative samples in a vector")
        _check_profile_slots(
            self.profile_offsets, profiles.size, self.profile_grid_index, grids, present
        )
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "profile_grids", grids)
        _retain(
            self,
            "centers",
            "coordinate_index",
            "profile_grid_index",
            "profile_offsets",
            "relative_response",
        )


@dataclass(frozen=True, slots=True, eq=False)
class PhaseConventions:
    """Ordered arm pairs, physical port roles and reference phase per native read.

    `arms_index` references the ordered `(first_arm, second_arm)` pair in `arms`.
    The uint8 `port` is 1 for plus and 2 for minus; `phase_offset_rad` is in radians.
    The combination (-1, 0, NaN) represents an unknown phase convention.
    Reordering reads does not change the order of the arms or the role of a port.
    """

    arms: tuple[tuple[str, str], ...]
    arms_index: IndexVector
    port: UInt8Vector
    phase_offset_rad: Float64Vector

    def __post_init__(self) -> None:
        arms = tuple(tuple(pair) for pair in self.arms)
        for pair in arms:
            if (
                len(pair) != 2
                or not all(isinstance(label, str) and label for label in pair)
                or pair[0] == pair[1]
            ):
                raise ValueError("arm pairs require two distinct nonempty ordered labels")
        phase = self.phase_offset_rad
        if phase.dtype != np.float64 or phase.ndim != 1:
            raise ValueError("phase must be a float64 vector in radians")
        _indices(self.arms_index, phase.size, len(arms))
        port = self.port
        if port.shape != phase.shape or port.dtype != np.uint8:
            raise ValueError("port roles must use an aligned uint8 vector")
        known = self.arms_index >= 0
        if (
            not ((port[known] == 1) | (port[known] == 2)).all()
            or not np.isfinite(phase[known]).all()
        ):
            raise ValueError("known conventions require a physical port and finite phase offset")
        if not (port[~known] == 0).all() or not np.isnan(phase[~known]).all():
            raise ValueError("unknown phase conventions require role zero and a NaN offset")
        object.__setattr__(self, "arms", arms)
        _retain(self, "arms_index", "port", "phase_offset_rad")


@dataclass(frozen=True, slots=True, eq=False)
class ReadSpectralMetadata:
    """Instrument spectral metadata on the complete native read schedule.

    `None` means a capability was not supplied; NaN in a coordinate vector marks
    a read without an established scalar coordinate. A scheduled read retains its
    metadata even without a received DN. These coordinates do not replace the
    optical response, which may depend jointly on time, direction and wavelength.

    Attributes:
        timing: The schedule whose order all metadata follow, including missing DNs.
        channels: Optional spectral centres and relative profiles per read.
        phase: Optional ordered arms, physical port roles and phase offsets per read.
        slit_position_m: Along-slit coordinate in metres in the supplied slit convention.
        signed_opd_m: Nominal optical path of the first arm minus that of the second, in metres.
        fringe_position_m: Signed position across SHS fringes in the grating plane, in metres.
        littrow_wavenumber_m_inv: Positive vacuum Littrow reference in inverse metres per read.

    Each supplied coordinate is a float64 `(N,)` vector retained as a read-only snapshot.
    """

    timing: ReadSchedule
    _: KW_ONLY
    channels: ReadSpectralCharacterization | None = None
    phase: PhaseConventions | None = None
    slit_position_m: Float64Vector | None = None
    signed_opd_m: Float64Vector | None = None
    fringe_position_m: Float64Vector | None = None
    littrow_wavenumber_m_inv: Float64Vector | None = None

    def __post_init__(self) -> None:
        shape = self.timing.read_ids.shape
        if self.channels is not None and self.channels.centers.shape != shape:
            raise ValueError("channel characterization must follow the full read schedule")
        if self.phase is not None and self.phase.port.shape != shape:
            raise ValueError("phase conventions must follow the full read schedule")
        for name, vector in (
            ("slit_position_m", self.slit_position_m),
            ("signed_opd_m", self.signed_opd_m),
            ("fringe_position_m", self.fringe_position_m),
            ("littrow_wavenumber_m_inv", self.littrow_wavenumber_m_inv),
        ):
            if vector is None:
                continue
            if vector.dtype != np.float64 or vector.shape != shape or np.isinf(vector).any():
                raise ValueError(
                    f"{name} must be a float64 vector of finite values or NaN per read"
                )
            if name == "littrow_wavenumber_m_inv" and np.any(vector <= 0):
                raise ValueError("known Littrow wavenumbers must be positive")
            _retain(self, name)


def port_difference_weights(
    product: CalibratedReads, spectra: ReadSpectralMetadata, pairs: IndexRC
) -> tuple[csr_array, IndexVector]:
    """Build plus-minus coefficients for explicitly paired, admitted native reads.

    `product` and `spectra` must share the same schedule. `pairs` is an `(M, 2)` intp
    array of original read positions, in either port order. The caller establishes
    that each pair describes the intended common optical sample. A read may occur
    in several pairs; use the joint covariance on the native axis. A pair with a
    missing or invalid read, or an unknown port role, has no output row.

    Returns:
        Float64 CSR coefficients with one column per original read, and the original
        pair positions of its rows, in pair request order. Use the same coefficients
        for values, predictions, Jacobians, signed bias and both covariance axes.
    Raises:
        ValueError: The schedule or pair indices do not match, or a pair with known
            roles fails to identify complementary ports of the same ordered arms.
    """
    if spectra.timing is not product.timing:
        raise ValueError("spectral metadata must use the product's read schedule")
    size = product.values.size
    if pairs.dtype != np.intp or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("port pairs must be an intp array of shape (M, 2)")
    if np.any((pairs < 0) | (pairs >= size)) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("each port pair requires two distinct native read positions")
    phase = spectra.phase
    if phase is None:
        return csr_array((0, size), dtype=np.float64), np.empty(0, dtype=np.intp)
    role = phase.port[pairs]
    known = (role != 0).all(axis=1)
    if np.any(known & (role[:, 0] == role[:, 1])):
        raise ValueError("known port pairs must have complementary physical roles")
    arms = phase.arms_index[pairs[known]]
    for left, right in arms:
        if phase.arms[left] != phase.arms[right]:
            raise ValueError("complementary ports must share the same ordered arms")
    rows = np.flatnonzero(known & product.valid[pairs].all(axis=1)).astype(np.intp, copy=False)
    signs = np.where(role[rows] == 1, np.float64(1), np.float64(-1))
    offsets = 2 * np.arange(rows.size + 1, dtype=np.intp)
    return csr_array((signs.ravel(), pairs[rows].ravel(), offsets), shape=(rows.size, size)), rows


def _check_profile_slots(
    offsets: IndexVector,
    size: int,
    index: IndexVector,
    grids: tuple[SpectralGrid[np.float32] | SpectralGrid[np.float64] | SpectralGrid[Float], ...],
    known: np.ndarray,
) -> None:
    if offsets.dtype != np.intp or offsets.shape != (index.size + 1,):
        raise ValueError("profile offsets must use one intp bound per read plus the end")
    if offsets[0] != 0 or offsets[-1] != size or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("profile offsets must span all samples without reversal")
    expected = np.array([0, *(grid.points.size for grid in grids)], dtype=np.intp)
    if np.any((index >= 0) & ~known) or not np.array_equal(np.diff(offsets), expected[index + 1]):
        raise ValueError("profile slices must match their native grids and known spectral centres")


def _indices(indices: IndexVector, n: int, table_size: int) -> None:
    if (
        indices.dtype != np.intp
        or indices.shape != (n,)
        or np.any((indices < -1) | (indices >= table_size))
    ):
        raise ValueError("indices must be aligned intp positions in the declared lookup table")


def _retain(
    obj: ReadSpectralCharacterization | PhaseConventions | ReadSpectralMetadata, *names: str
) -> None:
    for name in names:
        array = getattr(obj, name).copy(order="C")
        array.setflags(write=False)
        object.__setattr__(obj, name, array)
