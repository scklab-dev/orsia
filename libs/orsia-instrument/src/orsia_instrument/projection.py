"""Map optical-frame directions to focal planes and nominal detector coordinates."""

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orsia_foundations.detector_mapping import DetectorCoordinates, OpticalDirections
from orsia_foundations.precision import Float, FloatArray

if TYPE_CHECKING:
    from orsia_foundations.arrays import Float64Vector, FloatDenseMatrix
    from orsia_foundations.image import PixelCoordinates

    from .components import Detector, EntranceOptics


@dataclass(frozen=True, slots=True)
class CentralDetectorProjection:
    """Map between optical-frame directions and nominal detector coordinates.

    Use detector_projection to build the mapping for an assembled camera.

    Attributes:
        entrance: Objective prescription for the central projection.
        shape_rc: Number of detector rows and columns.
        pitch_xy_m: Centre-to-centre detector pitch in metres along column and row.
        optical_axis_rc: Continuous (row, column) image of the optical axis at the selected
            wavelength for a slit spectrometer, or the principal point for an imager.
            The image of the axis can lie outside the admitted field.
        magnification_xy: Signed, nonzero scales from focal plane to detector along x and y.
        slit_bounds_xy_m: Closed focal-plane bounds ((x_lo, x_hi), (y_lo, y_hi)) in metres,
            or None for no slit restriction.
    """

    entrance: EntranceOptics
    shape_rc: tuple[int, int]
    pitch_xy_m: tuple[float, float]
    optical_axis_rc: tuple[float, float]
    _: KW_ONLY
    magnification_xy: tuple[float, float] = (1.0, 1.0)
    slit_bounds_xy_m: tuple[tuple[float, float], tuple[float, float]] | None = None

    def pixels_to_directions(
        self, pixels_rc: PixelCoordinates, times_s: Float64Vector
    ) -> OpticalDirections:
        """Map continuous detector coordinates to optical-frame unit rays.

        Args:
            pixels_rc: Float64 (N, 2) coordinates in (row, column), with integral pixel centres.
            times_s: Float64 (N,) elapsed SI seconds from Geometry's epoch. Projection is static.

        Returns:
            OpticalDirections with fresh arrays in input order. The nominal field
            includes the outer half-pitch edges and inactive gaps, subject to any slit bounds.
            When valid is false, directions_i contains NaN in that row.

        Raises:
            ValueError: Sample arrays have inconsistent shapes.
        """
        _require_sample_shapes(pixels_rc, times_s, 2)
        support = _in_field(pixels_rc, self.shape_rc) & np.isfinite(times_s)
        if self.slit_bounds_xy_m is not None:
            # Compare in the coordinates returned by the forward projection. A subtraction
            # at a large detector origin can otherwise move a closed edge outside the slit.
            with np.errstate(over="ignore", invalid="ignore"):
                edges = self._detector_coordinates(
                    np.asarray(self.slit_bounds_xy_m, dtype=np.float64).T
                )
            support &= ((pixels_rc >= edges.min(axis=0)) & (pixels_rc <= edges.max(axis=0))).all(
                axis=1
            )
        with np.errstate(over="ignore", invalid="ignore"):
            detector_xy = (pixels_rc[support] - self.optical_axis_rc)[:, ::-1] * self.pitch_xy_m
            xy = detector_xy / self.magnification_xy
        finite = np.isfinite(xy).all(axis=1)
        support[support] = finite
        xy = self._clip_to_slit(xy[finite])
        f = np.full((len(xy), 1), self.entrance.focal_length_m, dtype=np.float64)
        directions = np.concatenate((xy, f), axis=1)
        directions /= np.max(np.abs(directions), axis=1, keepdims=True)
        rays = np.full((len(times_s), 3), np.nan, dtype=np.float64)
        rays[support] = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        return OpticalDirections(directions_i=rays, valid=support)

    def directions_to_pixels(
        self, directions_i: FloatDenseMatrix[np.float64], times_s: Float64Vector
    ) -> DetectorCoordinates:
        """Map forward optical-frame directions to continuous detector coordinates.

        Args:
            directions_i: Float64 (N, 3) unit directions from the instrument towards the scene.
            times_s: Float64 (N,) elapsed SI seconds from Geometry's epoch. Projection is static.

        Returns:
            DetectorCoordinates with fresh arrays in input order. Rearward directions
            and directions outside the slit or the nominal detector field are invalid.
            When valid is false, pixels_rc contains NaN in that row.

        Raises:
            ValueError: Sample arrays have inconsistent shapes or directions_i is not float64.
        """
        _require_sample_shapes(directions_i, times_s, 3)
        if directions_i.dtype != np.float64:
            raise ValueError("directions_i must have float64 dtype")
        valid, xy = self.entrance.focal_xy(directions_i)
        shape = np.array(self.shape_rc)
        with np.errstate(over="ignore", invalid="ignore"):
            pixels = self._detector_coordinates(self._clip_to_slit(xy))
        edge_roundoff = 8 * np.finfo(np.float64).eps * shape
        support = valid & self._in_slit(xy) & _in_field(pixels, self.shape_rc, edge_roundoff)
        support &= np.isfinite(times_s)
        pixels[support] = np.clip(pixels[support], -0.5, shape - 0.5)
        pixels[~support] = np.nan
        return DetectorCoordinates(pixels_rc=pixels, valid=support)

    def _detector_coordinates(self, xy: FloatArray[np.float64]) -> FloatArray[np.float64]:
        detector_xy = xy * self.magnification_xy
        return (detector_xy / self.pitch_xy_m)[:, ::-1] + self.optical_axis_rc

    def _clip_to_slit(self, xy: FloatArray[np.float64]) -> FloatArray[np.float64]:
        if self.slit_bounds_xy_m is None:
            return xy
        low, high = np.asarray(self.slit_bounds_xy_m, dtype=np.float64).T
        return np.clip(xy, low, high)

    def _in_slit(self, xy: FloatArray[np.float64]) -> NDArray[np.bool_]:
        valid = np.isfinite(xy).all(axis=1)
        if self.slit_bounds_xy_m is None:
            return valid
        # Allow roundoff at each closed edge without scaling the tolerance by the opposite edge.
        eps = 8 * float(np.finfo(np.float64).eps)
        for axis, (lo, hi) in enumerate(self.slit_bounds_xy_m):
            valid &= (lo - eps * abs(lo) <= xy[:, axis]) & (xy[:, axis] <= hi + eps * abs(hi))
        return valid


def forward_slopes[P: Float](
    directions: FloatArray[P],
) -> tuple[NDArray[np.bool_], FloatArray[P]]:
    """Compute the two central-projection slopes for forward directions.

    Args:
        directions: Float32 or float64 (N, 3) directions in optical (x, y, z) order.

    Returns:
        A boolean (N,) mask for finite directions with positive z and (N, 2)
        slopes (x/z, y/z). Slopes are zero where the mask is false and may overflow
        to infinity for forward directions near the horizon. The dtype matches directions.
    """
    z = directions[:, 2]
    front = np.isfinite(directions).all(axis=1) & (z > 0)
    slopes = np.zeros((z.size, 2), dtype=directions.dtype)
    with np.errstate(over="ignore", under="ignore"):
        np.divide(directions[:, :2], z[:, None], out=slopes, where=front[:, None])
    return front, slopes


def slopes_to_focal_plane[P: Float](slopes: FloatArray[P], focal_length_m: float) -> FloatArray[P]:
    """Scale central-projection slopes by the effective focal length.

    Args:
        slopes: Float32 or float64 (N, 2) slopes in (x/z, y/z) order.
        focal_length_m: Effective focal length in metres.

    Returns:
        Fresh (N, 2) positions in (x, y) order in metres relative to the optical axis,
        in the same dtype as slopes.
    """
    return slopes * slopes.dtype.type(focal_length_m)


def active_rectangle_m(
    detector: Detector, pixel_rc: tuple[int, int], origin_rc: tuple[float, float]
) -> tuple[FloatArray[np.float64], FloatArray[np.float64]]:
    """Register the pixel's active rectangle to a continuous native detector origin.

    Returns:
        Float64 lower and upper (x, y) corners in metres. Full-fill neighbours share an edge.

    Raises:
        TypeError: A pixel index is not integral.
        ValueError: The pixel is outside the FPA or the rectangle cannot be resolved.
    """
    row, col = detector.validate_pixel(pixel_rc)
    lo, hi = [], []
    for index, ref, pitch, width in zip(
        (col, row), origin_rc[::-1], detector.pitch_xy_m, detector.active_size_xy_m, strict=True
    ):
        cell_lo, cell_hi = (index - 0.5 - ref) * pitch, (index + 0.5 - ref) * pitch
        if width < pitch:
            centre = (index - ref) * pitch
            cell_lo = max(cell_lo, centre - width / 2)
            cell_hi = min(cell_hi, centre + width / 2)
        if not (isfinite(cell_lo) and isfinite(cell_hi) and cell_lo < cell_hi):
            raise ValueError("active pixel bounds must be finite and increasing")
        lo.append(cell_lo)
        hi.append(cell_hi)
    return np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def _require_sample_shapes(
    coordinates: FloatArray[Float], times_s: FloatArray[np.float64], width: int
) -> None:
    if times_s.ndim != 1 or coordinates.shape != (times_s.size, width):
        raise ValueError("projection arrays must have matching sample axes")


def _in_field(
    pixels_rc: FloatArray[np.float64],
    shape_rc: tuple[int, int],
    tolerance: FloatArray[np.float64] | float = 0.0,
) -> NDArray[np.bool_]:
    return (
        (pixels_rc >= -0.5 - tolerance)
        & (pixels_rc <= np.array(shape_rc, dtype=np.float64) - 0.5 + tolerance)
    ).all(axis=1)
