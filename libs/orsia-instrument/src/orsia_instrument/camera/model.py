"""Assemble camera optics and the focal plane."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray, FloatDType, require_float_dtype

from ..optics.filter_based import FilterBasedImager
from ..optics.model import (
    OpticalInstrument,
    covered_wavelengths,
    validate_coordinates,
)
from ..optics.slit import SlitOptics
from ..simulation.prediction import Acquisition
from .components import EntranceOptics, FocalPlaneArray, PixelAddress
from .projection import CentralDetectorProjection

if TYPE_CHECKING:
    from datetime import datetime

    from orsia_foundations.pose import PoseTrack
    from orsia_geometry.geolocation.pose import OpticalMount, Platform

    from ..acquisition.scheduling import ReadSchedule
    from .mounted import MountedCamera


@dataclass(frozen=True, slots=True, eq=False)
class GenericCamera[O: OpticalInstrument]:
    """Combine a camera's entrance optics, optical instrument and focal plane.

    Attributes:
        entrance: Entrance-pupil geometry and objective prescription.
        instrument: Model of how photons from the entrance pupil reach each pixel's active area.
        fpa: Detector placements and the installed hardware characteristics.

    Raises:
        ValueError: The instrument rejects the entrance or detector layout.
    """

    entrance: EntranceOptics
    instrument: O
    fpa: FocalPlaneArray

    def __post_init__(self) -> None:
        self.instrument.validate_attachment(self.entrance, self.fpa)

    def mount_on(self, platform: Platform, *, mount: OpticalMount) -> MountedCamera:
        """Attach this camera to a moving platform.

        Args:
            platform: Shared trajectory and attitude, including any realized jitter.
            mount: Fixed pupil position and optical axes in platform coordinates.
        Returns:
            A camera that uses this geometry for acquisition and geolocation.
        """
        # Keep Geometry out of the standalone camera import path.
        from .mounted import MountedCamera

        return MountedCamera(self, platform, mount)

    def acquisition(
        self,
        timing: ReadSchedule,
        pose: PoseTrack,
        *,
        time_samples_per_exposure: int,
        max_ray_slope_step: float | None = None,
    ) -> Acquisition:
        """Configure optical predictions for a read schedule, without evaluating a scene.

        Args:
            timing: Complete native read schedule with a UTC epoch.
            pose: ITRF pupil pose on the schedule's epoch.
            time_samples_per_exposure: Positive integer number of time quadrature points
                per open segment, split at optical time knots and declared scene breaks.
            max_ray_slope_step: With None, use adaptive angular quadrature. Otherwise,
                use composite midpoint quadrature for general scene fields, with cell widths
                at most this finite positive step in `u = x/z`, `v = y/z` of the optical ray.
                Refine this dimensionless step to check spatial convergence; it is not an error
                tolerance. Prepared uniform spectral responses remain adaptive.

        Returns:
            Acquisition for repeated predictions with these inputs. Read timing and pose
            are retained; keep the optical configuration and pose fixed during use.
        Raises:
            ValueError: Invalid terrestrial frame, epoch, pixel addresses or quadrature controls.
        """
        # Keep SciPy integration out of the camera import path until an acquisition is configured.
        from ..simulation.optical_charge import prepare_native_optics

        return Acquisition(
            prepare_native_optics(timing, self, pose, time_samples_per_exposure, max_ray_slope_step)
        )


def detector_projection(
    camera: GenericCamera[OpticalInstrument],
    *,
    wavelength_nm: float | Float | None = None,
    detector_id: str | None = None,
) -> CentralDetectorProjection:
    """Build the nominal detector projection for a built-in camera model.

    Args:
        camera: Assembled camera with a FilterBasedImager or SlitOptics.
        wavelength_nm: One finite positive vacuum wavelength in nm, required for a
            SlitOptics and omitted for a FilterBasedImager.
        detector_id: Selected detector. Required if the FPA has multiple detectors.

    Returns:
        A static mapping between continuous (row, column) coordinates and optical-frame rays.
        The slit mapping applies at the supplied wavelength only. The projection ignores optical
        blur, detector active widths, transmission and quantum efficiency.

    Raises:
        TypeError: The instrument has no built-in detector projection.
        ValueError: The wavelength does not meet the model's requirements, or its dispersive
            shift cannot be represented in detector coordinates.
    """
    instrument = camera.instrument
    entrance = camera.entrance
    placement = camera.fpa.placement(detector_id)
    detector = placement.detector
    if isinstance(instrument, FilterBasedImager):
        if wavelength_nm is not None:
            raise ValueError("omit wavelength_nm for a FilterBasedImager")
        return CentralDetectorProjection(
            entrance, detector.shape_rc, detector.pitch_xy_m, placement.optical_axis_rc
        )
    if not isinstance(instrument, SlitOptics):
        raise TypeError("instrument has no built-in detector projection")
    if wavelength_nm is None or not isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("SlitOptics requires a finite positive wavelength_nm")
    row, col = instrument.reference_detector_rc
    shift_m = instrument.dispersion_m_per_nm * (
        float(wavelength_nm) - instrument.reference_wavelength_nm
    )
    col += shift_m / detector.pitch_xy_m[0]
    if not isfinite(col):
        raise ValueError("dispersed detector reference must be finite")
    return CentralDetectorProjection(
        entrance,
        detector.shape_rc,
        detector.pitch_xy_m,
        (row, col),
        magnification_xy=instrument.magnification_xy,
        slit_bounds_xy_m=(instrument.slit_x_bounds_m, instrument.slit_y_bounds_m),
    )


def optical_response(
    camera: GenericCamera[OpticalInstrument],
    *,
    epoch: datetime,
    directions_i: FloatArray[Float],
    times_s: FloatArray[np.float64],
    wavelength_nm: FloatArray[Float],
    working_dtype: FloatDType[Float] = np.float64,
    pixel: PixelAddress | None = None,
    detector_id: str | None = None,
) -> FloatArray[np.float64]:
    """Evaluate projected pupil area times optical photon fraction times detector QE.

    Args:
        camera: Assembled camera; (R, C) denotes the selected detector’s local shape.
        epoch: Timezone-aware UTC reference for elapsed seconds.
        directions_i: Native float32 or float64 unit directions towards the scene, (N, 3) or
            (R, C, N, 3). Their dtype sets the precision of the spatial coordinates.
        times_s: Paired float64 elapsed seconds, (N,) or (R, C, N). Directions and times may
            independently be shared or supplied in native pixel order.
        wavelength_nm: Shared native float32 or float64 (K,) vacuum wavelengths, in any order.
        working_dtype: Float32 or float64 for the evaluated optical factors. Directions and
            wavelengths retain their input dtype. Products use float64.
        pixel: Complete address of one pixel, or None for a detector-local matrix.
        detector_id: Detector for a matrix query. Required for a multi-detector FPA unless
            a pixel is supplied.

    Returns:
        Fresh float64 (R, C, N, K) effective area in m², or (N, K) for a selected pixel.
        The result includes QE but excludes photon-energy conversion and quadrature. The horizon
        and rear hemisphere give zero. Temporary joint tables cover one pixel at a time.

    Raises:
        TypeError: A supplied pixel index is not integral.
        ValueError: Invalid samples, pixel, dtype or response, or missing model coverage.
            FilterBasedImager retains its zero-outside-common-support convention.
        Exceptions from the instrument and component laws propagate.
    """
    dtype = np.dtype(working_dtype)
    require_float_dtype(dtype)
    if pixel is not None and detector_id is not None:
        raise ValueError("specify a pixel or a detector_id, not both")
    placement = camera.fpa.placement(detector_id if pixel is None else pixel.detector_id)
    detector = placement.detector
    shape = detector.shape_rc
    n = _sample_count(shape, directions_i, times_s)
    validate_coordinates(epoch, directions_i, times_s, wavelength_nm)
    qe_law = detector.quantum_efficiency
    # FilterBasedImager masks its own optical coverage. Its QE also supplies a zero mask.
    qe_coverage = (
        (qe_law.coverage,)
        if isinstance(camera.instrument, FilterBasedImager) and isinstance(qe_law, SpectralCurve)
        else ()
    )
    supported = covered_wavelengths(wavelength_nm, qe_coverage)
    block_shape = (n, wavelength_nm.size)
    area = np.zeros((*shape, *block_shape) if pixel is None else block_shape, dtype=np.float64)
    pixels = np.ndindex(shape) if pixel is None else (pixel.rc,)
    waves = wavelength_nm[supported]
    waves.setflags(write=False)
    for local_rc in pixels:
        rc = detector.validate_pixel(local_rc)
        output = area[rc] if pixel is None else area
        rays = directions_i[rc] if directions_i.ndim == 4 else directions_i
        times = times_s[rc] if times_s.ndim == 3 else times_s
        front = rays[:, 2] > 0
        if not front.any() or not waves.size:
            continue
        rays, times = rays[front], times[front]
        rays.setflags(write=False)
        times.setflags(write=False)
        fraction = camera.instrument.transmittance(
            camera.entrance, placement, rc, rays, times, waves, epoch=epoch, working_dtype=dtype
        )
        if (
            not isinstance(fraction, np.ndarray)
            or fraction.shape != (times.size, waves.size)
            or fraction.dtype != np.float64
        ):
            raise ValueError("optical photon fractions need shape (N, K) and dtype float64")
        if not ((0 <= fraction) & (fraction <= 1)).all():
            raise ValueError("optical photon fractions must be finite and between zero and one")
        if isinstance(qe_law, SpectralCurve):
            # A wavelength dark for the whole block does not require QE coverage.
            lit = (fraction > 0).any(axis=0)
            qe = np.zeros(waves.shape, dtype=dtype)
            qe[lit] = qe_law.evaluate(waves[lit])
        else:
            qe = qe_law
        with np.errstate(over="ignore", invalid="ignore"):
            effective = fraction * qe
            effective *= rays[:, 2:]
            effective *= camera.entrance.pupil_area_m2
        if not np.isfinite(effective).all():
            raise ValueError("effective collecting area is nonfinite")
        output[np.ix_(front, supported)] = effective
    return area


def _sample_count(
    shape: tuple[int, int], directions: FloatArray[Float], times: FloatArray[np.float64]
) -> int:
    if directions.ndim in (2, 4):
        n = directions.shape[-2]
        if directions.shape in ((n, 3), (*shape, n, 3)) and times.shape in ((n,), (*shape, n)):
            return n
    raise ValueError("expected paired directions and times in shared or matrix form")
