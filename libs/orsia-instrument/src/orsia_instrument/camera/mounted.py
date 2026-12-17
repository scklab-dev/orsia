"""Use a single optical mount for acquisition, pointing and geolocation."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Self

import numpy as np

from orsia_geometry.geolocation.detector import detector_to_ground
from orsia_geometry.geolocation.pointing import StareAt
from orsia_geometry.geolocation.target import GroundPoint

from .model import detector_projection

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from orsia_foundations.pose import Vector3
    from orsia_foundations.precision import Float
    from orsia_geometry.earth.terrain import TerrainSurface
    from orsia_geometry.geolocation.pose import OpticalMount, OpticalPoseModel, Platform
    from orsia_geometry.geolocation.rays import GroundLocations

    from ..acquisition.scheduling import ReadSchedule
    from ..optics.model import OpticalInstrument
    from ..simulation.prediction import Acquisition
    from .model import GenericCamera


@dataclass(frozen=True, slots=True, eq=False)
class MountedCamera:
    """Use the same camera and rigid mount with realized or estimated motion.

    Attributes:
        camera: Retained camera prescription.
        platform: Realized motion shared by all instruments on this platform.
        mount: Pupil offset and optical axes in platform coordinates.
    """

    camera: GenericCamera[OpticalInstrument]
    platform: Platform
    mount: OpticalMount

    @property
    def pose(self) -> OpticalPoseModel:
        """Realized pupil pose in ITRF, including platform jitter."""
        return self.platform.optical_pose(self.mount)

    def acquisition(
        self,
        timing: ReadSchedule,
        *,
        time_samples_per_exposure: int,
        max_ray_slope_step: float | None = None,
    ) -> Acquisition:
        """Configure predictions using the realized motion.

        Args:
            timing: Native read schedule at the platform epoch.
            time_samples_per_exposure: Positive quadrature order per open segment.
            max_ray_slope_step: Positive dimensionless angular grid step or None
                for adaptive quadrature, as in GenericCamera.acquisition.
        Returns:
            A reusable optical prediction for this schedule and pose.
        Raises:
            ValueError: Invalid epoch, pixels or quadrature controls.
        """
        return self.camera.acquisition(
            timing,
            self.pose,
            time_samples_per_exposure=time_samples_per_exposure,
            max_ray_slope_step=max_ray_slope_step,
        )

    def detector_to_ground(
        self,
        pixels_rc: NDArray[np.float64] | NDArray[np.float32],
        times_s: float | np.float64 | NDArray[np.float32] | NDArray[np.float64],
        *,
        surface: TerrainSurface | Literal["ellipsoid"],
        navigation: Platform | None = None,
        wavelength_nm: float | Float | None = None,
        detector_id: str | None = None,
    ) -> GroundLocations:
        """Locate nominal detector rays with the realized or reconstructed attitude.

        Args:
            pixels_rc: Continuous (..., 2) detector rows and columns.
            times_s: Elapsed SI seconds at the platform epoch, broadcast to (...,).
            surface: Prepared terrain or "ellipsoid" for WGS84 height zero.
            navigation: Estimated platform at the same epoch. Defaults to realized motion.
            wavelength_nm: Positive vacuum wavelength in nm for slit optics only.
            detector_id: Required for multiple detectors.
        Returns:
            Ground coordinates in radians and metres with per-ray status.
        Raises:
            ValueError: Invalid coordinates, times, pose or projection parameters.
            TypeError: The camera has no built-in detector projection.
        """
        detector = detector_projection(
            self.camera, wavelength_nm=wavelength_nm, detector_id=detector_id
        )
        pose = self.pose if navigation is None else self._navigation_pose(navigation)
        return detector_to_ground(
            pixels_rc, times_s, pose_model=pose, detector=detector, surface=surface
        )

    def stare_at(
        self,
        site_itrf_m: Vector3 | GroundPoint,
        *,
        pixel_rc: tuple[float, float],
        dem: TerrainSurface | None = None,
        wavelength_nm: float | Float | None = None,
        detector_id: str | None = None,
    ) -> Self:
        """Command the platform to hold a site on one nominal ray before jitter.

        Args:
            dem: Optional terrain for a geodetic site.
            site_itrf_m: Geodetic point or float64 (3,) ITRF site in metres.
                Check visibility separately.
            pixel_rc: Continuous detector row and column, with integral pixel centres.
            wavelength_nm: Positive vacuum wavelength in nm for slit optics only.
            detector_id: Required for multiple detectors.
        Returns:
            A new assembly with the same trajectory, jitter and mount. Its platform
            replaces the previous orientation source and can carry other cameras.
        Raises:
            ValueError: Invalid site or unsupported detector coordinate or wavelength.
            TypeError: The camera has no built-in detector projection.
        """
        detector = detector_projection(
            self.camera, wavelength_nm=wavelength_nm, detector_id=detector_id
        )
        if isinstance(site_itrf_m, GroundPoint):
            site_itrf_m = site_itrf_m.itrf_m(dem)
        elif dem is not None:
            raise ValueError("terrain requires a geodetic point")
        # Built-in detector projections are static at a fixed wavelength.
        ray = detector.pixels_to_directions(
            np.array([pixel_rc], dtype=np.float64),
            np.array([self.platform.validity.start_s], dtype=np.float64),
        )
        if not ray.valid[0]:
            raise ValueError("pixel_rc lies outside the detector projection")
        law = StareAt(
            site_itrf_m,
            origin_p_m=self.mount.offset_p_m,
            direction_p=self.mount.optical_to_platform @ ray.directions_i[0],
        )
        return replace(self, platform=replace(self.platform, pointing=law, attitude=None))

    def _navigation_pose(self, navigation: Platform) -> OpticalPoseModel:
        if navigation.validity.epoch != self.platform.validity.epoch:
            raise ValueError("navigation and platform must share the same epoch")
        return navigation.optical_pose(self.mount)
