"""Provide reusable camera and readout fixtures for acquisition tests."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate
from orsia_foundations.pose import EarthFrame, OpticalFrame
from orsia_foundations.radiometry import RadianceSegment, TabulatedRadianceSpectrum
from orsia_foundations.time import TimeInterval
from orsia_instrument import (
    AcquisitionPlan,
    Detector,
    EntranceOptics,
    FixedFilterImager,
    FocalPlaneArray,
    GenericCamera,
    IdealPointImage,
    OpticalFilter,
    regular_frames,
)

if TYPE_CHECKING:
    from datetime import datetime


def finite_band_camera(fpa: FocalPlaneArray) -> GenericCamera[FixedFilterImager]:
    """Use ideal imaging with one flat, finite filter band on the supplied FPA."""
    band = SpectralCurve(np.array([450, 550], np.float64), np.ones(2, np.float64))
    return GenericCamera(
        EntranceOptics(0.2, 0.03, 1.0),
        FixedFilterImager(OpticalFilter(band), IdealPointImage()),
        fpa,
    )


def uniform_plan(
    detector: Detector, *, epoch: datetime, first_start_s: float, duration_s: float
) -> AcquisitionPlan:
    """Read every pixel once in native order with the same reset and sample times."""
    return AcquisitionPlan(
        epoch=epoch,
        detector=regular_frames(
            detector,
            start_s=first_start_s,
            stop_s=first_start_s + duration_s,
            exposure_duration_s=duration_s,
        ),
    )


_FRAME = OpticalFrame(("right", "up", "forward"))


@dataclass(frozen=True)
class _StaticPose:
    validity: TimeInterval
    earth_frame: EarthFrame = "ITRF"
    optical_frame = _FRAME

    def at(self, t_s):
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)


@dataclass(frozen=True)
class _TabulatedField:
    table: TabulatedRadianceSpectrum

    def tabulated_spectrum(self, ray, t_s):
        return self.table


def nominal_charge(camera, spectra, plan):
    """Predict native charge for a stationary tabulated test scene."""
    timing = plan.resolve()
    start, stop = timing.accumulation_bounds_s.T
    pose = _StaticPose(TimeInterval(timing.epoch, start.min(), stop.max()))
    segments = tuple(RadianceSegment(waves, values[0]) for waves, values in spectra)
    field = _TabulatedField(TabulatedRadianceSpectrum(SpectralCoordinate.WAVELENGTH_NM, segments))
    acquisition = camera.acquisition(
        timing, pose, optical_frame=_FRAME, time_samples_per_exposure=1
    )
    return acquisition.charge(field)
