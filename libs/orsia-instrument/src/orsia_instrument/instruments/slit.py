"""Acquire one dispersed spectrum per slit row and exposure."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..camera.psf import GaussianPSF, IdealPointImage
from ..level1.channels import focal_center
from ..optics.slit import SlitOptics
from ..products import Channel
from .base import Instrument

if TYPE_CHECKING:
    from orsia_foundations.curves import SpectralCurve
    from orsia_foundations.precision import Float


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class SlitSpectrometer[T = None](Instrument[T]):
    """Acquire one dispersed spectrum per slit row and exposure.

    Attributes:
        slit_x_bounds_m: Increasing x bounds in metres across the slit.
        slit_y_bounds_m: Increasing y bounds in metres along the slit.
        reference_detector_rc: Continuous detector (row, column) for the slit-plane
            origin at reference_wavelength_nm. The reference can lie outside the FPA.
        reference_wavelength_nm: Positive reference vacuum wavelength in nm.
        magnification_xy: Nonzero, signed dimensionless magnifications from slit to detector.
        dispersion_m_per_nm: Nonzero, signed change of detector x per vacuum nm.
        optical_psf: Ideal point image or separable truncated Gaussian at the detector.
        internal_transmission: Absolute transmission from the slit exit to the detector,
            excluding collection by the PSF and QE. Use a constant or a SpectralCurve in
            vacuum nm with fractions in [0, 1]. The default is 1.0.
    """

    slit_x_bounds_m: tuple[float, float]
    slit_y_bounds_m: tuple[float, float]
    reference_detector_rc: tuple[float, float]
    reference_wavelength_nm: float
    magnification_xy: tuple[float, float]
    dispersion_m_per_nm: float
    optical_psf: IdealPointImage | GaussianPSF
    internal_transmission: SpectralCurve[Float] | float = 1.0

    def _optics(self):
        return SlitOptics(
            slit_x_bounds_m=self.slit_x_bounds_m,
            slit_y_bounds_m=self.slit_y_bounds_m,
            reference_detector_rc=self.reference_detector_rc,
            reference_wavelength_nm=self.reference_wavelength_nm,
            magnification_xy=self.magnification_xy,
            dispersion_m_per_nm=self.dispersion_m_per_nm,
            optical_psf=self.optical_psf,
            internal_transmission=self.internal_transmission,
        )

    def _channel(self, camera, timing, i, rc, field):
        model = camera.instrument
        band = timing.pixels.at(i).detector
        placement = camera.fpa.placement(band)
        x, y = focal_center(field, camera.entrance.focal_length_m)
        offset = (rc[1] - model.reference_detector_rc[1]) * placement.detector.pitch_xy_m[0]
        wave = (
            model.reference_wavelength_nm
            + (offset - x * model.magnification_xy[0]) / model.dispersion_m_per_nm
        )
        return Channel(band, field, slit_m=y, wavelength_nm=wave)

    def _cycle(self, start, pixel, channel):
        return start, (pixel.row,)
