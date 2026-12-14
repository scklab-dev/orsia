"""Model optics, simulate detector readout and calibrate native radiance."""

from .camera import GenericCamera, detector_projection, optical_response
from .components import Detector, DetectorPlacement, EntranceOptics, FocalPlaneArray, PixelAddress
from .filters import (
    FabryPerotFilter,
    FilterMosaic,
    LinearVariableFilter,
    OpticalFilter,
    TransmissionLaw,
    gaussian_transmission,
    lorentzian_transmission,
)
from .instruments.fabry_perot_imager import FabryPerotImager
from .instruments.filter_based_imager import FilterBasedImager
from .instruments.fixed_filter_imager import FixedFilterImager
from .instruments.linear_variable_filter_imager import LinearVariableFilterImager
from .instruments.optical_instrument import (
    FieldWindow,
    OpticalInstrument,
    PixelOpticalSupport,
    SpectralCalibration,
)
from .instruments.partially_sampled_interferometer import (
    InterferometerChannel,
    PartiallySampledInterferometer,
)
from .instruments.slit_spectrometer import SlitSpectrometer
from .instruments.two_beam_interferometer import (
    InterferometerOutputPort,
    OPDStrip,
    SteppedOPD,
    StripOPD,
    TwoBeamInterferometer,
)
from .projection import CentralDetectorProjection
from .psf import GaussianPSF, IdealPointImage, OpticalPSF
from .scheduling import (
    AcquisitionPlan,
    CollectionCycle,
    DetectorSchedule,
    ScheduledRead,
    ShutterSchedule,
    regular_frames,
)

__all__ = [
    "AcquisitionPlan",
    "CollectionCycle",
    "Detector",
    "DetectorPlacement",
    "CentralDetectorProjection",
    "ScheduledRead",
    "DetectorSchedule",
    "EntranceOptics",
    "FabryPerotFilter",
    "FabryPerotImager",
    "FieldWindow",
    "FilterBasedImager",
    "FilterMosaic",
    "FixedFilterImager",
    "FocalPlaneArray",
    "GaussianPSF",
    "GenericCamera",
    "IdealPointImage",
    "InterferometerChannel",
    "InterferometerOutputPort",
    "LinearVariableFilter",
    "LinearVariableFilterImager",
    "OPDStrip",
    "OpticalInstrument",
    "OpticalFilter",
    "OpticalPSF",
    "PartiallySampledInterferometer",
    "PixelAddress",
    "PixelOpticalSupport",
    "ShutterSchedule",
    "SlitSpectrometer",
    "SpectralCalibration",
    "SteppedOPD",
    "StripOPD",
    "TransmissionLaw",
    "TwoBeamInterferometer",
    "detector_projection",
    "gaussian_transmission",
    "lorentzian_transmission",
    "optical_response",
    "regular_frames",
]
