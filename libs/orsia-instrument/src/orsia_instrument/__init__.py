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
from .optics.fabry_perot import FabryPerotOptics
from .optics.filter_based import FilterBasedImager
from .optics.fixed_filter import FixedFilterOptics
from .optics.linear_variable_filter import LinearVariableFilterOptics
from .optics.model import (
    FieldWindow,
    OpticalInstrument,
    PixelOpticalSupport,
    SpectralCalibration,
)
from .optics.multi_channel import (
    InterferometerChannel,
    MultiChannelOptics,
)
from .optics.slit import SlitOptics
from .optics.two_beam import (
    InterferometerOutputPort,
    LinearOPD,
    OPDStrip,
    SteppedOPD,
    StripOPD,
    TwoBeamOptics,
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
    "FabryPerotOptics",
    "FieldWindow",
    "FilterBasedImager",
    "FilterMosaic",
    "FixedFilterOptics",
    "FocalPlaneArray",
    "GaussianPSF",
    "GenericCamera",
    "IdealPointImage",
    "InterferometerChannel",
    "InterferometerOutputPort",
    "LinearVariableFilter",
    "LinearVariableFilterOptics",
    "LinearOPD",
    "OPDStrip",
    "OpticalInstrument",
    "OpticalFilter",
    "OpticalPSF",
    "MultiChannelOptics",
    "PixelAddress",
    "PixelOpticalSupport",
    "ShutterSchedule",
    "SlitOptics",
    "SpectralCalibration",
    "SteppedOPD",
    "StripOPD",
    "TransmissionLaw",
    "TwoBeamOptics",
    "detector_projection",
    "gaussian_transmission",
    "lorentzian_transmission",
    "optical_response",
    "regular_frames",
]
