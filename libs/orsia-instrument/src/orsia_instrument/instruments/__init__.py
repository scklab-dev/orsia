"""Configure complete instruments for recorded or simulated acquisitions."""

from ..correction import DetectorCalibration, DetectorNoise
from ..instrument import Instrument, Reconstruction, SpectralResponses, Swath
from ..optics.spatial_heterodyne import SHSPortRegion
from .fabry_perot import FabryPerotImager
from .fixed_filter import FixedFilterImager, MosaicImager
from .fourier_transform import FourierTransformSpectrometer
from .linear_variable_filter import LinearVariableFilterImager
from .opd_imaging import InterferometricImager
from .psi import PartiallySampledInterferometer, PSIBand
from .slit import SlitSpectrometer
from .spatial_heterodyne import SpatialHeterodyneSpectrometer

__all__ = [
    "Instrument",
    "SpectralResponses",
    "Swath",
    "Reconstruction",
    "DetectorCalibration",
    "DetectorNoise",
    "SHSPortRegion",
    "FabryPerotImager",
    "FixedFilterImager",
    "MosaicImager",
    "FourierTransformSpectrometer",
    "InterferometricImager",
    "LinearVariableFilterImager",
    "PartiallySampledInterferometer",
    "PSIBand",
    "SlitSpectrometer",
    "SpatialHeterodyneSpectrometer",
]
