"""Provide the filter models for a filter-based imager."""

from .fabry_perot import FabryPerotFilter
from .linear_variable import LinearVariableFilter
from .mosaic import FilterMosaic
from .optical_filter import (
    OpticalFilter,
    TransmissionLaw,
    gaussian_transmission,
    lorentzian_transmission,
)

__all__ = [
    "FabryPerotFilter",
    "FilterMosaic",
    "LinearVariableFilter",
    "OpticalFilter",
    "TransmissionLaw",
    "gaussian_transmission",
    "lorentzian_transmission",
]
