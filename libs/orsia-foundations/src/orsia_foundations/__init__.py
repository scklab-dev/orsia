"""Shared spectral calculations, geographic points, gas identities and constants."""

from pathlib import Path as _Path

from . import constants
from .bands import BandResponse
from .curves import SpectralCurve
from .geography import GeographicPoint
from .grid import (
    SpectralCoordinate,
    SpectralCoverage,
    SpectralGrid,
    convert_density,
    convert_spectral_coverage,
    convert_spectral_grid,
    convert_transmission,
)
from .species import GasSpecies


def get_include() -> str:
    """Locate the shared C++ ForwardDiff header.

    Returns:
        Absolute include directory containing ``orsia_foundations/forwarddiff.h``.
    """
    return str(_Path(__file__).resolve().parent / "native" / "include")


__all__ = [
    "BandResponse",
    "GasSpecies",
    "GeographicPoint",
    "SpectralCoordinate",
    "SpectralCoverage",
    "SpectralCurve",
    "SpectralGrid",
    "constants",
    "convert_density",
    "convert_spectral_coverage",
    "convert_spectral_grid",
    "convert_transmission",
    "get_include",
]
