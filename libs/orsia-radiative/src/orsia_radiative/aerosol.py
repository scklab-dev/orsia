"""Mix spherical lognormal aerosol optics with explicit quadrature and Mie provider."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from orsia_foundations.forwarddiff import Dual
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype

from .transfer_inputs import primal, validate_transfer_values

__all__ = ("AerosolOptics", "LognormalAerosolPopulation", "lognormal_aerosol_optics")


@dataclass(frozen=True, eq=False, kw_only=True)
class AerosolOptics[P: Float]:
    """Partition aerosol extinction between absorption and HG scattering.

    Attributes:
        extinction_depth: Total vertical aerosol depth, dimensionless (layer, point).
        scattering_depth: Scattered part on the same support, at most extinction.
        asymmetry: Henyey-Greenstein g on the same support, in [-0.8, 0.8].

    Arrays or Duals are borrowed; keep them stable while evaluating transfer.
    """

    extinction_depth: FloatArray[P] | Dual[P]
    scattering_depth: FloatArray[P] | Dual[P]
    asymmetry: FloatArray[P] | Dual[P]

    def __post_init__(self) -> None:
        ext = primal(self.extinction_depth)
        if ext.ndim != 2:
            raise ValueError("aerosol extinction_depth must be (layer, point)")
        validate_transfer_values(ext, self.extinction_depth, ext.shape, "aerosol extinction_depth")
        sca = validate_transfer_values(
            ext, self.scattering_depth, ext.shape, "aerosol scattering_depth"
        )
        validate_transfer_values(
            ext, self.asymmetry, ext.shape, "aerosol asymmetry", lower=-0.8, upper=0.8
        )
        if np.any(sca > ext):
            raise ValueError("aerosol scattering_depth must not exceed extinction_depth")


class LognormalAerosolPopulation(TypedDict):
    """Volume-weighted lognormal radius distribution and spectral refractive index.

    Attributes:
        volume_fraction: Nonnegative external-mixture volume fraction.
        median_radius_um: Positive number-median radius in micrometres.
        geometric_width: Geometric standard deviation greater than one.
        wavelength_um: Increasing refractive-index knot wavelengths, micrometres.
        real_index: Positive real refractive indices on wavelength_um.
        absorption_index: Nonnegative imaginary-index magnitudes on wavelength_um.
            The Mie callback receives negative imaginary refractive index.
    """

    volume_fraction: float
    median_radius_um: float
    geometric_width: float
    wavelength_um: Sequence[float]
    real_index: Sequence[float]
    absorption_index: Sequence[float]


def lognormal_aerosol_optics(
    wavelengths_nm: FloatArray[np.float64],
    populations: Sequence[LognormalAerosolPopulation],
    mie_efficiencies: Callable[
        [complex, FloatArray[np.float64], float],
        tuple[
            FloatArray[np.float64],
            FloatArray[np.float64],
            FloatArray[np.float64],
            FloatArray[np.float64],
        ],
    ],
    *,
    reference_wavelength_nm: float,
    quadrature_order: int = 256,
    calculation_step_nm: float = 0.5,
) -> tuple[FloatArray[np.float64], FloatArray[np.float64], FloatArray[np.float64]]:
    """Evaluate a volume-normalized external mixture on a supplied nm grid.

    Refractive-index interpolation clamps to the supplied table endpoints.

    Args:
        wavelengths_nm: Increasing finite positive float64 target wavelengths, nm.
        populations: Explicit external populations; arrays/sequences are borrowed.
        mie_efficiencies: Pure spherical-Mie callback of complex index, diameter
            vector in um and scalar wavelength in um. Returns extinction,
            scattering, backscatter efficiencies and asymmetry on the diameter axis.
        reference_wavelength_nm: Positive extinction-normalization wavelength, nm.
        quadrature_order: At least 32 Gauss-Legendre nodes over six log-radius sigmas.
        calculation_step_nm: Positive maximum intermediate wavelength step, nm.

    Returns:
        Owned relative extinction, single-scattering albedo and asymmetry vectors
        on wavelength. Scattering weights asymmetry; extinction weights albedo.

    Raises:
        ValueError: Grid, population, quadrature or evaluated optics are invalid.
    """
    wavelength = wavelengths_nm
    require_same_float_dtype(wavelength)
    if wavelength.dtype != np.dtype(np.float64):
        raise ValueError("lognormal quadrature requires float64 wavelengths")
    if (
        wavelength.ndim != 1
        or len(wavelength) < 2
        or not np.isfinite(wavelength).all()
        or np.any(wavelength <= 0)
        or np.any(np.diff(wavelength) <= 0)
        or type(quadrature_order) is not int
        or quadrature_order < 32
        or not np.isfinite(calculation_step_nm)
        or calculation_step_nm <= 0
        or not np.isfinite(reference_wavelength_nm)
        or reference_wavelength_nm <= 0
        or not populations
    ):
        raise ValueError("ordered positive spectral grid and quadrature controls required")
    for p in populations:
        _validate_population(p)
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    normal = 6 * nodes
    probability = 6 * weights / np.sqrt(2 * np.pi) * np.exp(-(normal**2) / 2)
    count = max(1, int(np.ceil((wavelength[-1] - wavelength[0]) / calculation_step_nm)))
    calculation = np.linspace(wavelength[0], wavelength[-1], count + 1)
    optics = np.zeros((len(calculation) + 1, 3), dtype=np.float64)
    for population in populations:
        fraction, median, width = (
            population["volume_fraction"],
            population["median_radius_um"],
            population["geometric_width"],
        )
        knots, real, absorption = (
            population["wavelength_um"],
            population["real_index"],
            population["absorption_index"],
        )
        radius = np.exp(np.log(median) + np.log(width) * normal)
        number_weight = fraction / np.sum(probability * radius**3)
        area_weight = probability * np.pi * radius**2 * number_weight
        for index, wave in enumerate(np.r_[reference_wavelength_nm, calculation] / 1000):
            refractive = complex(np.interp(wave, knots, real), -np.interp(wave, knots, absorption))
            extinction, scattering, _, asymmetry = mie_efficiencies(
                refractive, 2 * radius, float(wave)
            )
            _validate_efficiencies(radius, extinction, scattering, asymmetry)
            optics[index] += np.array(
                [
                    np.sum(area_weight * extinction),
                    np.sum(area_weight * scattering),
                    np.sum(area_weight * scattering * asymmetry),
                ],
                dtype=np.float64,
            )
    relative, albedo, asymmetry = _normalize_optics(optics)
    return (
        np.interp(wavelength, calculation, relative),
        np.interp(wavelength, calculation, albedo),
        np.interp(wavelength, calculation, asymmetry),
    )


def _normalize_optics(
    optics: FloatArray[np.float64],
) -> tuple[FloatArray[np.float64], FloatArray[np.float64], FloatArray[np.float64]]:
    """Convert raw extinction and scattering moments to scale-independent quantities.

    Returns:
        Relative extinction, single-scattering albedo and mean scattering cosine.

    Raises:
        ValueError: The mixture has no positive extinction or scattering, or nonphysical moments.
    """
    if not np.isfinite(optics).all() or np.any(optics[:, :2] <= 0):
        raise ValueError("Mie mixture must have positive finite extinction/scattering")
    relative = optics[1:, 0] / optics[0, 0]
    albedo = optics[1:, 1] / optics[1:, 0]
    asymmetry = optics[1:, 2] / optics[1:, 1]
    if np.any(albedo > 1 + 1e-12) or np.any(abs(asymmetry) > 1):
        raise ValueError("Mie mixture violates albedo/asymmetry domains")
    return relative, albedo, asymmetry


def _validate_population(p: LognormalAerosolPopulation) -> None:
    """Check lognormal distribution parameters and refractive-index sampling.

    Raises:
        ValueError: Distribution or spectral samples are outside physical support.
    """
    knots = np.asarray(p["wavelength_um"], dtype=np.float64)
    real = np.asarray(p["real_index"], dtype=np.float64)
    imaginary = np.asarray(p["absorption_index"], dtype=np.float64)
    if (
        knots.ndim != 1
        or len(knots) < 2
        or real.shape != knots.shape
        or imaginary.shape != knots.shape
        or not all(np.isfinite(v).all() for v in (knots, real, imaginary))
        or np.any(knots <= 0)
        or np.any(np.diff(knots) <= 0)
        or np.any(real <= 0)
        or np.any(imaginary < 0)
        or not np.isfinite(
            [p["volume_fraction"], p["median_radius_um"], p["geometric_width"]]
        ).all()
        or p["volume_fraction"] < 0
        or p["median_radius_um"] <= 0
        or p["geometric_width"] <= 1
    ):
        raise ValueError("valid lognormal population and refractive index knots required")


def _validate_efficiencies(
    radius: FloatArray[np.float64],
    extinction: FloatArray[np.float64],
    scattering: FloatArray[np.float64],
    asymmetry: FloatArray[np.float64],
) -> None:
    """Check that the provider evaluated the required optical moments at every radius.

    Raises:
        ValueError: Output axes or optical values are invalid.
    """
    if (
        any(
            v.shape != radius.shape or not np.isfinite(v).all()
            for v in (extinction, scattering, asymmetry)
        )
        or np.any(extinction < 0)
        or np.any(scattering < 0)
        or np.any(scattering > extinction * (1 + 1e-12))
        or np.any(np.abs(asymmetry) > 1)
    ):
        raise ValueError(
            "Mie provider must return physical efficiencies and asymmetry on the radius axis"
        )
