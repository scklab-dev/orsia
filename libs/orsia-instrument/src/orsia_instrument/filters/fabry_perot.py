"""Model an equal-mirror Fabry-Perot etalon and its order-sorting filter."""

from dataclasses import dataclass
from math import asin, ceil, floor, isfinite, pi, sqrt

import numpy as np

from orsia_foundations.curves import SpectralCurve
from orsia_foundations.precision import Float, FloatArray, FloatDType

from ..camera.components import require_spectral_fraction

# Bound partition allocation before generating the wavelength knots.
_MAX_PARTITION_KNOTS = 100_000


@dataclass(frozen=True, slots=True)
class FabryPerotFilter:
    """Describe a fixed, lossless etalon with a separate order-sorting transmission.

    Mount in FabryPerotOptics. The etalon normal is parallel to the optical axis.
    The incident angle in vacuum is the nominal field angle of a collimated ray.
    Each ray has one Airy factor, independent of where its PSF lands on the FPA.

    Attributes:
        spacing_m: Positive physical mirror separation in metres.
        refractive_index: Constant cavity index, at least one (vacuum outside).
        reflectivity: Equal, constant mirror intensity reflectivity in [0, 1).
        order_sorting_transmission: Absolute wavelength-only SpectralCurve in vacuum nm.
            The sorter defines zero transmission outside its tabulated domain.
    """

    spacing_m: float
    refractive_index: float
    reflectivity: float
    order_sorting_transmission: SpectralCurve[Float]

    def __post_init__(self) -> None:
        """Validate the fixed etalon and its sorter.

        Raises:
            TypeError: The sorter is not a SpectralCurve.
            ValueError: The etalon parameters or sorter fractions are invalid.
        """
        if not isfinite(self.spacing_m) or self.spacing_m <= 0:
            raise ValueError("etalon spacing_m must be finite and positive")
        if not isfinite(self.refractive_index) or self.refractive_index < 1:
            raise ValueError("etalon refractive_index must be finite and at least one")
        if not isfinite(self._normal_path_nm) or self._normal_path_nm <= 0:
            raise ValueError("normal-incidence optical path is not representable in nm")
        if not 0 <= self.reflectivity < 1:
            raise ValueError("etalon reflectivity must lie in [0, 1)")
        if not isinstance(self.order_sorting_transmission, SpectralCurve):
            raise TypeError("order_sorting_transmission must be a SpectralCurve")
        require_spectral_fraction(self.order_sorting_transmission, "order-sorting transmission")

    def airy_fraction(
        self,
        focal_xy_m: FloatArray[Float],
        focal_length_m: float,
        wavelength_nm: FloatArray[Float],
    ) -> FloatArray[np.float64]:
        """Evaluate the etalon factor, before order sorting.

        Args:
            focal_xy_m: Borrowed (N, 2) nominal image coordinates in optical-plane metres.
            focal_length_m: Positive focal length of the central projection in metres.
            wavelength_nm: Borrowed (K,) positive vacuum wavelengths, in query order.

        Returns:
            Fresh (N, K) float64 Airy fractions.

        Raises:
            ValueError: The interference order is not resolved in float64.
        """
        shape = (len(focal_xy_m), len(wavelength_nm))
        if self.reflectivity == 0:
            return np.ones(shape, dtype=np.float64)
        path_nm = self._optical_path_nm(focal_xy_m, focal_length_m)
        with np.errstate(over="ignore"):
            order = path_nm[:, None] / wavelength_nm
        if not (order < 2**52).all():
            raise ValueError("etalon interference order is not resolved in float64")
        phase = pi * (order - np.rint(order))
        return 1 / (1 + (self._airy_scale * np.sin(phase)) ** 2)

    def wavelength_partition(
        self,
        focal_xy_m: FloatArray[Float],
        focal_length_m: float,
        bands_nm: tuple[tuple[float, float], ...],
        working_dtype: FloatDType[Float],
    ) -> FloatArray[np.float64]:
        """Partition the surviving optical bands of one ray around etalon resonances.

        Args:
            focal_xy_m: Borrowed (1, 2) nominal image coordinates in optical-plane metres.
            focal_length_m: Positive focal length of the central projection in metres.
            bands_nm: Increasing, disjoint, bounded optical bands in vacuum nm.
            working_dtype: The float32 or float64 quadrature wavelength precision.

        Returns:
            Fresh increasing float64 interior breaks at resonances, shoulders and minima.
            A peak outside a band can still contribute shoulder breaks within the band.

        Raises:
            ValueError: The working precision cannot resolve the resonance widths, or the
                partition exceeds the knot allocation limit.
        """
        if self.reflectivity == 0 or not bands_nm:
            return np.empty(0, dtype=np.float64)
        path_nm = float(self._optical_path_nm(focal_xy_m, focal_length_m)[0])
        half_width = asin(min(1.0, 1 / self._airy_scale)) / pi
        offsets = _order_offsets(half_width)
        eps = float(np.finfo(working_dtype).eps)
        return np.concatenate(
            [_band_knots(path_nm, band, offsets, half_width, eps) for band in bands_nm]
        )

    @property
    def _normal_path_nm(self) -> float:
        return (self.spacing_m * self.refractive_index) * 2e9

    @property
    def _airy_scale(self) -> float:
        return 2 * sqrt(self.reflectivity) / (1 - self.reflectivity)

    def _optical_path_nm(
        self, xy_m: FloatArray[Float], focal_length_m: float
    ) -> FloatArray[np.float64]:
        # Snell's law: cos²(theta_internal) = cos²(theta_external)
        # + (1 - 1/n²) sin²(theta_external). This form also works near grazing incidence.
        x, y = xy_m.astype(np.float64, copy=False).T
        radius = np.hypot(x, y)
        length = np.hypot(radius, focal_length_m)
        n_inv = 1 / self.refractive_index
        oblique_limit = sqrt((1 - n_inv) * (1 + n_inv))
        cosine = np.hypot(focal_length_m / length, oblique_limit * (radius / length))
        return self._normal_path_nm * cosine


def _order_offsets(half_width: float) -> FloatArray[np.float64]:
    # Cover the narrow core and the wings on successively wider scales up to the minimum.
    shoulders = []
    offset = half_width
    while offset < 0.5:
        shoulders.append(offset)
        offset *= 2
    return np.array(
        [-0.5, *(-x for x in reversed(shoulders)), 0, *shoulders, 0.5], dtype=np.float64
    )


def _band_knots(
    path_nm: float,
    band_nm: tuple[float, float],
    offsets: FloatArray[np.float64],
    half_width: float,
    eps: float,
) -> FloatArray[np.float64]:
    low_nm, high_nm = map(float, band_nm)
    q_low, q_high = path_nm / high_nm, path_nm / low_nm
    if not q_high * eps < half_width:
        raise ValueError("etalon resonance widths are not resolved in working_dtype")
    # Include the periods touching both band edges, even if their peaks fall outside the band.
    first, last = ceil(q_low - 0.5), floor(q_high + 0.5)
    if (last - first + 1) * offsets.size > _MAX_PARTITION_KNOTS:
        raise ValueError("etalon spectral partition exceeds 100000 candidate knots per band")
    orders = np.arange(first, last + 1, dtype=np.float64)
    breaks = orders[:, None] + offsets
    waves = path_nm / breaks[(breaks > q_low) & (breaks < q_high)]
    return np.unique(waves[(waves > low_nm) & (waves < high_nm)])
