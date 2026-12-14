"""Average attenuated radiance over the air masses of an exposure."""

from typing import overload

import numpy as np

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype

__all__ = ("exposure_mean_radiance",)


@overload
def exposure_mean_radiance[P: Float](
    source_radiance: FloatArray[P],
    optical_depth: FloatArray[P],
    air_masses: FloatArray[P],
    averaging_weights: FloatArray[P],
) -> FloatArray[P]: ...
@overload
def exposure_mean_radiance[P: Float](
    source_radiance: fd.Dual[P],
    optical_depth: FloatArray[P] | fd.Dual[P],
    air_masses: FloatArray[P],
    averaging_weights: FloatArray[P],
) -> fd.Dual[P]: ...
@overload
def exposure_mean_radiance[P: Float](
    source_radiance: FloatArray[P],
    optical_depth: fd.Dual[P],
    air_masses: FloatArray[P],
    averaging_weights: FloatArray[P],
) -> fd.Dual[P]: ...
def exposure_mean_radiance[P: Float](
    source_radiance: FloatArray[P] | fd.Dual[P],
    optical_depth: FloatArray[P] | fd.Dual[P],
    air_masses: FloatArray[P],
    averaging_weights: FloatArray[P],
) -> FloatArray[P] | fd.Dual[P]:
    """Average direct attenuated radiance over supplied air masses.

    Args:
        source_radiance: Nonnegative unattenuated spectrum (point,) in the
            caller's spectral-density units. May already include surface reflection.
        optical_depth: Matching vertical extinction depth (point,).
        air_masses: Positive finite dimensionless path factors (sample,).
        averaging_weights: Nonnegative finite weights (sample,) with at least one positive weight.

    Returns:
        New mean radiance in the input units and dtype. The calculation weights
        the attenuated spectra, not their optical depths. A Dual source or depth
        propagates directions while holding the masses and weights fixed.
        The Numerics weighted exponential uses binary scaling with float64
        intermediates, then rounds the mean and directions to the input dtype.

    Raises:
        ValueError: Spectral axes, values, masses or weights are invalid, or
            arithmetic exceeds finite support.
    """
    source, tau = _value(source_radiance), _value(optical_depth)
    require_same_float_dtype(source, tau, air_masses, averaging_weights)
    if source.ndim != 1 or not source.size or tau.shape != source.shape:
        raise ValueError("expected aligned nonempty source and depth spectra")
    if air_masses.ndim != 1 or averaging_weights.shape != air_masses.shape:
        raise ValueError("expected aligned air mass and weight vectors")
    if (
        not all(_nonnegative(v) for v in (source, tau, air_masses, averaging_weights))
        or np.any(air_masses == 0)
        or not np.any(averaging_weights > 0)
    ):
        raise ValueError(
            "finite nonnegative spectra, positive masses and positive total weight required"
        )
    try:
        return fd.weighted_scaled_exp_product(
            optical_depth, source_radiance, -air_masses, averaging_weights
        )
    except FloatingPointError as error:
        raise ValueError("extinction arithmetic exceeds finite support") from error


def _value[P: Float](sample: FloatArray[P] | fd.Dual[P]) -> FloatArray[P]:
    return sample.value if isinstance(sample, fd.Dual) else sample


def _nonnegative(values: FloatArray[Float]) -> bool:
    return bool(np.all(np.isfinite(values) & (values >= 0)))
