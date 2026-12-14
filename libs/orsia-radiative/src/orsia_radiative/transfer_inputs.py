"""Validate physical fields and marshal direction-last buffers for native transfer."""

import numpy as np

from orsia_foundations import forwarddiff as fd
from orsia_foundations.precision import Float, FloatArray, require_same_float_dtype


def primal[P: Float](field: FloatArray[P] | fd.Dual[P]) -> FloatArray[P]:
    """Read the value component of a transfer field.

    Returns:
        Borrowed primal array, with no direction axis.
    """
    return field.value if isinstance(field, fd.Dual) else field


def validate_transfer_values[P: Float](
    points: FloatArray[P],
    field: FloatArray[P] | fd.Dual[P],
    shape: tuple[int, ...],
    name: str,
    *,
    lower: float = 0.0,
    upper: float = np.inf,
) -> FloatArray[P]:
    """Check precision, shape, finiteness and physical bounds.

    Returns:
        Borrowed primal samples.

    Raises:
        ValueError: The named field violates one of the constraints.
    """
    values = primal(field)
    try:
        require_same_float_dtype(points, values)
    except ValueError as error:
        raise ValueError(f"{name} must share the spectral dtype") from error
    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(values) & (values >= lower) & (values <= upper)):
        raise ValueError(f"{name} must be finite and within [{lower}, {upper}]")
    return values


def active[P: Float](field: FloatArray[P] | fd.Dual[P] | None) -> bool:
    """Distinguish zero from a zero-valued field with a nonzero direction.

    Returns:
        Whether any primal or tangent sample is nonzero. None is inactive.
    """
    return field is not None and (
        bool(np.any(primal(field)))
        or (isinstance(field, fd.Dual) and bool(np.any(field.derivatives)))
    )


def pack[P: Float](
    *fields: FloatArray[P] | fd.Dual[P] | None,
) -> tuple[tuple[tuple[FloatArray[P], FloatArray[P] | None] | None, ...], int]:
    """Prepare aligned contiguous buffers without changing shape or dtype.

    Returns:
        Pairs of values and optional seeds, plus the shared direction count
        (-1 for a value-only call). None represents an absent whole field.

    Raises:
        ValueError: Dual inputs use different direction counts.
    """
    widths = {field.n_directions for field in fields if isinstance(field, fd.Dual)}
    if len(widths) > 1:
        raise ValueError("all Dual inputs must have the same direction count")
    records = tuple(
        None
        if field is None
        else (
            _aligned_contiguous(primal(field)),
            _aligned_contiguous(field.derivatives) if isinstance(field, fd.Dual) else None,
        )
        for field in fields
    )
    return records, next(iter(widths), -1)


def unpack[P: Float](
    result: tuple[FloatArray[P], FloatArray[P] | None],
) -> FloatArray[P] | fd.Dual[P]:
    """Check native results and wrap optional directions without casting.

    Returns:
        A plain array or a Dual when the native result includes directions.

    Raises:
        ValueError: The requested precision cannot represent a finite result.
    """
    value, tangent = result
    if not np.all(np.isfinite(value)) or (tangent is not None and not np.all(np.isfinite(tangent))):
        raise ValueError("transfer result or direction exceeds finite support in the input dtype")
    return value if tangent is None else fd.Dual(value, tangent)


def _aligned_contiguous[P: Float](field: FloatArray[P]) -> FloatArray[P]:
    return field if field.flags.c_contiguous and field.flags.aligned else field.copy(order="C")
