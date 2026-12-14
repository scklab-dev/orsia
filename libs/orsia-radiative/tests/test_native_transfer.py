"""Check the buffer contract before the extension releases the GIL."""

import numpy as np
import pytest

from orsia_radiative import _transfer


@pytest.mark.parametrize("fault", ["values", "directions", "required", "dtype", "width"])
def test_absorption_rejects_malformed_native_buffers(fault):
    amounts = np.ones((2, 3), dtype=np.float64)
    sections = np.ones((2, 3, 4), dtype=np.float64)
    left, right = (amounts, None), (sections, None)
    width = -1
    message = "shape"
    if fault == "values":
        left = (np.ascontiguousarray(amounts.T), None)
    elif fault == "directions":
        left = (amounts, np.ones((2, 2, 3), dtype=np.float64))
        width = 2  # Expected (2, 3, 2), with the direction axis last.
    elif fault == "required":
        right = None
        message = "required field"
    elif fault == "dtype":
        right = (sections.astype(np.float32), None)
        message = "dtype"
    else:
        width = 0
        message = "requires a direction buffer"
    with pytest.raises(ValueError, match=message):
        _transfer.absorption((left, right), width, sections.shape)


def test_zero_directions_keep_the_empty_last_axis():
    amounts = np.ones((1, 2), dtype=np.float32)
    sections = np.ones((1, 2, 3), dtype=np.float32)
    value, directions = _transfer.absorption(
        ((amounts, np.empty((1, 2, 0), dtype=np.float32)), (sections, None)), 0, sections.shape
    )
    assert directions is not None and directions.shape == (1, 3, 0)
    assert value.dtype == directions.dtype == np.float32
    np.testing.assert_array_equal(value, [[2, 2, 2]])


@pytest.mark.parametrize("model,columns", [("thermal", 2), ("solar", 4)])
@pytest.mark.parametrize("fault,message", [("columns", "shape"), ("dtype", "float64")])
def test_native_quadrature_requires_exact_dtype_and_axes(model, columns, fault, message):
    rule = (
        np.ones((columns, 3), dtype=np.float64)
        if fault == "columns"
        else np.ones((3, columns), dtype=np.float32)
    )
    light = (np.ones(2, dtype=np.float64), None)
    depth = (np.ones((1, 2), dtype=np.float64), None)
    with pytest.raises(ValueError, match=message):
        if model == "thermal":
            layers = (np.full(1, 280.0, dtype=np.float64), None)
            surface = (np.array(300.0, dtype=np.float64), None)
            buffers = (light, depth, layers, surface, light, None)
            _transfer.thermal_column(buffers, -1, 1, 2, False, 1.0, rule, False)
        else:
            buffers = (depth, None, None, None, None, light, light)
            _transfer.solar_column(buffers, -1, 1, 2, (0.0, 0.0, 0.0), rule, (1, 1, 0), False)
