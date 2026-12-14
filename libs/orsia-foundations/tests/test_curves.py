"""Verify the sample, ownership and precision contract of spectral curves."""

from typing import Any, cast

import numpy as np
import pytest

from orsia_foundations import SpectralCurve
from orsia_foundations.grid import SpectralCoordinate, SpectralCoverage


@pytest.mark.parametrize("storage_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("query_dtype", [np.float32, np.float64])
def test_curve_preserves_sample_dtype_and_interpolates_unbounded_values(storage_dtype, query_dtype):
    waves = np.array([400.0, 500.0, 600.0], dtype=storage_dtype)[::2]
    values = np.array([-2.0, 6.0], dtype=storage_dtype)
    curve = SpectralCurve(waves, values)
    waves[:] = 0
    values[:] = 1
    assert curve.coverage == SpectralCoverage(SpectralCoordinate.WAVELENGTH_NM, ((400, 600),))
    for samples in (curve.wavelength_nm, curve.values):
        assert samples.dtype == storage_dtype
        assert not samples.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            samples.setflags(write=True)
    actual = curve.evaluate(np.array([600.0, 500.0, 400.0], dtype=query_dtype))
    assert actual.dtype == query_dtype and actual.flags.writeable
    np.testing.assert_array_equal(actual, [6.0, 2.0, -2.0])


def test_float32_queries_preserve_close_float64_knots():
    delta = 2.0**-17
    waves = np.array([500.0 - delta, 500.0 + delta, 600.0], dtype=np.float64)
    curve = SpectralCurve(waves, np.array([0.0, 4.0, 1.0], dtype=np.float64))
    assert waves.astype(np.float32)[0] == waves.astype(np.float32)[1]
    np.testing.assert_array_equal(curve.evaluate(np.array([500.0], dtype=np.float32)), [2.0])


def test_float32_query_outside_native_support_is_rejected():
    curve = SpectralCurve(
        np.array([500.00001, 600.0], dtype=np.float64), np.array([0.0, 1.0], dtype=np.float64)
    )
    with pytest.raises(ValueError, match="support"):
        curve.evaluate(np.array([500.0], dtype=np.float32))


@pytest.mark.parametrize(
    "waves,values,message",
    [
        ([500.0], [0.2], "matching 1D"),
        ([[400.0, 500.0]], [[0.2, 0.3]], "matching 1D"),
        ([400.0, 500.0], [0.2], "matching 1D"),
        ([400.0, 400.0], [0.2, 0.3], "positive and increasing"),
        ([0.0, 500.0], [0.2, 0.3], "positive and increasing"),
        ([400.0, np.inf], [0.2, 0.3], "positive and increasing"),
        ([400.0, 500.0], [0.2, np.nan], "values must be finite"),
    ],
)
def test_invalid_spectral_tables_are_rejected(waves, values, message):
    with pytest.raises(ValueError, match=message):
        SpectralCurve(np.array(waves, dtype=np.float64), np.array(values, dtype=np.float64))


def test_curve_rejects_implicit_sample_conversion():
    waves = np.array([400.0, 500.0], dtype=np.float32)
    values = np.array([0.2, 0.3], dtype=np.float32)
    with pytest.raises(TypeError, match="NumPy arrays"):
        SpectralCurve(cast(Any, (400.0, 500.0)), values)
    with pytest.raises(ValueError, match="same dtype"):
        SpectralCurve(waves, values.astype(np.float64))
    with pytest.raises(ValueError, match="float32 or float64"):
        SpectralCurve(cast(Any, waves.astype(np.int64)), cast(Any, values.astype(np.int64)))


def test_invalid_query_is_rejected():
    curve = SpectralCurve(
        np.array([400.0, 600.0], dtype=np.float64), np.array([0.0, 1e40], dtype=np.float64)
    )
    with pytest.raises(ValueError, match="float32 or float64"):
        curve.evaluate(cast(Any, np.array([500.0], dtype=np.float16)))
    with pytest.raises(ValueError, match="1D wavelength"):
        curve.evaluate(np.array([[500.0]], dtype=np.float64))
    with pytest.raises(ValueError, match="finite in the query dtype"):
        curve.evaluate(np.array([500.0], dtype=np.float32))
