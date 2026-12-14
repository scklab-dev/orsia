"""Physical solar-table contracts."""

import numpy as np
import pytest
from numpy.typing import NDArray

from orsia_radiative.irradiance import SolarIrradianceSpectrum


def test_owned_samples() -> None:
    x = np.array([500.0, 750.0, 1000.0], dtype=np.float64)
    y = np.ones(3, dtype=np.float64)
    native = SolarIrradianceSpectrum(x, y)
    x.fill(4)
    y.fill(5)
    np.testing.assert_array_equal(native.wavelengths_nm, [500, 750, 1000])
    np.testing.assert_array_equal(native.irradiance_per_nm, np.ones(3, dtype=np.float64))


@pytest.mark.parametrize(
    "field,value",
    [
        ("wavelengths_nm", np.array([], dtype=np.float64)),
        ("wavelengths_nm", np.array([1000.0, 500.0], dtype=np.float64)),
        ("irradiance_per_nm", np.ones(1, dtype=np.float64)),
        ("irradiance_per_nm", np.ones((2, 1), dtype=np.float64)),
        ("irradiance_per_nm", np.array([1.0, np.nan], dtype=np.float64)),
        ("uncertainty_per_nm", np.ones(1, dtype=np.float64)),
        ("bandwidth_nm", np.ones(1, dtype=np.float64)),
    ],
)
def test_invalid_arrays(field: str, value: NDArray[np.float64]) -> None:
    values = dict(
        wavelengths_nm=np.array([500.0, 1000.0], dtype=np.float64),
        irradiance_per_nm=np.ones(2, dtype=np.float64),
    )
    values[field] = value
    with pytest.raises(ValueError):
        SolarIrradianceSpectrum(**values)
