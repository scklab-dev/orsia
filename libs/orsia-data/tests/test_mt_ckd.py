"""Replay local MT_CKD coefficients with explicit modelling temperature support."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.spectroscopy import open_mt_ckd, read_mt_ckd_water_continuum
from orsia_foundations import SpectralCoordinate, SpectralGrid
from orsia_spectroscopy import evaluate_mt_ckd_water_continuum


@pytest.mark.parametrize("fault", [None, "signature", "missing", "axis", "negative", "envelope"])
def test_read_native_continuum(tmp_path: Path, fault: str | None) -> None:
    path = tmp_path / "water.nc"
    if fault == "signature":
        path.write_bytes(b"not a classic NetCDF file")
    else:
        with netcdf_file(path, "w") as dataset:
            dataset.createDimension("wavenumber", 4)
            dataset.createDimension("scalar", 1)
            for name, values in {
                "wavenumbers": [800, 850, 900, 980 if fault == "axis" else 950],
                "self_absco_ref": [-1 if fault == "negative" else 1e-24] * 4,
                "for_absco_ref": [2e-24] * 4,
                "self_texp": [-3.0] * 4,
            }.items():
                dataset.createVariable(name, "d", ("wavenumber",))[:] = values
            dataset.createVariable("ref_press", "d", ("scalar",))[:] = [1013.0]
            if fault != "missing":
                dataset.createVariable("ref_temp", "d", ("scalar",))[:] = [296.0]
    envelope = (350.0, 200.0) if fault == "envelope" else (200.0, 350.0)
    if fault is not None:
        with pytest.raises(InconsistentProduct):
            read_mt_ckd_water_continuum(path, temperature_range_k=envelope)
        return
    reference = read_mt_ckd_water_continuum(path, temperature_range_k=envelope)
    assert reference.reference_pressure_pa == 101300.0
    assert reference.reference_temperature_k == 296.0
    assert reference.temperature_range_k == envelope
    np.testing.assert_array_equal(reference.foreign_absco_ref, np.full(4, 2e-24, dtype=np.float64))
    assert reference.self_absco_ref.flags.writeable


def test_continuum_selection_keeps_exact_stencil_for_endpoints(tmp_path: Path) -> None:
    path = tmp_path / "absco.nc"
    with netcdf_file(path, "w") as dataset:
        dataset.createDimension("wavenumber", 7)
        dataset.createDimension("scalar", 1)
        for name, scale in (
            ("wavenumbers", 10),
            ("self_absco_ref", 1e-24),
            ("for_absco_ref", 2e-24),
            ("self_texp", 0.1),
        ):
            dataset.createVariable(name, "d", ("wavenumber",))[:] = scale * np.arange(
                1, 8, dtype=np.float64
            )
        dataset.createVariable("ref_press", "d", ("scalar",))[:] = [1013.0]
        dataset.createVariable("ref_temp", "d", ("scalar",))[:] = [296.0]
    envelope = (200, 320)
    source = open_mt_ckd(path, temperature_range_k=envelope)
    result = source.water_continuum((45, 60))
    np.testing.assert_array_equal(result.wavenumbers_cm1, [30, 40, 50, 60, 70])
    assert result.reference_pressure_pa == 101300
    assert result.temperature_range_k == envelope
    grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, np.array([45, 50, 60], dtype=np.float64))
    t = np.array([265.0], dtype=np.float64)
    np.testing.assert_array_equal(
        evaluate_mt_ckd_water_continuum(result, grid, temperature_k=t),
        evaluate_mt_ckd_water_continuum(source.reference, grid, temperature_k=t),
    )
    with pytest.raises(MissingCapability, match="four-knot"):
        source.water_continuum((60, 61))
    with pytest.raises(ValueError, match="interval"):
        source.water_continuum((40, 30))
