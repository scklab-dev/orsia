"""Replay normalized cross sections without importing a radiative solver."""

import numpy as np
import pytest

from orsia_data.products.spectroscopy import read_cross_section_table
from orsia_foundations import GasSpecies, SpectralCoordinate


@pytest.mark.parametrize(
    "fault", [None, "missing", "shape", "negative", "pressure", "axis", "heights", "rounding"]
)
def test_cross_section_native_units_and_axes(tmp_path, fault):
    path = tmp_path / "cross-sections.npz"
    inputs = {
        "wavenumbers_cm1": np.array([6200.0, 6201.0], dtype=np.float64),
        "temperature_k": np.array([300.0, 285.0], dtype=np.float64),
        "pressure_pa": np.array([100000.0, 80000.0], dtype=np.float64),
        "cross_sections_m2_per_molecule": np.arange(1.0, 5.0, dtype=np.float64).reshape(2, 2)
        * 1e-24,
    }
    edges = np.array([0.0, 1000.0, 2000.0], dtype=np.float64)
    if fault == "missing":
        del inputs["pressure_pa"]
    elif fault == "shape":
        inputs["temperature_k"] = np.array([300.0], dtype=np.float64)
    elif fault == "negative":
        inputs["cross_sections_m2_per_molecule"][0, 0] = -1.0
    elif fault == "pressure":
        inputs["pressure_pa"][0] = 0.0
    elif fault == "axis":
        inputs["wavenumbers_cm1"] = inputs["wavenumbers_cm1"][::-1]
    elif fault == "heights":
        edges[-1] = edges[-2]
    elif fault == "rounding":
        inputs["wavenumbers_cm1"][1] = 6200.00001
        edges = edges.astype(np.float32)
    np.savez(path, **inputs)
    options = dict(species="CO2", isotopologue="1", height_edges_m=edges)
    if fault is not None:
        with pytest.raises(ValueError):
            read_cross_section_table(path, kind="cross_section", **options)
        return
    record = read_cross_section_table(path, kind="cross_section", **options)
    assert record.species == GasSpecies("CO2")
    assert record.grid.coordinate is SpectralCoordinate.WAVENUMBER_CM1
    np.testing.assert_array_equal(record.grid.points, inputs["wavenumbers_cm1"])
    np.testing.assert_array_equal(record.temperature_k, inputs["temperature_k"])
    np.testing.assert_array_equal(record.pressure_pa, inputs["pressure_pa"])
    np.testing.assert_array_equal(
        record.cross_sections_m2_per_molecule, inputs["cross_sections_m2_per_molecule"]
    )
    edges[0] = 900.0
    assert record.height_edges_m[0] == 0.0
    single_precision = read_cross_section_table(
        path,
        kind="cross_section",
        species="CO2",
        isotopologue="1",
        height_edges_m=edges.astype(np.float32),
    )
    assert single_precision.grid.points.dtype == np.float32
    assert single_precision.cross_sections_m2_per_molecule.dtype == np.float32
    np.testing.assert_allclose(
        single_precision.cross_sections_m2_per_molecule.ravel(),
        [1e-24, 2e-24, 3e-24, 4e-24],
        atol=0,
    )
