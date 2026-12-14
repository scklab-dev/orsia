"""Physical transition table invariants."""

import numpy as np
import pytest

from orsia_spectroscopy.references import SpectralLineTable


def test_transition_columns_snapshot_and_validate_alignment():
    columns = np.array([[950, 1e-23, 0, 0.1, 0.2, -0.5, -0.1]], dtype=np.float64).T
    table = SpectralLineTable(1, 1, (900, 1000), *columns)
    columns[0] = 975
    np.testing.assert_array_equal(table.centre_cm1, [950])
    with pytest.raises(ValueError):
        table.centre_cm1.flags.writeable = True
    with pytest.raises(ValueError, match="aligned float64"):
        SpectralLineTable(1, 1, (900, 1000), *(tuple(columns[:6]) + (columns[6, :0],)))
    with pytest.raises(ValueError, match="aligned float64"):
        SpectralLineTable(1, 1, (900, 1000), *columns.astype(np.float32))
    with pytest.raises(ValueError, match="outside declared coverage"):
        SpectralLineTable(1, 1, (900, 960), *columns)


@pytest.mark.parametrize("column,invalid", [(1, -1), (3, 0), (6, np.nan)])
def test_invalid_physics_rejected_even_for_in_memory_lines(column, invalid):
    columns = np.array([[950, 1e-23, 0, 0.1, 0.2, -0.5, -0.1]], dtype=np.float64).T
    columns[column] = invalid
    with pytest.raises(ValueError):
        SpectralLineTable(1, 1, (900, 1000), *columns)


def test_empty_selection_still_requires_isotope_identity_and_valid_support():
    columns = np.empty((7, 0), dtype=np.float64)
    with pytest.raises(ValueError, match="identifiers"):
        SpectralLineTable(1, 0, (900, 1000), *columns)
    with pytest.raises(ValueError, match="coverage"):
        SpectralLineTable(1, 1, (1000, 900), *columns)
