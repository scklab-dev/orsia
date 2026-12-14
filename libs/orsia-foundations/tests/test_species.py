import pytest

from orsia_foundations import GasSpecies


def test_gas_species_preserves_labels_and_works_as_a_string_key():
    assert GasSpecies("CO2") == "CO2"
    indices: dict[str, int] = {GasSpecies("OCS"): 3}
    assert indices["OCS"] == 3
    assert GasSpecies("ocs") != GasSpecies("OCS")
    with pytest.raises(ValueError, match="label must be nonempty"):
        GasSpecies("")
