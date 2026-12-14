"""Use local fixed-width records, and packaged TIPS."""

import numpy as np
import pytest
from scipy.constants import atomic_mass

from orsia_data.errors import InconsistentProduct, MissingCapability
from orsia_data.products.spectroscopy import open_hitran, read_hitran_lines, sample_tips
from orsia_data.sources.spectroscopy import LineRequest
from orsia_foundations import GasSpecies
from orsia_spectroscopy.references import LineSpectroscopy


def record(molecule=2, centre=950.0, isotope="1", strength=1e-25):
    return (
        f"{molecule:2d}{isotope}{centre:12.6f}{strength:10.3E}{1.0:10.3E}"
        f"{0.1:5.3f}{0.2:5.3f}{0.0:10.3f}{0.7:4.2f}{0.0:8.5f}"
    ).ljust(160) + "\n"


def test_offline_reference_assembly(tmp_path, monkeypatch):
    # HAPI prints a banner on import; leave pytest collection free of that side effect.
    import hapi  # type: ignore[import-not-found]

    def forbidden(*args, **kwargs):
        pytest.fail("offline TIPS called a provider")

    monkeypatch.setattr(hapi.urllib2, "urlopen", forbidden)
    path = tmp_path / "lines.data"
    path.write_text(record())
    lines = read_hitran_lines(
        path,
        molecule_id=2,
        isotopologue_id=1,
        interval_cm1=(900, 1000),
        require_matching_records=True,
    )
    assert lines.centre_cm1[0] == 950
    knots = np.array([200.0, 296.0, 350.0], dtype=np.float64)
    q, mass = sample_tips(molecule_id=2, isotopologue_id=1, temperatures_k=knots, version=2025)
    assert mass == hapi.molecularMass(2, 1) * atomic_mass
    np.testing.assert_allclose(
        q.partition_sums, [hapi.partitionSum(2, 1, t, version=2025) for t in knots]
    )
    species = GasSpecies("CO2")
    reference = LineSpectroscopy(species, (lines,), q, mass)
    assert reference.databases[0] is lines
    np.testing.assert_array_equal(reference.partition_table.partition_sums, q.partition_sums)


@pytest.mark.parametrize("raw", [record(molecule=1), record(centre=1900.0), "malformed"])
def test_acquired_subset_rejects_bad_records(tmp_path, raw):
    path = tmp_path / "lines.data"
    path.write_text(raw)
    with pytest.raises(InconsistentProduct):
        read_hitran_lines(
            path,
            molecule_id=2,
            isotopologue_id=1,
            interval_cm1=(900, 1000),
            require_matching_records=True,
        )


@pytest.mark.parametrize("isotope,knots", [(1, [200.0, 210.0]), (999, [200.0, 296.0, 300.0])])
def test_bad_tips_selection(isotope, knots):
    with pytest.raises(ValueError):
        sample_tips(
            molecule_id=2,
            isotopologue_id=isotope,
            temperatures_k=np.array(knots, dtype=np.float64),
            version=2025,
        )


def test_declared_coverage_is_independent_of_requested_centres(tmp_path):
    path = tmp_path / "lines.data"
    path.write_text(record() + record(centre=951) + record(centre=951))
    declared = LineRequest(2, 1, (900, 1000))
    catalogue = open_hitran(path, declared=declared, require_matching_records=True)
    selection = catalogue.spectral_lines(LineRequest(2, 1, (951, 951)))
    np.testing.assert_array_equal(selection.centre_cm1, [951, 951])
    for request in (LineRequest(2, 2, (900, 910)), LineRequest(2, 1, (850, 900))):
        with pytest.raises(MissingCapability):
            catalogue.spectral_lines(request)
    path.write_bytes(b"")
    for source in (catalogue, open_hitran(path, declared=declared)):
        empty = source.spectral_lines(LineRequest(2, 1, (900, 910)))
        assert empty.centre_cm1.size == 0
        assert empty.coverage_cm1 == (900, 910)
        assert source.table.coverage_cm1 == (900, 1000)
        assert (empty.molecule_id, empty.isotopologue_id) == (2, 1)
