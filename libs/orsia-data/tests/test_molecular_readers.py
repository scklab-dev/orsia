"""Offline AER/HITRAN and partition-table decoding fixtures."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orsia_data.products.spectroscopy import read_aer_lines, read_partition_function_table


def record(molecule: int = 1, isotope: str = "1", centre: float = 950.0, flag: int = 0) -> str:
    prefix = (
        f"{molecule:2d}{isotope}{centre:12.6f}{1e-25:10.3E}{1.0:10.3E}"
        f"{0.1:5.3f}{0.2:5.3f}{0.0:10.3f}{0.7:4.2f}{0.0:8.5f}"
    )
    assert len(prefix) == 67
    return prefix.ljust(98) + f"{flag:2d}" + " " * 60 + "\n"


def partitions(root: Path):
    path = root / "q.csv"
    path.write_text(
        "molecule_id,isotopologue_id,temperature_k,partition_sum\n"
        "1,1,200,100\n1,1,296,148\n1,1,350,175\n"
    )
    return read_partition_function_table(path, molecule_id=1, isotopologue_id=1)


def test_aer_headers_coupling_and_isotope_encoding(tmp_path: Path) -> None:
    path = tmp_path / "lines"
    coefficients = " 1" + (f"{0.0:13.5E}{0.0:11.3E}" * 4) + " 1\n"
    path.write_text(
        "> Copyright © AER\n%%%%%%%%\n\n"
        + record(flag=-1)
        + coefficients
        + record(4)
        + record(isotope="0")
        + record(isotope="A")
    )
    options = dict(molecule_id=1, isotopologue_id=1, interval_cm1=(900.0, 1000.0))
    with pytest.raises(ValueError, match="coupling"):
        read_aer_lines(path, **options)
    assert len(read_aer_lines(path, coupling="ignore", **options).centre_cm1) == 1
    for isotope in (10, 11):
        assert (
            len(
                read_aer_lines(
                    path, molecule_id=1, isotopologue_id=isotope, interval_cm1=(900.0, 1000.0)
                ).centre_cm1
            )
            == 1
        )
    for text in (
        record(flag=-1),
        record(flag=-1) + "bad\n",
        "%%%%%%%\n",
        record(isotope=" "),
        record(molecule=0),
        record().replace("1.000E-25", "      nan"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            read_aer_lines(path, coupling="ignore", **options)
    path.write_text(record())
    with pytest.raises(ValueError, match="policy"):
        invalid_policy: Any = "bad"
        read_aer_lines(path, coupling=invalid_policy, **options)


def test_partition_support_and_invalid_tables(tmp_path: Path) -> None:
    q = partitions(tmp_path)
    np.testing.assert_array_equal(q.temperatures_k, [200.0, 296.0, 350.0])
    np.testing.assert_array_equal(q.partition_sums, [100.0, 148.0, 175.0])
    path = tmp_path / "q.csv"
    with pytest.raises(ValueError, match="isotope"):
        read_partition_function_table(path, molecule_id=1, isotopologue_id=2)
    for text in (
        "wrong,header\n",
        "molecule_id,isotopologue_id,temperature_k,partition_sum\n1,1,296,148\n1,1,296,150\n",
        "molecule_id,isotopologue_id,temperature_k,partition_sum\n1,1,200,-1\n1,1,300,100\n",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            read_partition_function_table(path, molecule_id=1, isotopologue_id=1)
