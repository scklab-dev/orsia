"""Offline tests for explicit weather acquisitions and no-clobber publication."""

from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from orsia_data.acquisition.atmosphere import (
    download_cams,
    download_era5,
    download_gfs,
    download_ifs,
    gfs_valid_time,
)
from orsia_data.acquisition.atmosphere import gfs as gfs_module
from orsia_data.acquisition.transfer import file_sha256

CYCLE = datetime(2025, 1, 1, tzinfo=UTC)


def test_explicit_provider_requests_and_no_clobber(tmp_path: Path) -> None:
    calls = []
    request: dict[str, object] = {"variable": ["temperature"], "date": "2025-01-01"}

    def retrieve(product: str, payload: dict[str, object], target: str) -> None:
        calls.append((product, payload.copy()))
        payload["date"] = "mutated"
        Path(target).write_bytes(b"native")

    target = tmp_path / "era5.nc"
    assert (
        download_era5(
            product="reanalysis-era5-pressure-levels",
            request=request,
            retrieve=retrieve,
            destination=target,
        )
        == target
    )
    assert request["date"] == "2025-01-01"
    assert calls[0][0] == "reanalysis-era5-pressure-levels"
    assert len(file_sha256(target)) == 64
    with pytest.raises(FileExistsError):
        download_era5(
            product="reanalysis-era5-pressure-levels",
            request=request,
            retrieve=retrieve,
            destination=target,
        )
    assert len(calls) == 1
    for product in (
        "cams-global-greenhouse-gas-forecasts",
        "cams-global-atmospheric-composition-forecasts",
        "cams-global-ghg-reanalysis-egg4",
    ):
        # Native product separation, not a generic 'CAMS' label.
        download_cams(
            product=product,
            request=request,
            retrieve=retrieve,  # type: ignore
            destination=tmp_path / product,
            expected_sha256=file_sha256(target),
        )
    assert [c[0] for c in calls[1:]] == [
        "cams-global-greenhouse-gas-forecasts",
        "cams-global-atmospheric-composition-forecasts",
        "cams-global-ghg-reanalysis-egg4",
    ]


@pytest.mark.parametrize(
    "behavior", ["raise", "empty", "absent", "oversize", "digest", "race", "symlink"]
)
def test_sdk_failure_cleanup(tmp_path: Path, behavior: str) -> None:
    destination = tmp_path / "result"

    def retrieve(product: str, request: dict[str, object], target: str) -> None:
        path = Path(target)
        if behavior == "absent":
            return
        if behavior == "symlink":
            path.symlink_to(destination)
            return
        path.write_bytes(b"" if behavior == "empty" else b"native")
        if behavior == "raise":
            raise RuntimeError("SDK failed")
        if behavior == "race":
            destination.write_bytes(b"other writer")

    with pytest.raises((RuntimeError, ValueError, FileExistsError)):
        download_cams(
            product="cams-global-greenhouse-gas-forecasts",
            request={"date": "x"},
            retrieve=retrieve,
            destination=destination,
            max_bytes=1 if behavior == "oversize" else 20,
            expected_sha256="0" * 64 if behavior == "digest" else None,
        )
    assert list(tmp_path.iterdir()) == ([destination] if behavior == "race" else [])
    if behavior == "race":
        assert destination.read_bytes() == b"other writer"


def test_invalid_provider_selection(tmp_path: Path) -> None:
    def forbidden(*args: object) -> None:
        pytest.fail("unexpected network call")

    with pytest.raises(ValueError):
        download_cams(
            product="cams",  # type: ignore[bad-argument-type]
            request={"x": 1},
            retrieve=forbidden,  # type: ignore
            destination=tmp_path / "a",
        )
    with pytest.raises(ValueError):
        download_era5(
            product="era5",  # type: ignore[bad-argument-type]
            request={"x": 1},
            retrieve=forbidden,  # type: ignore
            destination=tmp_path / "a",
        )
    cases: tuple[tuple[dict[str, object], int, str | None], ...] = (
        ({}, 20, None),
        ({"x": 1}, 0, None),
        ({"x": 1}, 20, "bad"),
    )
    for request, size, digest in cases:
        with pytest.raises(ValueError):
            download_cams(
                product="cams-global-greenhouse-gas-forecasts",
                request=request,
                retrieve=forbidden,
                destination=tmp_path / "a",
                max_bytes=size,
                expected_sha256=digest,
            )


def test_gfs_url_cycle_lead_and_area(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def transport(url: str, destination: Path, **kwargs: object) -> Path:
        calls.append((url, kwargs))
        return destination

    monkeypatch.setattr(gfs_module, "download_file", transport)
    target = tmp_path / "gfs.grib2"
    assert (
        download_gfs(
            cycle=CYCLE,
            lead_hours=3,
            variables=("TMP", "SPFH"),
            levels=("1000 mb", "surface"),
            area=(0, 20, -5, 10),
            destination=target,
        )
        == target
    )
    query = parse_qs(urlsplit(calls[0][0]).query)
    assert query["file"] == ["gfs.t00z.pgrb2.0p25.f003"]
    assert query["dir"] == ["/gfs.20250101/00/atmos"]
    assert query["lev_1000 mb"] == ["on"]
    assert query["var_SPFH"] == ["on"]
    assert gfs_valid_time(CYCLE, 3) == datetime(2025, 1, 1, 3, tzinfo=UTC)
    for cycle, lead in (
        (datetime(2025, 1, 1), 0),
        (CYCLE.replace(hour=1), 0),
        (CYCLE, -1),
        (CYCLE, 385),
        (CYCLE, 121),
    ):
        with pytest.raises(ValueError):
            gfs_valid_time(cycle, lead)
    for area, variables, levels in (
        ((20, 0, 0, 10), ("TMP",), ("surface",)),
        ((0, 20, 0, 10), (), ("surface",)),
        ((0, 20, 0, 10), ("TMP",), ()),
    ):
        with pytest.raises(ValueError):
            download_gfs(
                cycle=CYCLE,
                lead_hours=0,
                variables=variables,
                levels=levels,
                area=area,
                destination=target,
            )


def test_ifs_selection_is_explicit_and_staged(tmp_path: Path) -> None:
    path = tmp_path / "ifs.grib2"
    request: dict[str, object] = dict(
        date=20250101, time=0, type="fc", step=0, param=["t", "q"], levtype="pl", levelist=[850]
    )
    before = request.copy()

    def retrieve(**kwargs):
        assert kwargs == before | {"target": kwargs["target"]}
        temp = Path(kwargs["target"])
        assert temp != path
        kwargs["param"].clear()
        temp.write_bytes(b"native")

    assert download_ifs(request=request, retrieve=retrieve, destination=path, max_bytes=10) == path
    assert request["param"] == ["t", "q"] and path.read_bytes() == b"native"
    for invalid in (
        {},
        request | {"target": path},
        request | {"levtype": "sfc"},
        request | {"date": None},
    ):
        with pytest.raises(ValueError, match="selection"):
            download_ifs(request=invalid, retrieve=retrieve, destination=path, max_bytes=10)
    with pytest.raises(FileExistsError):
        download_ifs(request=request, retrieve=retrieve, destination=path, max_bytes=10)
