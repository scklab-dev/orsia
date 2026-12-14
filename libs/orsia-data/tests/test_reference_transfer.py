"""Verify native reference transfer independently of payload decoding."""

from email.message import Message
from gzip import compress
from hashlib import sha256
from io import BytesIO
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from orsia_data.acquisition import transfer
from orsia_data.acquisition.solar import download_lisird_solar_irradiance
from orsia_data.acquisition.spectroscopy import (
    download_hitran_lines,
    download_mt_ckd_water_continuum,
)


def simulate(monkeypatch, body, expected_url, error=False, *, encoded=False):
    calls = []

    class Response(BytesIO):
        headers = Message()

        def geturl(self):
            return expected_url

    Response.headers["Content-Length"] = str(len(body))
    if encoded:
        Response.headers["Content-Encoding"] = "gzip"

    def open_url(url, *, timeout):
        if isinstance(url, Request):
            assert url.get_header("Accept-encoding") == "gzip"
            url = url.full_url
        assert url == expected_url
        calls.append(url)
        if error:
            raise HTTPError(url, 503, "simulated", Message(), None)
        return Response(body)

    monkeypatch.setattr(transfer, "urlopen", open_url)
    return calls


@pytest.mark.parametrize("product", ["tsis1_hsrs", "tsis1_hsrs_p025nm"])
def test_lisird_retains_raw_bytes_and_rejects_overwrite(tmp_path, monkeypatch, product):
    body = b"unrecognized,columns\n1,2\n"
    calls = simulate(monkeypatch, body, f"https://lasp.colorado.edu/lisird/latis/dap/{product}.csv")
    path = tmp_path / "native.csv"
    kwargs: dict[str, Any] = dict(product=product, edition=cast(Any, "current"), destination=path)
    assert (
        download_lisird_solar_irradiance(expected_sha256=sha256(body).hexdigest(), **kwargs) == path
    )
    with pytest.raises(FileExistsError):
        download_lisird_solar_irradiance(**kwargs)
    assert len(calls) == 1 and path.read_bytes() == body


@pytest.mark.parametrize("changes", [{"product": "bad"}, {"edition": "pinned"}])
def test_lisird_selection_is_explicit(tmp_path, changes):
    options: dict[str, Any] = dict(
        product="tsis1_hsrs", edition="current", destination=tmp_path / "never"
    )
    with pytest.raises(ValueError):
        download_lisird_solar_irradiance(**(options | changes))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("body", [b"unrecognized native bytes\r\n", b""])
def test_hitran_query_publishes_only_native_payload(tmp_path, monkeypatch, body):
    url = "https://hitran.org/lbl/api?iso_ids_list=7&numin=900.0&numax=1000.0"
    calls = simulate(monkeypatch, compress(body) if body else body, url, encoded=bool(body))
    options: dict[str, Any] = dict(
        global_isotopologue_id=7,
        interval_cm1=(900.0, 1000.0),
        edition="current",
        directory=tmp_path / "native",
    )
    path = download_hitran_lines(expected_sha256=sha256(body).hexdigest(), **options)
    with pytest.raises(FileExistsError):
        download_hitran_lines(**options)
    assert calls == [url] and path.read_bytes() == body
    assert path.name == "lines.data" and list(path.parent.iterdir()) == [path]


def test_hitran_digest_failure_leaves_no_payload_or_receipt(tmp_path, monkeypatch):
    simulate(
        monkeypatch, b"native", "https://hitran.org/lbl/api?iso_ids_list=7&numin=900&numax=1000"
    )
    with pytest.raises(ValueError, match="checksum"):
        download_hitran_lines(
            global_isotopologue_id=7,
            interval_cm1=(900, 1000),
            edition="current",
            directory=tmp_path / "native",
            expected_sha256="0" * 64,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "changes",
    [
        {"edition": "old"},
        {"global_isotopologue_id": True},
        {"global_isotopologue_id": 0},
        {"interval_cm1": (float("nan"), 1000.0)},
        {"interval_cm1": (1000.0, 900.0)},
    ],
)
def test_hitran_bad_selection_precedes_effects(tmp_path, changes):
    options: dict[str, Any] = dict(
        global_isotopologue_id=7,
        interval_cm1=(900.0, 1000.0),
        edition="current",
        directory=tmp_path / "native",
    )
    with pytest.raises(ValueError):
        download_hitran_lines(**(options | changes))
    assert not list(tmp_path.iterdir())


def test_hitran_transport_failure_cleans_owned_directory(tmp_path, monkeypatch):
    simulate(
        monkeypatch,
        b"",
        "https://hitran.org/lbl/api?iso_ids_list=7&numin=900&numax=1000",
        error=True,
    )
    with pytest.raises(HTTPError):
        download_hitran_lines(
            global_isotopologue_id=7,
            interval_cm1=(900, 1000),
            edition="current",
            directory=tmp_path / "native",
        )
    assert not list(tmp_path.iterdir())


def test_mt_ckd_transfer_is_raw(tmp_path, monkeypatch):
    url = "https://raw.githubusercontent.com/AER-RC/MT_CKD_H2O/4.3/data/absco-ref_wv-mt-ckd.nc"
    body = b"opaque MT_CKD source"
    calls = simulate(monkeypatch, body, url)
    path = tmp_path / "water.nc"
    with pytest.raises(ValueError):
        download_mt_ckd_water_continuum(edition=cast(Any, "current"), destination=path)
    assert download_mt_ckd_water_continuum(edition="4.3", destination=path).read_bytes() == body
    with pytest.raises(FileExistsError):
        download_mt_ckd_water_continuum(edition="4.3", destination=path)
    assert calls == [url]
