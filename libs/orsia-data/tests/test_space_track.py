"""Mocked Space-Track transport policies, never an authenticated live-provider check."""

import io
import json
from datetime import UTC, datetime
from email.message import Message
from typing import Any, cast
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from orsia_data.acquisition.orbits import SpaceTrackClient

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 2, tzinfo=UTC)
OMM = {"NORAD_CAT_ID": "25544"}


class Response(io.BytesIO):
    def __init__(self, payload, url):
        super().__init__(payload)
        self.url = url

    def geturl(self):
        return self.url


class Transport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.now = 0.0
        self.waits = []

    def __call__(self, request, *, timeout):
        self.calls.append(request)
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return Response(value, request.full_url)

    def clock(self):
        return self.now

    def sleep(self, delay):
        self.waits.append(delay)
        self.now += delay

    def client(self, **kwargs):
        return SpaceTrackClient(
            lambda: ("secret-identity", "secret-password"),
            open_url=self,
            clock=self.clock,
            sleep=self.sleep,
            **kwargs,
        )


def error(status, headers=None):
    return HTTPError(
        "https://www.space-track.org/private",
        status,
        "secret-password",
        headers or {},
        io.BytesIO(b"secret-password"),
    )


def test_download_bundles_ids_and_publishes_only_native_payload(tmp_path):
    native = json.dumps([OMM, dict(OMM, NORAD_CAT_ID=123)]).encode()
    transport = Transport(b"{}", native)
    path = tmp_path / "native.json"
    with transport.client() as client:
        assert client.download((25544, 123), path) == path
        assert "secret" not in repr(client)
        with pytest.raises(FileExistsError):
            client.download((25544, 123), path)
    assert path.read_bytes() == native
    assert len(transport.calls) == 2
    login, query = transport.calls
    assert login.full_url == "https://www.space-track.org/ajaxauth/login"
    assert b"identity=secret-identity" in login.data
    assert query.data is None
    assert "/NORAD_CAT_ID/123,25544/" in query.full_url and query.full_url.endswith("/format/json")
    assert list(tmp_path.iterdir()) == [path]
    assert not client._cookies and client._credentials is None and client._open is None
    with pytest.raises(RuntimeError, match="closed"):
        client.download((25544,), tmp_path / "other")
    with pytest.raises(RuntimeError, match="closed"):
        client.__enter__()


def test_gp_hourly_spacing_and_history_once_per_selection(tmp_path):
    transport = Transport(b"{}", json.dumps(OMM).encode(), json.dumps(OMM).encode())
    with transport.client() as client:
        client.download((25544,), tmp_path / "first")
        with pytest.raises(RuntimeError, match="waiting budget"):
            client.download((25544,), tmp_path / "second")
        client.download((25544,), tmp_path / "history", history_utc=(EPOCH, END))
        with pytest.raises(RuntimeError, match="already retrieved"):
            client.download((25544,), tmp_path / "history-again", history_utc=(EPOCH, END))
    assert "/class/gp_history/" in transport.calls[-1].full_url
    assert "2026-01-01T00:00:00--2026-01-02T00:00:00" in transport.calls[-1].full_url


def test_maximum_omm_catalogue_id_is_sent_without_changing_an_existing_sidecar(tmp_path):
    identifier = 2147483647
    payload = json.dumps([dict(OMM, NORAD_CAT_ID=identifier)]).encode()
    transport = Transport(b"{}", payload)
    sidecar = tmp_path / "native.json.provenance.json"
    sidecar.write_bytes(b"caller-owned")
    with transport.client() as client:
        path = client.download((identifier,), tmp_path / "native.json", history_utc=(EPOCH, END))
    assert f"/NORAD_CAT_ID/{identifier}/" in transport.calls[-1].full_url
    assert path.read_bytes() == payload
    assert sidecar.read_bytes() == b"caller-owned"


def test_tle_download_and_no_implicit_login_for_local_reuse(tmp_path):
    transport = Transport(b"", b"opaque TLE response")
    with transport.client() as client:
        client.download((25544,), tmp_path / "native.tle", format="tle")
    assert transport.calls[-1].full_url.endswith("/format/tle")
    assert (tmp_path / "native.tle").read_bytes() == b"opaque TLE response"


@pytest.mark.parametrize("reply", [b"", b"{}", b'""', b'  ""\n'])
def test_empty_login_success_responses_allow_the_element_query(tmp_path, reply):
    transport = Transport(reply, json.dumps(OMM).encode())
    with transport.client() as client:
        client.download((25544,), tmp_path / "native.json")
    assert len(transport.calls) == 2
    assert "/class/gp/" in transport.calls[-1].full_url


@pytest.mark.parametrize(
    "reply",
    [
        b'{"Login":"Failed"}',
        b'{"unexpected":"value"}',
        b'"unexpected"',
        b"[]",
        b"null",
        b"false",
        b"0",
        b"login html",
        b"<html>login</html>",
        error(401),
        error(403),
    ],
)
def test_authentication_failures_are_redacted_and_write_nothing(tmp_path, reply):
    transport = Transport(reply)
    with (
        transport.client() as client,
        pytest.raises(RuntimeError, match="authentication") as caught,
    ):
        client.download((25544,), tmp_path / "native")
    assert "secret" not in str(caught.value)
    assert len(transport.calls) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "reply",
    [
        error(302),
        error(404),
        error(429),
        error(503),
        URLError("secret-password"),
        TimeoutError("secret-password"),
    ],
)
def test_service_failures_are_explicit_redacted_and_bounded(tmp_path, reply):
    transport = Transport(b"{}", reply)
    with transport.client() as client, pytest.raises(RuntimeError) as caught:
        client.download((25544,), tmp_path / "native")
    assert "secret" not in str(caught.value) and len(transport.calls) == 2
    assert list(tmp_path.iterdir()) == []


def test_retry_after_and_gp_retry_respect_wait_bound(tmp_path):
    transport = Transport(error(429, {"Retry-After": "4"}), b"{}", json.dumps(OMM).encode())
    with transport.client(attempts=2, max_wait_s=5) as client:
        client.download((25544,), tmp_path / "native")
    assert 4 in transport.waits
    transport = Transport(b"{}", error(503), json.dumps(OMM).encode())
    with transport.client(attempts=2, max_wait_s=5) as client:
        with pytest.raises(RuntimeError, match="waiting budget"):
            client.download((25544,), tmp_path / "failed")
    assert len(transport.calls) == 2


@pytest.mark.parametrize(
    "payload", [b"[]", b"login html", json.dumps(dict(OMM, NORAD_CAT_ID=1)).encode()]
)
def test_opaque_provider_response_is_retained(tmp_path, payload):
    transport = Transport(b"{}", payload)
    with transport.client() as client:
        path = client.download((25544,), tmp_path / "native")
    assert path.read_bytes() == payload


@pytest.mark.parametrize(
    ("format", "ids"),
    [
        ("omm", (True,)),
        ("omm", (1.0,)),
        ("omm", ("123",)),
        ("omm", ([1],)),
        ("omm", (2147483648,)),
        ("tle", (100000,)),
    ],
)
def test_invalid_catalogue_ids_fail_before_login_or_publication(tmp_path, format, ids):
    transport = Transport()
    with transport.client() as client, pytest.raises(ValueError, match="identifiers"):
        client.download(ids, tmp_path / "invalid", format=format)
    assert not transport.calls and not list(tmp_path.iterdir())


def test_invalid_selection_and_existing_payload(tmp_path):
    transport = Transport()
    with transport.client() as client:
        for ids in ((), (1, 1), (0,)):
            with pytest.raises(ValueError, match="identifiers"):
                client.download(ids, tmp_path / "invalid")
        with pytest.raises(ValueError, match="format"):
            client.download((25544,), tmp_path / "invalid", format=cast(Any, "xml"))
        for interval in (
            (END, EPOCH),
            (EPOCH.replace(tzinfo=None), END),
            (EPOCH.replace(microsecond=1), END),
        ):
            with pytest.raises(ValueError, match="history"):
                client.download((25544,), tmp_path / "invalid", history_utc=interval)
        (tmp_path / "exists").symlink_to(tmp_path / "missing")
        with pytest.raises(FileExistsError):
            client.download((25544,), tmp_path / "exists")
    assert not transport.calls


def test_request_bounds_credentials_and_response_limits(tmp_path):
    cases: list[dict[str, Any]] = [
        {"timeout_s": 0},
        {"max_bytes": 0},
        {"attempts": 4},
        {"max_wait_s": -1},
    ]
    for kwargs in cases:
        with pytest.raises(ValueError, match="bounds"):
            SpaceTrackClient(lambda: ("a", "b"), **kwargs)
    transport = Transport(b"1234")
    with transport.client(max_bytes=3) as client, pytest.raises(ValueError, match="byte bound"):
        client.download((25544,), tmp_path / "oversize")
    with SpaceTrackClient(lambda: ("", "")) as client, pytest.raises(ValueError, match="identity"):
        client.download((25544,), tmp_path / "empty")

    def failed():
        raise RuntimeError("secret-password")

    with (
        SpaceTrackClient(failed) as client,
        pytest.raises(RuntimeError, match="supplier") as caught,
    ):
        client.download((25544,), tmp_path / "failed")
    assert "secret" not in str(caught.value)


def test_default_transport_refuses_login_redirect(tmp_path):
    with patch("urllib.request.HTTPSHandler.https_open") as send:
        response = send.return_value
        response.code, response.msg = 302, "Found"
        response.headers = Message()
        response.headers["Location"] = "https://other.example/"
        response.info.return_value = response.headers
        with (
            SpaceTrackClient(lambda: ("unused", "unused")) as client,
            pytest.raises(RuntimeError, match="redirect refused"),
        ):
            client.download((25544,), tmp_path / "redirect")
        send.assert_called_once()


def test_minute_and_hour_request_limits_use_bounded_wait():
    transport = Transport(b"{}")
    with transport.client(max_wait_s=1) as client:
        client._requests = [0.0] * 29
        with pytest.raises(RuntimeError, match="waiting budget"):
            client._login()
        client._requests = [0.0] * 299
        with pytest.raises(RuntimeError, match="waiting budget"):
            client._login()
    assert not transport.calls
