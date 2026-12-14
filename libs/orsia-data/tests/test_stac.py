"""Offline native STAC pages, explicit traversal and credential confinement."""

import builtins
import io
import json
from dataclasses import replace
from email.message import Message
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest

from orsia_data.acquisition import transfer
from orsia_data.acquisition.http import JsonSession, _NoRedirect
from orsia_data.acquisition.imagery import CdseAuth, CdseClient
from orsia_data.acquisition.stac import (
    StacClient,
    asset_href,
    read_document,
    read_item,
    resolve_asset,
    select_assets,
)

ROOT = "https://catalogue.test/v1/"
EMPTY = {"type": "FeatureCollection", "features": [], "links": []}


def session_for(pages, calls, **kwargs):
    replies = iter(pages)

    def open_url(request, timeout):
        calls.append(request)
        value = next(replies)
        return io.BytesIO(value if isinstance(value, bytes) else json.dumps(value).encode())

    return JsonSession(open_url=open_url, **kwargs)


def landing(method="GET"):
    return {
        "conformsTo": ["https://api.stacspec.org/v1.0.0/item-search"],
        "links": [{"rel": "search", "href": "search", "method": method}],
    }


def _full_item(identifier):
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://extensions.test/do-not-fetch.json"],
        "id": identifier,
        "geometry": None,
        "properties": {
            "datetime": "2025-03-01T10:00:00Z",
            "auth:schemes": {"public": {"type": "http", "scheme": "bearer"}},
        },
        "assets": {
            "B01": {
                "href": "data/relative.tif",
                "roles": ["data"],
                "type": "image/tiff",
                "alternate": {
                    "https": {"href": "https://assets.test/relative.tif", "auth:refs": ["public"]}
                },
            },
            "B02": {"href": "s3://assets.test/native.tif"},
        },
        "collection": "native",
        "links": [
            {"rel": "root", "href": ROOT},
            {"rel": "self", "href": ROOT + f"collections/native/items/{identifier}"},
            {"rel": "collection", "href": ROOT + "collections/native"},
        ],
    }


def test_typed_items_keep_addresses_and_follow_the_native_page_limit(monkeypatch):
    from stac_pydantic import Item
    from stac_pydantic.shared import Asset

    def unexpected_connection(*args, **kwargs):
        pytest.fail("STAC validation must not follow assets or fetch schemas")

    monkeypatch.setattr("socket.socket.connect", unexpected_connection)
    calls = []
    page1 = EMPTY | {
        "features": [_full_item("one"), _full_item("two")],
        "links": [{"rel": "next", "href": "?page=2"}],
    }
    page2 = EMPTY | {
        "features": [_full_item("three")],
        "links": [{"rel": "next", "href": "?page=3"}],
    }
    client = StacClient(ROOT, session=session_for([landing(), page1, page2], calls))
    items = client.items({"collections": ["native"]}, max_pages=2)
    assert not calls
    located = next(items)
    first = located.item
    assert isinstance(first, Item) and first.id == "one"
    assert len(calls) == 2
    assert first.assets["B01"].href == "data/relative.tif"
    assert first.assets["B02"].href == "s3://assets.test/native.tif"
    assert asset_href(located, "B01") == ROOT + "collections/native/items/data/relative.tif"
    assert (
        resolve_asset(located, "B01", alternate="https").href == "https://assets.test/relative.tif"
    )
    selected = select_assets(located, role="data", media_type="image/tiff")
    assert list(selected) == ["B01"] and isinstance(selected["B01"], Asset)
    extra = selected["B01"].model_extra
    assert extra is not None
    extra["alternate"]["https"]["href"] = "changed"
    assert first.assets["B01"].model_extra == {
        "alternate": {
            "https": {"href": "https://assets.test/relative.tif", "auth:refs": ["public"]}
        }
    }
    assert first.properties.model_extra is not None
    assert (
        first.properties.model_extra["auth:schemes"]
        == _full_item("one")["properties"]["auth:schemes"]
    )
    assert next(items).item.id == "two" and len(calls) == 2
    assert [item.item.id for item in items] == ["three"]
    assert len(calls) == 3 and calls[-1].full_url == ROOT + "search?page=2"


def test_projected_results_are_native_and_typed_iteration_reports_validation_failure():
    from pydantic import ValidationError

    parameters = {
        "fields": {"include": ["id"]},
        "filter": {"op": "=", "args": [{"property": "platform"}, "sentinel-2a"]},
        "filter-lang": "cql2-json",
    }
    fragment = {"id": "projected"}
    page = EMPTY | {
        "features": [_full_item("valid"), fragment],
        "links": [{"rel": "next", "href": "?page=2"}],
    }
    calls = []
    raw = StacClient(ROOT, session=session_for([landing("POST"), page], calls))
    assert list(raw.pages(parameters, method="POST", max_pages=1)) == [page]

    calls = []
    typed = StacClient(ROOT, session=session_for([landing("POST"), page], calls))
    items = typed.items(parameters, method="POST", max_pages=2)
    assert next(items).item.id == "valid"
    with pytest.raises(ValidationError):
        next(items)
    assert len(calls) == 2 and json.loads(calls[-1].data) == parameters


def test_json_pages_still_work_without_optional_typed_items(monkeypatch):
    import_module = builtins.__import__

    def missing_optional_backend(name, *args, **kwargs):
        if name == "stac_pydantic":
            raise ModuleNotFoundError(name="stac_pydantic")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_optional_backend)
    calls = []
    page = EMPTY | {"features": [_full_item("one")]}
    client = StacClient(ROOT, session=session_for([landing(), page, landing(), page], calls))
    with pytest.raises(ImportError, match=r"orsia-data\[stac\]"):
        next(client.items({}, max_pages=1))
    assert list(client.pages({}, max_pages=1)) == [page]


def test_missing_pystac_client_fails_before_network(monkeypatch):
    import_module = builtins.__import__

    def missing_optional_backend(name, *args, **kwargs):
        if name == "orsia_data.acquisition.stac.transport":
            raise ModuleNotFoundError(name="pystac_client")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_optional_backend)
    calls = []
    with pytest.raises(ModuleNotFoundError, match=r"orsia-data\[stac\]"):
        StacClient(ROOT, session=session_for([], calls)).search({})
    assert calls == []


def test_get_pages_relative_links_metadata_and_assets():
    calls = []
    item = {
        "id": "native",
        "assets": {
            "B01": {
                "href": "data/a.tif",
                "type": "image/tiff",
                "roles": ["data"],
                "vendor:extension": {"x": 1},
            },
            "preview": {"href": "https://assets.test/preview", "roles": ["thumbnail"]},
        },
    }
    page = EMPTY | {
        "features": [item],
        "vendor:quality": [1],
        "links": [{"rel": "next", "href": "?page=2"}],
    }
    session = session_for([landing(), page, EMPTY], calls)
    with StacClient(ROOT, session=session) as client:
        parameters = {
            "bbox": [1, 2, 3, 4],
            "collections": ["a", "b"],
            "limit": 2,
            "query": {"eo:cloud_cover": {"lt": 10}},
            "filter": "eo:cloud_cover < 10",
            "filter-lang": "cql2-text",
        }
        pages = list(client.pages(parameters, max_pages=4))
    assert pages == [page, EMPTY]
    assert calls[2].full_url == ROOT + "search?page=2"
    query = parse_qs(urlsplit(calls[1].full_url).query)
    assert query["bbox"] == ["1,2,3,4"] and query["collections"] == ["a,b"]
    assert json.loads(query["query"][0]) == parameters["query"]
    assert query["filter"] == [parameters["filter"]]
    assert query["filter-lang"] == ["cql2-text"]
    selected = select_assets(item, role="data", media_type="image/tiff")
    assert list(selected) == ["B01"]
    selected["B01"]["vendor:extension"]["x"] = 7
    assert item["assets"]["B01"]["vendor:extension"]["x"] == 1
    assert asset_href(item, "B01", document_url=ROOT + "item.json") == ROOT + "data/a.tif"
    assert select_assets({}) == {}
    with pytest.raises(RuntimeError, match="closed"):
        client.landing_page()


def test_post_merge_replacement_page_cap_and_no_input_mutation():
    calls = []
    page1 = EMPTY | {
        "links": [
            {
                "rel": "next",
                "href": "search",
                "method": "POST",
                "body": {"token": "p2"},
                "merge": True,
            }
        ]
    }
    page2 = EMPTY | {
        "links": [{"rel": "next", "href": "search", "method": "POST", "body": {"only": "cursor"}}]
    }
    session = session_for([landing("POST"), page1, page2, EMPTY], calls)
    parameters = {"collections": ["native"], "limit": 1}
    client = StacClient(ROOT, session=session)
    iterator = client.pages(parameters, method="POST", max_pages=3)
    first = next(iterator)
    # Caller mutation of a yielded page cannot alter the retained continuation.
    first["links"][0]["body"]["token"] = "changed"
    assert len(list(iterator)) == 2
    assert json.loads(calls[1].data) == parameters
    assert json.loads(calls[2].data) == parameters | {"token": "p2"}
    assert json.loads(calls[3].data) == {"only": "cursor"}
    assert parameters == {"collections": ["native"], "limit": 1}
    calls = []
    client = StacClient(ROOT, session=session_for([landing(), page1], calls))
    assert client.search({}) == page1
    assert len(calls) == 2  # No prefetch, even though a next link exists.


@pytest.mark.parametrize(
    "link",
    [
        {"rel": "next", "href": "search?", "method": "GET"},
        {"rel": "next", "href": "http://elsewhere.test/a"},
        {"rel": "next", "href": "https://user:secret@elsewhere.test/a"},
        {"rel": "next", "href": "next", "headers": {"Authorization": "stolen"}},
        {"rel": "next", "href": "next", "headers": {"Host": "elsewhere.test"}},
        {"rel": "next", "href": "next", "method": "DELETE"},
    ],
)
def test_unsafe_or_repeated_pagination_fails(link):
    calls = []
    page = EMPTY | {"links": [link]}
    client = StacClient(ROOT, session=session_for([landing(), page, page], calls))
    with pytest.raises(ValueError):
        list(client.pages({}, max_pages=5))


@pytest.mark.parametrize(
    "links", [None, [None], [{"rel": "search"}], [{"rel": "search", "href": 3}]]
)
def test_malformed_stac_search_links_fail_before_fetching_search(links):
    calls = []
    client = StacClient(ROOT, session=session_for([{"links": links}], calls))
    with pytest.raises(ValueError, match="STAC link"):
        client.search({})
    assert len(calls) == 1


@pytest.mark.parametrize(
    "next_link",
    [
        {"rel": "next"},
        {"rel": "next", "href": "next", "method": "POST", "merge": True, "body": ["bad"]},
        {"rel": "next", "href": "next", "headers": {"Accept": 7}},
        {"rel": "next", "href": "next", "method": "POST", "merge": "yes"},
    ],
)
def test_malformed_stac_next_links_fail_when_followed(next_link):
    calls = []
    page = EMPTY | {"links": [next_link]}
    client = StacClient(ROOT, session=session_for([landing(), page], calls))
    pages = client.pages({}, max_pages=2)
    assert next(pages) == page
    with pytest.raises(ValueError):
        next(pages)
    assert len(calls) == 2


def test_empty_capabilities_invalid_pages_and_ambiguous_links():
    for document in ({}, {"links": [*landing()["links"], *landing()["links"]]}):
        client = StacClient(ROOT, session=session_for([document], []))
        with pytest.raises(ValueError, match="advertise"):
            client.search({})
    for page in ({}, EMPTY | {"features": None}):
        with pytest.raises(ValueError, match="ItemCollection"):
            StacClient(ROOT, session=session_for([landing(), page], [])).search({})
    page = EMPTY | {"links": [{"rel": "next", "href": "a"}, {"rel": "next", "href": "b"}]}
    client = StacClient(ROOT, session=session_for([landing(), page], []))
    with pytest.raises(ValueError, match="ambiguous"):
        list(client.pages({}, max_pages=2))
    for max_pages, method in ((0, "GET"), (1, "PUT")):
        with pytest.raises(ValueError):
            list(client.pages({}, max_pages=max_pages, method=method))
    with pytest.raises(ValueError, match="mutually exclusive"):
        client.search({"bbox": [], "intersects": {}})


def test_search_ignores_other_advertised_media_types():
    root = landing()
    root["links"].append({"rel": "search", "href": "html", "type": "text/html"})
    calls = []
    client = StacClient(ROOT, session=session_for([root, EMPTY], calls))
    assert client.search({}) == EMPTY
    assert "/html" not in calls[-1].full_url


def test_json_session_trust_bounds_lifecycle_and_no_credentials_lookup(monkeypatch):
    monkeypatch.setenv("CDSE_PASSWORD", "not-to-be-read")
    calls, token_calls = [], []
    session = session_for(
        [{}, {}, {}],
        calls,
        token=lambda: token_calls.append(1) or "secret",
        trusted_hosts=("catalogue.test",),
    )
    with session:
        session.request(ROOT)
        session.request("https://catalogue.test.attacker.test/path")
        session.request("https://elsewhere.test/path")
    assert token_calls == [1]
    assert calls[0].get_header("Authorization") == "Bearer secret"
    assert all(call.get_header("Authorization") is None for call in calls[1:])
    assert "secret" not in repr(session)
    with pytest.raises(RuntimeError, match="closed"):
        session.request(ROOT)
    with pytest.raises(RuntimeError):
        session.__enter__()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_s": 0},
        {"timeout_s": float("nan")},
        {"max_bytes": 0},
        {"token": lambda: "token"},
        {"trusted_hosts": ("*.test",)},
    ],
)
def test_invalid_session_policy(kwargs):
    with pytest.raises(ValueError):
        JsonSession(**kwargs)


@pytest.mark.parametrize(
    "url,kwargs",
    [
        ("http://example.test/", {}),
        ("https://example.test:444/", {}),
        ("https://user:pw@example.test/", {}),
        ("https:///path", {}),
        (ROOT, {"method": "GET", "body": {}}),
        (ROOT, {"method": "POST", "form": b"a=b", "body": {}}),
        (ROOT, {"headers": {"Accept": "json\r\ninjected"}}),
    ],
)
def test_invalid_json_request(url, kwargs):
    session = session_for([], [])
    with pytest.raises(ValueError):
        session.request(url, **kwargs)


@pytest.mark.parametrize("content,max_bytes", [(b"[]", 10), (b"bad", 10), (b"{}", 1)])
def test_malformed_and_oversize_json(content, max_bytes):
    with pytest.raises(ValueError):
        session_for([content], [], max_bytes=max_bytes).request(ROOT)


def test_json_errors_redirects_and_borrowed_session():
    calls = []
    session = session_for([{}, {}], calls)
    client = StacClient(ROOT, session=session)
    client.close()
    assert session.request(ROOT) == {}  # Borrowed resource remains usable.
    with pytest.raises(RuntimeError):
        client.__enter__()
    owned = StacClient(ROOT)
    owned.close()
    assert (
        _NoRedirect().redirect_request(Request(ROOT), None, 302, "", {}, "https://other.test")
        is None
    )

    def denied(*args, **kwargs):
        raise HTTPError(ROOT, 401, "denied", Message(), None)

    with pytest.raises(HTTPError):
        JsonSession(open_url=denied).request(ROOT)
    with pytest.raises(ValueError, match="token"):
        session_for([], [], token=lambda: "bad token", trusted_hosts=("catalogue.test",)).request(
            ROOT
        )


@pytest.mark.parametrize("kind", ["Catalog", "Collection", "Feature", "FeatureCollection"])
def test_local_stac_documents(tmp_path, kind):
    path = tmp_path / "stac.json"
    document = {
        "type": kind,
        "stac_version": "1.1.0",
        "features": [],
        "links": [],
        "vendor:anything": {"nested": [1]},
    }
    path.write_text(json.dumps(document))
    assert read_document(path) == document
    with pytest.raises(ValueError, match="bound"):
        read_document(path, max_bytes=2)
    with pytest.raises(ValueError, match="bound"):
        read_document(path, max_bytes=0)


@pytest.mark.parametrize(
    "document",
    [
        [],
        {},
        {"type": "Catalog"},
        {"type": "FeatureCollection"},
        {"type": "Catalog", "links": "invalid"},
    ],
)
def test_invalid_local_document(tmp_path, document):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        read_document(path)


@pytest.mark.parametrize(
    "base,href,expected",
    [
        (
            "s3://example-bucket/catalog/item.json",
            "./bands/B01.tif",
            "s3://example-bucket/catalog/bands/B01.tif",
        ),
        ("s3://bucket/catalog/item.json", "../B01.tif", "s3://bucket/B01.tif"),
        ("s3://bucket/catalog/item.json", "/B01.tif", "s3://bucket/B01.tif"),
        ("gs://bucket/catalog/item.json", "//other/B01.tif", "gs://other/B01.tif"),
        ("s3://bucket/item.json?old=1", "?version=2#band", "s3://bucket/item.json?version=2#band"),
        ("s3://bucket/item.json?old=1", "#band", "s3://bucket/item.json?old=1#band"),
        ("s3://bucket/item.json", "https://other/B01.tif", "https://other/B01.tif"),
        ("https://catalog.test/item.json", "s3://bucket/B01.tif", "s3://bucket/B01.tif"),
        (
            "https://catalog.test/items/item.json",
            "../B%2001.tif",
            "https://catalog.test/B%2001.tif",
        ),
        ("file:///catalog/item.json", "./bands/B01.tif", "file:///catalog/bands/B01.tif"),
        ("/catalog/item.json", "./bands/B01.tif", "/catalog/bands/B01.tif"),
        ("catalog/item.json", "./bands/B01.tif", "catalog/bands/B01.tif"),
        ("urn:example:item", "urn:example:asset", "urn:example:asset"),
    ],
)
def test_asset_href_hierarchical_uri_resolution(base, href, expected):
    item = {"assets": {"band": {"href": href}}}
    assert asset_href(item, "band", document_url=base) == expected


@pytest.mark.parametrize("self_links", [[], [{"rel": "self", "href": " "}]])
def test_local_item_context_and_missing_online_base(tmp_path, self_links):
    full = _full_item("core-without-api-links") | {"links": self_links}
    calls = []
    page = EMPTY | {"features": [full]}
    online = next(
        StacClient(ROOT, session=session_for([landing(), page], calls)).items({}, max_pages=1)
    )
    assert online.document_url is None
    with pytest.raises(ValueError, match="Item document URL"):
        resolve_asset(online, "B01")
    assert (
        resolve_asset(online, "B01", document_url=ROOT + "item.json").href
        == ROOT + "data/relative.tif"
    )
    assert resolve_asset(online, "B02").href == "s3://assets.test/native.tif"
    path = tmp_path / "metadata" / "item.json"
    path.parent.mkdir()
    path.write_text(json.dumps(full))
    local = read_item(path)
    assert type(local.item) is type(online.item)
    assert resolve_asset(local, "B01").href == (path.parent / "data/relative.tif").as_uri()
    with pytest.raises(KeyError):
        resolve_asset(local, "B01", alternate="missing")
    with pytest.raises(ValueError, match="nonempty href"):
        asset_href({"assets": {"B01": {"href": " "}}}, "B01")


def test_relative_self_uses_current_page_and_empty_page_continues():
    calls = []
    first = EMPTY | {"links": [{"rel": "next", "href": "cursor/page2"}]}
    item = _full_item("relative-self") | {"links": [{"rel": "self", "href": "items/one.json"}]}
    second = EMPTY | {"features": [item]}
    with StacClient(ROOT, session=session_for([landing(), first, second], calls)) as client:
        result = next(client.items({}, max_pages=2))
    assert result.document_url == ROOT + "cursor/items/one.json"
    assert resolve_asset(result, "B01").href == ROOT + "cursor/items/data/relative.tif"


def test_cdse_search_downloads_only_the_selected_native_files(monkeypatch, tmp_path):
    band = "https://zipper.dataspace.copernicus.eu/odata/v1/Products(uuid)/Nodes(band.jp2)/$value"
    archive = "https://download.dataspace.copernicus.eu/odata/v1/Products(uuid)/$value"
    signed_band = band + "?signature=do-not-retain"
    native_band = b"native test band"
    native_archive = b"native test archive"
    item = _full_item("s2-l2a") | {
        "collection": "sentinel-2-l2a",
        "assets": {
            "B04_10m": {
                "type": "image/jp2",
                "href": "s3://eodata/band.jp2",
                "auth:refs": ["s3"],
                "alternate": {"https": {"href": signed_band, "auth:refs": ["oidc"]}},
            },
            "Product": {"type": "application/zip", "href": archive, "auth:refs": ["oidc"]},
        },
    }
    calls = []
    requests = []
    search = session_for([landing(), EMPTY | {"features": [item]}], calls)

    class Response(io.BytesIO):
        headers = {}

        def __init__(self, content: bytes, url: str) -> None:
            super().__init__(content)
            self.url = url

        def geturl(self):
            return self.url

    class Opener:
        def open(self, request, *, timeout):
            assert request.get_header("Authorization") == "Bearer do-not-retain-token"
            assert timeout == search.timeout_s
            requests.append(request.full_url)
            native = {signed_band: native_band, archive: native_archive}[request.full_url]
            return Response(native, request.full_url)

    monkeypatch.setattr(transfer, "build_opener", lambda handler: Opener())
    auth = CdseAuth("do-not-retain-token", expires_in=600)
    with auth, CdseClient(auth=auth, session=search) as client:
        found = next(client.stac.items({"collections": ["sentinel-2-l2a"]}, max_pages=1))
        selection = resolve_asset(found, "B04_10m", alternate="https")
        assert "signature" not in repr(selection)
        for unsupported in (
            resolve_asset(found, "B04_10m"),
            replace(selection, href="https://zipper.dataspace.copernicus.eu.example/band.jp2"),
            replace(selection, href="https://user@zipper.dataspace.copernicus.eu/band.jp2"),
            replace(selection, href="https://zipper.dataspace.copernicus.eu:444/band.jp2"),
        ):
            with pytest.raises(ValueError, match="trusted CDSE download"):
                client.download_asset(unsupported, tmp_path / "unsupported", max_bytes=100)
        assert not requests
        band_file = client.download_asset(selection, tmp_path / "band.jp2", max_bytes=100)
        archive_file = client.download_asset(
            resolve_asset(found, "Product"), tmp_path / "archive.zip", max_bytes=200
        )
        assert requests == [signed_band, archive]
        assert len(calls) == 2 and all(r.get_header("Authorization") is None for r in calls)
        with pytest.raises(ValueError, match="byte bound"):
            client.download_asset(selection, tmp_path / "oversize", max_bytes=1)
        with pytest.raises(ValueError, match="checksum mismatch"):
            client.download_asset(
                selection, tmp_path / "bad-digest", max_bytes=100, expected_sha256="0" * 64
            )
        with pytest.raises(FileExistsError):
            client.download_asset(selection, band_file, max_bytes=100)
        assert requests == [signed_band, archive, signed_band, signed_band]

    assert set(tmp_path.iterdir()) == {tmp_path / "archive.zip", tmp_path / "band.jp2"}
    assert band_file.read_bytes() == native_band
    assert archive_file.read_bytes() == native_archive


def test_cdse_asset_requires_an_open_authenticated_client(tmp_path):
    from orsia_data.acquisition.stac import ResolvedAsset

    access = ResolvedAsset(
        None, "item", "asset", None, "https://download.dataspace.copernicus.eu/a"
    )
    destination = tmp_path / "file"
    with CdseClient() as client, pytest.raises(ValueError, match="explicit authentication"):
        client.download_asset(access, destination, max_bytes=10)
    with pytest.raises(RuntimeError, match="closed"):
        client.download_asset(access, destination, max_bytes=10)
    assert not destination.exists()
