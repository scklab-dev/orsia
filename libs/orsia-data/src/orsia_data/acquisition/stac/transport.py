"""Adapt PySTAC Client pagination to Orsia's JSON transport and native pages."""

import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from typing import Any
from urllib.parse import urldefrag, urlencode, urljoin, urlsplit

from pystac import Link
from pystac.link import HREF
from pystac_client.stac_api_io import StacApiIO

from orsia_data.acquisition.http import JsonSession


class BoundedStacIO(StacApiIO):
    """Use PySTAC Client's continuation traversal and POST merge logic."""

    def __init__(self, transport: JsonSession, check_open: Callable[[], None]) -> None:
        super().__init__(max_retries=None)
        self._transport = transport
        self._check_open = check_open
        self._seen: set[str] = set()
        self.response_url = ""
        self.page: dict[str, Any] = {}

    def read_json(self, source: HREF, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Fetch an ItemCollection for PySTAC Client's pagination.

        Args:
            source: Search URL or continuation link.
            *args: Positional options passed to the reader or request method.
            **kwargs: Keyword options passed to the reader or request method.
        Returns:
            A traversal view with lazy continuation links. The native JSON remains in `page`.
        Raises:
            ValueError: The response is not an ItemCollection or the request was repeated.
        """
        # The superclass interprets the Link method, headers and POST merge.
        # For a string, go directly to request to avoid any local file fallback.
        if isinstance(source, Link):
            super().read_text(source, *args, **kwargs)
        else:
            self.request(str(source), *args, **kwargs)
        if self.page.get("type") != "FeatureCollection" or not isinstance(
            self.page.get("features"), list
        ):
            raise ValueError("search must return an ItemCollection")
        # 0.9.x stops on empty features, even with a next link. Pass an internal
        # traversal view; the caller receives the original page, even if empty.
        return {"features": True, "links": _next_links(deepcopy(self.page.get("links", [])))}

    def request(
        self,
        href: str,
        method: str | None = None,
        headers: dict[str, str] | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> str:
        """Send the request through the bounded JSON session and retain its native page.

        Args:
            href: Request URL, resolved against the previous page URL when relative.
            method: HTTP method, defaulting to GET.
            headers: Additional request headers.
            parameters: GET query parameters or POST body.
        Returns:
            An empty string for the PySTAC Client I/O hook, since `page` holds decoded JSON.
        Raises:
            RuntimeError: The client is closed.
            ValueError: The same pagination request was already made.
        """
        self._check_open()
        method = method or "GET"
        url = urldefrag(urljoin(self.response_url, href)).url
        body = parameters if method == "POST" else None
        if method == "GET" and parameters:
            query = urlencode({key: _query_value(value) for key, value in parameters.items()})
            url += ("&" if urlsplit(url).query else "?") + query
        identity = json.dumps([url, method, body, headers or {}], sort_keys=True)
        if identity in self._seen:
            raise ValueError("repeated STAC pagination request")
        self._seen.add(identity)
        self.page = self._transport.request(url, method=method, body=body, headers=headers)
        self.response_url = url
        # read_json consumes the already decoded native document above.
        return ""


def _next_links(links: Any) -> Iterator[dict[str, Any]]:
    # Validate only when PySTAC Client advances past the current page; the
    # iteration cap therefore never requires a usable continuation.
    if not isinstance(links, list) or any(not isinstance(link, dict) for link in links):
        raise ValueError("STAC links must be a list of objects")
    following = [link for link in links if link.get("rel") == "next"]
    if not following:
        return
    if len(following) != 1:
        raise ValueError("ambiguous STAC next link")
    link = following[0]
    href = link.get("href")
    if not isinstance(href, str) or not href.strip():
        raise ValueError("STAC next link requires a nonempty href string")
    headers = link.get("headers", {})
    if not isinstance(headers, dict) or any(
        not isinstance(value, str) for value in headers.values()
    ):
        raise ValueError("STAC next link headers must map names to strings")
    method = link.get("method", "GET")
    if method not in ("GET", "POST"):
        raise ValueError("STAC next link method must be GET or POST")
    if not isinstance(link.get("merge", False), bool) or not isinstance(link.get("body", {}), dict):
        raise ValueError("STAC next link requires a boolean merge flag and an object body")
    if method == "GET" and ("body" in link or link.get("merge", False)):
        raise ValueError("STAC GET next link cannot supply a body or merge it")
    yield link


def _query_value(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return ",".join(map(str, value))
    if isinstance(value, (dict, bool)):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    return value
