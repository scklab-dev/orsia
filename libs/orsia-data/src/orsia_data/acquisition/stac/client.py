"""Search a STAC API with PySTAC Client and Orsia's bounded HTTPS transport."""

from collections.abc import Iterator
from copy import deepcopy
from itertools import islice
from typing import Any
from urllib.parse import urljoin

from orsia_data.acquisition.http import JsonSession
from orsia_data.acquisition.stac.catalog import LocatedItem, validate_item


class StacClient:
    """Search advertised STAC endpoints with the optional `orsia-data[stac]` extra.

    Construction performs no I/O. The client owns its default session and borrows
    a supplied session. Requests do not follow redirects, retry, or fetch assets.
    The client is synchronous and is not thread-safe.
    """

    def __init__(self, url: str, *, session: JsonSession | None = None) -> None:
        """Bind a landing URL and an optional borrowed JSON session.

        Args:
            url: STAC landing page HTTPS URL.
            session: Borrowed JSON session, or None to create an owned one.
        """
        self.url = url
        self._owned = session is None
        self._session = session or JsonSession()
        self._closed = False

    def landing_page(self) -> dict[str, Any]:
        """Inspect the native landing page.

        Returns:
            Native JSON mapping from the configured landing URL.
        Raises:
            RuntimeError: Client is closed.
        """
        self._check_open()
        return self._session.request(self.url)

    def search(self, parameters: dict[str, Any], *, method: str = "GET") -> dict[str, Any]:
        """Return just the first native page using the arguments and errors of `pages`.

        Args:
            parameters: Initial STAC parameters, including extensions.
            method: Advertised GET or POST search method.
        Returns:
            First native ItemCollection page, including extensions and links.
        """
        return next(self.pages(parameters, method=method, max_pages=1))

    def pages(
        self, parameters: dict[str, Any], *, method: str = "GET", max_pages: int
    ) -> Iterator[dict[str, Any]]:
        """Yield native ItemCollection pages, preserving projections and empty pages.

        No page is prefetched. POST continuation links can merge or replace the
        initial body. A repeated request fails instead of looping. The page cap
        excludes the single landing request; it does not imply completeness.

        Args:
            parameters: Initial STAC search parameters, including extensions.
            method: Advertised GET or POST search method.
            max_pages: Positive maximum number of ItemCollection requests.
        Yields:
            Native page dictionaries in response order.
        Raises:
            ValueError: Invalid parameters, STAC links/page, or repeated request.
            RuntimeError: Client was closed before a request.
            ModuleNotFoundError: Install `orsia-data[stac]` to search.
        """
        for page, _ in self._pages(parameters, method, max_pages):
            yield page

    def items(
        self, parameters: dict[str, Any], *, method: str = "GET", max_pages: int
    ) -> Iterator[LocatedItem]:
        """Validate complete Items as you iterate, with the bounds of `pages`.

        Use `pages` for projected results. A unique Item self link supplies the
        document URI; the search page URL alone never supplies an asset base.
        Validation does not fetch assets, Item documents or extension schemas.

        Args:
            parameters: Initial STAC search parameters passed to `pages`.
            method: Advertised GET or POST search method.
            max_pages: Positive maximum number of ItemCollection requests.
        Yields:
            A Core `stac_pydantic.Item` and its optional document URI, as a `LocatedItem`.
        Raises:
            ValueError: A page or Item is invalid.
            RuntimeError: Client was closed before a request.
            ModuleNotFoundError: Install `orsia-data[stac]` to search and validate Items.
        """
        for page, url in self._pages(parameters, method, max_pages):
            for feature in page["features"]:
                item = validate_item(feature)
                self_links = [link.href for link in item.links.root if link.rel == "self"]
                document_url = (
                    urljoin(url, self_links[0])
                    if len(self_links) == 1 and self_links[0].strip()
                    else None
                )
                yield LocatedItem(item, document_url)

    def close(self) -> None:
        """Invalidate future requests and close only an owned session."""
        if self._owned:
            self._session.close()
        self._closed = True

    def __enter__(self) -> StacClient:
        self._check_open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _pages(
        self, parameters: dict[str, Any], method: str, max_pages: int
    ) -> Iterator[tuple[dict[str, Any], str]]:
        # Keep the optional backend out of other acquisition and local JSON paths.
        try:
            from orsia_data.acquisition.stac.transport import BoundedStacIO
        except ModuleNotFoundError as exc:
            if exc.name != "pystac_client":
                raise
            raise ModuleNotFoundError(
                "STAC search requires orsia-data[stac]", name=exc.name
            ) from exc
        if max_pages < 1 or method not in ("GET", "POST"):
            raise ValueError("positive page bound and GET/POST method required")
        if "bbox" in parameters and "intersects" in parameters:
            raise ValueError("bbox and intersects are mutually exclusive")
        parameters = deepcopy(parameters)
        endpoint = _search_endpoint(self.landing_page(), self.url, method)
        io = BoundedStacIO(self._session, self._check_open)
        for _ in islice(io.get_pages(endpoint, method=method, parameters=parameters), max_pages):
            yield io.page, io.response_url

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("STAC client is closed")


def _search_endpoint(landing: dict[str, Any], url: str, method: str) -> str:
    links = landing.get("links", [])
    if not isinstance(links, list) or any(not isinstance(link, dict) for link in links):
        raise ValueError("STAC links must be a list of objects")
    search = [
        link.get("href")
        for link in links
        if link.get("rel") == "search"
        and link.get("method", "GET") == method
        and link.get("type", "application/geo+json") == "application/geo+json"
    ]
    if len(search) != 1:
        raise ValueError("landing page must advertise one search link for this method")
    href = search[0]
    if not isinstance(href, str) or not href.strip():
        raise ValueError("STAC link requires a nonempty href string")
    return urljoin(url, href)
