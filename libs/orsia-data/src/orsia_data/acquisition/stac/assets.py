"""Select STAC asset metadata and resolve an explicit access without I/O."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload
from urllib.parse import urljoin, urlsplit, urlunsplit

from orsia_data.acquisition.stac.catalog import LocatedItem

if TYPE_CHECKING:
    from stac_pydantic import Item
    from stac_pydantic.shared import Asset


@dataclass(frozen=True, slots=True)
class ResolvedAsset:
    """One access to one asset, with its source identifiers but no transfer policy.

    Attributes:
        collection: STAC Collection ID, if declared.
        item_id: STAC Item ID.
        key: Asset key in the Item.
        alternate: Named alternate, or None for the primary href.
        href: Resolved URI; may contain sensitive data. Not included in repr.
    """

    collection: str | None
    item_id: str
    key: str
    alternate: str | None
    href: str = field(repr=False)


@overload
def select_assets(
    item: Item | LocatedItem, *, role: str | None = None, media_type: str | None = None
) -> dict[str, Asset]: ...


@overload
def select_assets(
    item: dict[str, Any], *, role: str | None = None, media_type: str | None = None
) -> dict[str, Any]: ...


def select_assets(
    item: Item | LocatedItem | dict[str, Any],
    *,
    role: str | None = None,
    media_type: str | None = None,
) -> dict[str, Any]:
    """Return owned copies of every matching asset, without ranking or inference.

    Args:
        item: Core Item, a located Core Item, or a native Item dictionary.
        role: Optional exact value required in the asset roles.
        media_type: Optional exact asset media type.
    Returns:
        A dictionary keyed by asset ID, with Core `Asset` objects for typed Items
        or native dictionaries for native input. Extensions remain available.
    """
    if isinstance(item, dict):
        return {
            key: deepcopy(asset)
            for key, asset in item.get("assets", {}).items()
            if (role is None or role in (asset.get("roles") or ()))
            and (media_type is None or asset.get("type") == media_type)
        }
    core = item.item if isinstance(item, LocatedItem) else item
    return {
        key: asset.model_copy(deep=True)
        for key, asset in core.assets.items()
        if (role is None or role in (asset.roles or ()))
        and (media_type is None or asset.type == media_type)
    }


def asset_href(
    item: Item | LocatedItem | dict[str, Any],
    key: str,
    *,
    alternate: str | None = None,
    document_url: str | None = None,
) -> str:
    """Resolve one access without following links or applying a credential policy.

    Args:
        item: Core Item, a located Core Item, or a native Item dictionary.
        key: Asset key in the Item.
        alternate: Name in the asset's `alternate` extension, or None for primary.
        document_url: Explicit Item base, overriding any `LocatedItem` context.
            Required for a relative href when no context is available.
    Returns:
        Resolved URI or local path. Absolute URIs retain their scheme.
    Raises:
        KeyError: The asset, named alternate, or href is absent.
        ValueError: Access metadata is malformed or a relative href has no base.
    """
    if isinstance(item, LocatedItem):
        if document_url is None:
            document_url = item.document_url
        item = item.item
    if isinstance(item, dict):
        asset = item["assets"][key]
        if alternate is None:
            href = asset["href"]
        else:
            href = _alternate_href(asset, alternate)
    else:
        asset = item.assets[key]
        href = (
            asset.href if alternate is None else _alternate_href(asset.model_extra or {}, alternate)
        )
    if not isinstance(href, str) or not href.strip():
        raise ValueError("asset access requires a nonempty href string")
    if urlsplit(href).scheme:
        return href
    if not document_url:
        raise ValueError("relative asset href requires the Item document URL")
    base = urlsplit(document_url)
    if base.scheme and base.netloc:
        # urllib joins a fixed scheme allowlist. Reuse its hierarchical rules.
        joined = urlsplit(urljoin(urlunsplit(base._replace(scheme="https")), href))
        return urlunsplit(joined._replace(scheme=base.scheme))
    return urljoin(document_url, href)


def resolve_asset(
    item: LocatedItem,
    key: str,
    *,
    alternate: str | None = None,
    document_url: str | None = None,
) -> ResolvedAsset:
    """Bind a chosen access URI to the Item and asset identifiers for acquisition.

    Args:
        item: Complete Item with its source context from search or local reading.
        key: Asset key in the Item.
        alternate: Named alternate, or None to use the primary href.
        document_url: Optional explicit Item base, as in `asset_href`.
    Returns:
        Selected access. No alternative or archive is chosen on failure.
    Raises:
        KeyError: The asset or access is absent.
        ValueError: The access is invalid or its relative base is unavailable.
    """
    href = asset_href(item, key, alternate=alternate, document_url=document_url)
    return ResolvedAsset(item.item.collection, item.item.id, key, alternate, href)


def _alternate_href(asset: dict[str, Any], name: str) -> Any:
    alternatives = asset["alternate"]
    if not isinstance(alternatives, dict) or not isinstance(selected := alternatives[name], dict):
        raise ValueError("STAC alternate accesses must be objects")
    return selected["href"]
