"""Search and inspect STAC metadata, then select explicit asset accesses."""

from orsia_data.acquisition.stac.assets import (
    ResolvedAsset,
    asset_href,
    resolve_asset,
    select_assets,
)
from orsia_data.acquisition.stac.catalog import LocatedItem, read_document, read_item
from orsia_data.acquisition.stac.client import StacClient

__all__ = [
    "LocatedItem",
    "ResolvedAsset",
    "StacClient",
    "asset_href",
    "read_document",
    "read_item",
    "resolve_asset",
    "select_assets",
]
