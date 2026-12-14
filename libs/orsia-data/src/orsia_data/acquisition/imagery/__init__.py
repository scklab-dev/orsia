"""Discover and transfer native imagery through CDSE and NASA Earthdata."""

from orsia_data.acquisition.imagery.cdse.auth import CdseAuth
from orsia_data.acquisition.imagery.cdse.client import CdseClient
from orsia_data.acquisition.imagery.cdse.odata import download_cdse, search_sentinel2_l2a
from orsia_data.acquisition.imagery.earthdata.auth import EarthdataAuth
from orsia_data.acquisition.imagery.earthdata.client import EarthdataClient
from orsia_data.acquisition.imagery.earthdata.cmr import (
    download_earthdata,
    earthdata_links,
    search_earthdata,
)

__all__ = [
    "CdseAuth",
    "CdseClient",
    "EarthdataAuth",
    "EarthdataClient",
    "download_cdse",
    "download_earthdata",
    "earthdata_links",
    "search_earthdata",
    "search_sentinel2_l2a",
]
