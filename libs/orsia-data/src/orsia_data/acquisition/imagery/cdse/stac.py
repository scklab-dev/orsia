"""Public CDSE STAC search and native asset transfer."""

from pathlib import Path
from urllib.parse import urlsplit

from orsia_data.acquisition.http import JsonSession
from orsia_data.acquisition.imagery.cdse.auth import DOWNLOAD_HOSTS, CdseAuth
from orsia_data.acquisition.stac import ResolvedAsset, StacClient
from orsia_data.acquisition.transfer import download_bearer_file

STAC_URL = "https://stac.dataspace.copernicus.eu/v1/"


def stac_client(*, session: JsonSession | None = None) -> StacClient:
    """Create a CDSE catalogue client for explicit STAC searches.

    Args:
        session: Optional borrowed JSON session; the client owns a new session
            when this is omitted.

    Returns:
        STAC client configured for the public CDSE catalogue endpoint.
    """
    return StacClient(STAC_URL, session=session)


def acquire_asset(
    access: ResolvedAsset,
    destination: Path,
    *,
    auth: CdseAuth,
    timeout_s: float,
    max_bytes: int,
    expected_sha256: str | None,
) -> Path:
    """Stage and publish the selected native CDSE asset.

    Args:
        access: One resolved CDSE HTTPS access and its source identifiers.
        destination: New local path for the native bytes.
        auth: Borrowed CDSE token handle for the transfer.
        timeout_s: Per-operation timeout in seconds.
        max_bytes: Maximum transfer size in bytes.
        expected_sha256: Optional lowercase digest of expected native bytes.
    Returns:
        Destination path after the native file is published.
    Raises:
        FileExistsError: The destination already exists.
        OSError: Local staging or publication failed, or the transfer failed.
        ValueError: Access or transfer violates the CDSE policy.
    """
    parsed = urlsplit(access.href)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in DOWNLOAD_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
    ):
        raise ValueError("asset access must use a trusted CDSE download HTTPS endpoint")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    return download_bearer_file(
        access.href,
        destination,
        access_token=auth.get_token(),
        trusted_hosts=DOWNLOAD_HOSTS,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        expected_sha256=expected_sha256,
    )
