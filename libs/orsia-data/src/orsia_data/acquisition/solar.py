"""Acquire native LISIRD solar irradiance CSVs without interpreting columns."""

from pathlib import Path
from typing import Literal

from orsia_data.acquisition.transfer import download_file

__all__ = ["download_lisird_solar_irradiance"]


def download_lisird_solar_irradiance(
    *,
    product: Literal["tsis1_hsrs", "tsis1_hsrs_p025nm"],
    edition: Literal["current"],
    destination: Path,
    timeout_s: float = 30.0,
    max_bytes: int = 128 * 1024 * 1024,
    expected_sha256: str | None = None,
) -> Path:
    """Retain the requested HSRS product as native CSV bytes.

    Args:
        product: Explicit native HSRS product identifier.
        edition: Explicit mutable service selection, not a pinned release.
        destination: New path for the response body.
        timeout_s: Per-operation transport timeout in seconds.
        max_bytes: Maximum accepted response size in bytes.
        expected_sha256: Optional lowercase SHA-256 to verify before publication.

    Returns:
        The destination path after bounded transfer, without checking the CSV schema.

    Raises:
        FileExistsError: Destination already exists.
        ValueError: Selection, transfer bounds or response integrity is invalid.
    """
    if product not in ("tsis1_hsrs", "tsis1_hsrs_p025nm"):
        raise ValueError("unsupported LISIRD solar product")
    if edition != "current":
        raise ValueError("LISIRD adapter supports only the explicit current service")
    return download_file(
        f"https://lasp.colorado.edu/lisird/latis/dap/{product}.csv",
        destination,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        expected_sha256=expected_sha256,
    )
