"""Acquire native HITRAN line-query bytes for an explicit selection."""

import shutil
from math import isfinite
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

from orsia_data.acquisition.transfer import download_file


def download_hitran_lines(
    *,
    global_isotopologue_id: int,
    interval_cm1: tuple[float, float],
    edition: Literal["current"],
    directory: Path,
    timeout_s: float = 30.0,
    max_bytes: int = 128 * 1024 * 1024,
    expected_sha256: str | None = None,
) -> Path:
    """Retain native fixed-width HITRAN records for one explicit query.

    Use the fixed-width line endpoint used by HAPI's default fetch, without HAPI's
    generated header and line cache. An empty successful interval is retained.
    Request gzip transport encoding to avoid the invalid identity Content-Length
    observed for this endpoint. Retain the decoded native bytes verbatim.
    No receipt, line decoding or edition inference. Do not write concurrently into
    the new directory.

    Args:
        global_isotopologue_id: Provider's positive global ID, not its molecule-local index.
        interval_cm1: Inclusive line-centre limits in cm^-1, not wing coverage.
        edition: Explicit mutable service selection.
        directory: New directory for lines.data.
        timeout_s: Per-operation transport timeout in seconds.
        max_bytes: Maximum response size in bytes.
        expected_sha256: Optional lowercase SHA-256 to verify before publication.

    Returns:
        Path of the native lines.data payload.

    Raises:
        FileExistsError: The directory already exists.
        ValueError: Selection, transfer bounds or response integrity is invalid.
        OSError: Transport or local publication fails.
    """
    lower, upper = interval_cm1
    if (
        edition != "current"
        or type(global_isotopologue_id) is not int
        or global_isotopologue_id <= 0
        or not (isfinite(lower) and isfinite(upper) and 0 < lower < upper)
    ):
        raise ValueError(
            "positive global isotope ID, ordered interval and current edition required"
        )
    query = urlencode(dict(iso_ids_list=global_isotopologue_id, numin=lower, numax=upper))
    url = f"https://hitran.org/lbl/api?{query}"
    directory.mkdir(parents=True, exist_ok=False)
    try:
        return download_file(
            url,
            directory / "lines.data",
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            expected_sha256=expected_sha256,
            allow_empty=True,
            accept_gzip=True,
        )
    except BaseException:
        shutil.rmtree(directory)
        raise
