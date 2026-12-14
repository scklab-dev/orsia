"""Acquire the native AER MT_CKD water reference."""

from pathlib import Path
from typing import Literal

from orsia_data.acquisition.transfer import download_file


def download_mt_ckd_water_continuum(
    *,
    edition: Literal["4.3"],
    destination: Path,
    timeout_s: float = 30.0,
    max_bytes: int = 128 * 1024 * 1024,
    expected_sha256: str | None = None,
) -> Path:
    """Download the native AER water ABSCO reference, without parsing it.

    Only explicit edition ``"4.3"`` is supported, from the official
    ``AER-RC/MT_CKD_H2O`` release tag, never a mutable 'current' branch.
    Return the caller's destination; no temperature envelope is needed to obtain
    the file. Bounds, optional digest, atomic no-clobber publication and failure
    cleanup follow ``download_file``. Network/HTTP errors propagate. Download
    success is not format or scientific qualification. Retain AER's embedded
    copyright/licence; no archive extraction, implicit cache or conversion.

    Args:
        edition: Supported AER water-reference release, currently "4.3".
        destination: New path for the native classic-NetCDF reference file.
        timeout_s: Network-operation timeout in seconds.
        max_bytes: Maximum native file size in bytes.
        expected_sha256: Optional expected lowercase hexadecimal file digest.

    Returns:
        Destination after bounded atomic transfer and optional digest verification.

    Raises:
        ValueError: Edition or transfer bounds are invalid.
        FileExistsError: Destination already exists.
    """
    if edition != "4.3":
        raise ValueError("MT_CKD water acquisition supports only explicit edition 4.3")
    return download_file(
        f"https://raw.githubusercontent.com/AER-RC/MT_CKD_H2O/{edition}/data/absco-ref_wv-mt-ckd.nc",
        destination,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        expected_sha256=expected_sha256,
    )
