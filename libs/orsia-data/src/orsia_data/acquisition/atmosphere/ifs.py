"""Stage explicit pressure-level IFS Open Data requests using a borrowed ECMWF client."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from orsia_data.acquisition.transfer import publish_retrieval


def download_ifs(
    *,
    request: dict[str, object],
    retrieve: Callable[..., object],
    destination: Path,
    max_bytes: int,
    expected_sha256: str | None = None,
) -> Path:
    """Acquire an explicit IFS Open Data pressure-level selection into a new file.

    Configure the source and model on the borrowed ECMWF Open Data client. Supply
    date, time, forecast type, step in hours, parameters, ``levtype='pl'``, and
    ``levelist``. No fallback to the latest cycle or automatic archive lookup.
    The SDK owns deadlines and transfer behavior; the byte limit applies only
    to the completed file. Data checks no retrieved GRIB field until local decoding.

    Args:
        request: Native retrieval fields, without a target. Nested values are copied.
        retrieve: Borrowed SDK method accepting the request fields and target keyword.
        destination: New local path for the original GRIB bytes.
        max_bytes: Positive maximum completed file size in bytes.
        expected_sha256: Optional lowercase SHA-256 digest of the requested file.

    Returns:
        Published local destination once size and optional digest pass verification.

    Raises:
        ValueError: Required selection or transfer verification fails.
        FileExistsError: The destination already exists.
    """
    required = {"date", "time", "type", "step", "param", "levtype", "levelist"}
    if not required.issubset(request) or request["levtype"] != "pl" or "target" in request:
        raise ValueError("provide an explicit IFS pressure-level selection without a target")
    if any(request[key] is None for key in required):
        raise ValueError("IFS pressure-level selection fields must be specified")
    return publish_retrieval(
        lambda path: retrieve(**deepcopy(request), target=str(path)),
        destination,
        max_bytes,
        expected_sha256,
    )
