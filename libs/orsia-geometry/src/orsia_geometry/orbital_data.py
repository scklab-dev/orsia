"""Manage process-wide data for dated frames and orbit integration."""

from typing import TYPE_CHECKING

from orsia_foundations.time import TimeInterval, validate_utc_epoch

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

__all__ = ["configure_orbital_data", "eop_coverage", "update_orbital_data"]


def configure_orbital_data(*, offline: bool, directory: Path | None = None) -> None:
    """Set the process download policy before the first use of auxiliary data.

    Args:
        offline: True to forbid downloads, False to allow them on first use.
        directory: Existing local data directory to search in addition to the
            system locations. Omit to keep the current search path. Changing
            the path does not replace a table already loaded in memory.
    Raises:
        RuntimeError: The directory cannot be configured. The download policy
            then remains unchanged.
    """
    from satkit import utils

    if directory is not None:
        try:
            utils.set_datadir(str(directory))
        except RuntimeError as exc:
            raise RuntimeError(f"cannot configure orbital data directory: {directory}") from exc
    utils.set_offline(offline)


def update_orbital_data() -> None:
    """Download missing auxiliary files and refresh the process-wide EOP table.

    Run separately from calculations. The update writes to the configured
    download directory and also checks the ephemeris and space weather files.

    Raises:
        RuntimeError: Downloads are disabled or the update failed.
    """
    from satkit import utils

    if utils.is_offline():
        raise RuntimeError("cannot update orbital data while offline")
    try:
        utils.update_datafiles()
    except Exception as exc:
        raise RuntimeError("cannot update orbital data") from exc


def eop_coverage(epoch: datetime, *, allow_predictions: bool) -> TimeInterval:
    """Read the time support of the active Earth orientation parameters (EOP).

    The first call can download the table unless offline mode is active.

    Args:
        epoch: UTC origin for the returned bounds.
        allow_predictions: True to include predicted rows, False to stop at
            the last observation. This choice applies only to this query.
    Returns:
        Closed interval in elapsed SI seconds from the epoch, including leap seconds.
    Raises:
        ValueError: The epoch is not UTC or the prediction choice is not boolean.
        RuntimeError: The table is absent or unreadable.
    """
    validate_utc_epoch(epoch)
    if not isinstance(allow_predictions, bool):
        raise ValueError("allow_predictions must be boolean")
    from satkit import frametransform, time

    try:
        origin = time.from_datetime(epoch)
        coverage = frametransform.eop_coverage()
    except Exception as exc:
        raise RuntimeError("cannot read Earth orientation (EOP) coverage") from exc
    if coverage is None:
        raise RuntimeError("no Earth orientation (EOP) table is available")
    first, observed, last = coverage
    stop = last if allow_predictions else observed
    return TimeInterval(epoch, (first - origin).seconds, (stop - origin).seconds)
