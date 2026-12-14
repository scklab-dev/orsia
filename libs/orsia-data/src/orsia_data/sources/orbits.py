"""Select SGP4 mean elements by catalogue identity and epoch window."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from orsia_data.errors import AmbiguousSelection, MissingCapability
from orsia_foundations.time import validate_utc_epoch
from orsia_geometry.orbit.elements import SGP4MeanElements


class OrbitalElementSource(Protocol):
    """Supply one set for an object and element epoch window."""

    def orbital_elements(
        self, norad_id: int, window_utc: tuple[datetime, datetime]
    ) -> SGP4MeanElements:
        """Select one set by NORAD identity and closed UTC epoch window."""
        ...


@dataclass(frozen=True)
class OrbitCatalogue:
    """Inspect validated SGP4 records, including every identity and available epoch.

    Attributes:
        records: Mean-element sets in native order.
    """

    records: tuple[SGP4MeanElements, ...]

    def orbital_elements(
        self, norad_id: int, window_utc: tuple[datetime, datetime]
    ) -> SGP4MeanElements:
        """Select a unique set without applying an epoch preference.

        Args:
            norad_id: Positive numeric catalogue identifier.
            window_utc: Inclusive start and end UTC datetimes, possibly equal.

        Returns:
            The unique set of TEME/UTC SGP4 mean elements. The application
            determines the interval over which propagation is valid.

        Raises:
            ValueError: Invalid identifier or window.
            MissingCapability: No matching identity and epoch.
            AmbiguousSelection: More than one match, including repeated records.
        """
        start, stop = window_utc
        validate_utc_epoch(start)
        validate_utc_epoch(stop)
        if type(norad_id) is not int or not 0 < norad_id <= 2147483647 or stop < start:
            raise ValueError("invalid NORAD identity or UTC window")
        selected = [
            record
            for record in self.records
            if record.norad_id == norad_id and start <= record.epoch <= stop
        ]
        if not selected:
            raise MissingCapability(f"no elements for {norad_id} in the requested epoch window")
        if len(selected) != 1:
            raise AmbiguousSelection(f"{len(selected)} sets for {norad_id} in the epoch window")
        return selected[0]
