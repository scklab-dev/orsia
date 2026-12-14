"""Per-sample outcome codes for physical geolocation."""

from enum import IntEnum


class GeolocationStatus(IntEnum):
    """Interpret the int8 status of a ground location, projection or crossing."""

    OK = 0
    OUT_OF_FIELD = 1
    MISS = 2
    OCCLUDED = 3
    INDETERMINATE = 4
