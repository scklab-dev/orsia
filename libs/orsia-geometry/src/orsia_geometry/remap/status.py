"""Outcome codes for spatial remapping."""

from enum import IntEnum


class RemapStatus(IntEnum):
    """Identify the outcome at one remapping target. Raster arrays use these int8 codes."""

    OK = 0
    NO_COVERAGE = 1
    INVALID_SAMPLE = 2
    ZERO_WEIGHT = 3
    OUT_OF_FIELD = 4
    AMBIGUOUS = 5
    INDETERMINATE = 6
