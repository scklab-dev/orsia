"""Distinguish unavailable quantities, ambiguous selections and inconsistent data."""


class MissingCapability(ValueError):
    """The source lacks a required quantity, metadata item or support."""


class AmbiguousSelection(ValueError):
    """Several candidates satisfy the selection rules."""


class InconsistentProduct(ValueError):
    """Product values or metadata violate the reader's contract."""
