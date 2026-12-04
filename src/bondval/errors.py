"""Typed error hierarchy.

Invariant: the engine never returns a price for invalid input. It raises one of
these instead, so callers can tell bad data apart from bugs.
"""


class BondValError(Exception):
    """Base class for all expected, domain-level failures."""


class ContractViolation(BondValError, ValueError):
    """Input data breaks the published data contract (schema or business rule)."""


class PricingError(BondValError):
    """The pricing engine cannot produce a valid number (e.g. yield solver failed)."""


class InsufficientEvidence(BondValError):
    """Not enough comparable or historical data to value the bond honestly."""
