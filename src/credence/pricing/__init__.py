"""Deterministic bond math: day counts, schedules, cash flows, accrued, price<->yield.

Two ways in:

* **Batch:** ``BondBook.from_bonds(bonds)`` once, then ``price_from_yield`` /
  ``yield_from_price`` on the whole book. This is the fast path the pipeline uses.
* **Single bond:** ``price_bond`` / ``bond_yield``. These are convenience wrappers
  over the same batch code, so both paths agree to floating-point rounding (~1e-14).
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

from credence.contracts.schemas import Bond
from credence.pricing.book import FACE, BondBook
from credence.pricing.engine import (
    PriceAnalytics,
    accrued_interest,
    price_from_yield,
    yield_from_price,
)
from credence.pricing.schedule import CouponSchedule, build_schedule


@lru_cache(maxsize=4_096)
def _single_book(bond: Bond) -> BondBook:
    return BondBook.from_bonds([bond])


def price_bond(bond: Bond, settle: date, ytm: float) -> PriceAnalytics:
    """Price one bond. Each field of the result is a length-1 array."""
    return price_from_yield(_single_book(bond), settle, ytm)


def bond_yield(bond: Bond, settle: date, clean_price: float) -> float:
    """Yield to maturity implied by one bond's clean price."""
    return float(yield_from_price(_single_book(bond), settle, clean_price)[0])


__all__ = [
    "FACE",
    "BondBook",
    "CouponSchedule",
    "PriceAnalytics",
    "accrued_interest",
    "bond_yield",
    "build_schedule",
    "price_bond",
    "price_from_yield",
    "yield_from_price",
]
