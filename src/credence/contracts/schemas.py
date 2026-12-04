"""Row-level schemas for input data and valuation output.

Conventions, applied everywhere in the codebase:

* Rates and yields are decimal fractions (8.5% is ``0.085``), never percent.
* Spreads are reported in basis points (1 bp = 0.01%) at the output boundary only.
* Prices are quoted per 100 of face value (a "clean" price excludes accrued interest).
* Dates are calendar dates with no time zone (market convention).
"""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from credence.contracts.enums import DayCount, Frequency, Rating

_STRICT = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

# Sanity bounds. Values outside these ranges are data errors, not market states.
MAX_COUPON = 0.50
MIN_YIELD, MAX_YIELD = -0.05, 1.00
MAX_TENOR_YEARS = 100.0


class Bond(BaseModel):
    """Static term sheet of a fixed-coupon bond."""

    model_config = _STRICT

    bond_id: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    sector: str = Field(min_length=1)
    rating: Rating
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, le=MAX_COUPON)
    frequency: Frequency = Frequency.ANNUAL
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    face_value: float = Field(default=100.0, gt=0.0)
    issue_size_cr: float = Field(gt=0.0, description="Amount issued, in ₹ crore")
    secured: bool = True

    @model_validator(mode="after")
    def _dates_ordered(self) -> Self:
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date {self.maturity_date} must be after issue_date {self.issue_date}"
            )
        if (self.maturity_date - self.issue_date).days > MAX_TENOR_YEARS * 366:
            raise ValueError(f"tenor exceeds {MAX_TENOR_YEARS} years")
        return self


class Trade(BaseModel):
    """One observed secondary-market trade."""

    model_config = _STRICT

    bond_id: str = Field(min_length=1)
    trade_date: date
    clean_price: float = Field(gt=0.0, lt=1_000.0, description="Per 100 face value")
    notional_cr: float = Field(gt=0.0, description="Traded face amount, in ₹ crore")


class CurvePoint(BaseModel):
    """One government-security (G-sec) yield observation: the risk-free benchmark."""

    model_config = _STRICT

    obs_date: date
    tenor_years: float = Field(gt=0.0, le=MAX_TENOR_YEARS)
    yield_rate: float = Field(ge=MIN_YIELD, le=MAX_YIELD)


class Interval(BaseModel):
    """A prediction interval at a stated nominal confidence level."""

    model_config = _STRICT

    level: float = Field(gt=0.0, lt=1.0)
    lower: float
    upper: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError(f"interval lower {self.lower} > upper {self.upper}")
        return self

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def contains(self, x: float) -> bool:
        return self.lower <= x <= self.upper


class Valuation(BaseModel):
    """Engine output for one bond on one as-of date.

    Invariants enforced at construction, so an invalid valuation cannot exist:
      * every interval contains the point estimate;
      * intervals are nested: a higher confidence level gives a range at least as wide;
      * dirty price = clean price + accrued interest (to rounding tolerance).
    """

    model_config = _STRICT

    bond_id: str = Field(min_length=1)
    as_of: date
    clean_price: float = Field(gt=0.0)
    accrued_interest: float = Field(ge=0.0)
    dirty_price: float = Field(gt=0.0)
    spread_bps: float
    price_intervals: tuple[Interval, ...] = Field(min_length=1)
    abstained: bool = False
    """True if the engine judged the bond out-of-distribution and widened to a fallback."""
    uncertainty_breakdown: dict[str, float] = Field(default_factory=dict)
    """Share of variance per source (e.g. curve / staleness / model). Sums to ~1."""

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        if abs(self.clean_price + self.accrued_interest - self.dirty_price) > 1e-6:
            raise ValueError("dirty_price must equal clean_price + accrued_interest")
        ivs = sorted(self.price_intervals, key=lambda iv: iv.level)
        if len({iv.level for iv in ivs}) != len(ivs):
            raise ValueError("duplicate interval levels")
        for iv in ivs:
            if not iv.contains(self.clean_price):
                raise ValueError(f"{iv.level:.0%} interval does not contain the point estimate")
        for inner, outer in pairwise(ivs):
            if outer.lower > inner.lower or outer.upper < inner.upper:
                raise ValueError(
                    f"{outer.level:.0%} interval must contain the {inner.level:.0%} interval"
                )
        if self.uncertainty_breakdown:
            if any(v < 0 for v in self.uncertainty_breakdown.values()):
                raise ValueError("uncertainty shares must be non-negative")
            if abs(sum(self.uncertainty_breakdown.values()) - 1.0) > 1e-6:
                raise ValueError("uncertainty shares must sum to 1")
        return self
