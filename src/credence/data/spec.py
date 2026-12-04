"""The published input format: which files and columns a dataset must provide.

This table is the single source of truth for loading, validation, the CSV templates
written by ``credence template`` and the column guide.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    required: bool
    description: str
    example: str
    is_rate: bool = False
    """True if the value is a rate: these are converted when ``rates_in_percent`` is set."""
    is_date: bool = False


@dataclass(frozen=True, slots=True)
class TableSpec:
    name: str
    description: str
    columns: tuple[Column, ...]

    @property
    def required(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.required)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)


BONDS = TableSpec(
    name="bonds",
    description="Security master: one row per bond (term sheet).",
    columns=(
        Column("bond_id", True, "Unique bond identifier, e.g. ISIN", "INE001A07AB1"),
        Column("issuer_id", True, "Issuer identifier", "ISS0001"),
        Column("sector", True, "Issuer sector", "NBFC"),
        Column("rating", True, "Credit rating, Indian scale AAA … D", "AA+"),
        Column("issue_date", True, "Issue / allotment date", "2023-03-15", is_date=True),
        Column("maturity_date", True, "Final redemption date", "2028-03-15", is_date=True),
        Column("coupon_rate", True, "Annual coupon rate", "0.0825", is_rate=True),
        Column("frequency", False, "Coupons per year: 1, 2, 4 or 12 (default 1)", "1"),
        Column(
            "day_count",
            False,
            "ACT/ACT-ICMA (default, SEBI Actual/Actual), ACT/365F, ACT/360, 30/360",
            "ACT/ACT-ICMA",
        ),
        Column("face_value", False, "Face value per unit (default 100)", "100"),
        Column("issue_size_cr", True, "Amount issued, ₹ crore", "500"),
        Column("secured", False, "true/false (default true)", "true"),
    ),
)

TRADES = TableSpec(
    name="trades",
    description="Secondary-market trades: one row per reported trade.",
    columns=(
        Column("bond_id", True, "Must match a bond_id in bonds", "INE001A07AB1"),
        Column("trade_date", True, "Trade date", "2026-11-20", is_date=True),
        Column("clean_price", True, "Clean price per 100 face value", "99.8450"),
        Column("notional_cr", True, "Traded face amount, ₹ crore", "10"),
    ),
)

CURVE = TableSpec(
    name="gsec_curve",
    description="Government-security (G-sec) benchmark yields: one row per date and tenor.",
    columns=(
        Column("obs_date", True, "Observation date", "2026-11-20", is_date=True),
        Column("tenor_years", True, "Residual maturity in years", "5"),
        Column("yield_rate", True, "G-sec yield to maturity", "0.0682", is_rate=True),
    ),
)

TABLES: tuple[TableSpec, ...] = (BONDS, TRADES, CURVE)
