"""Domain enumerations."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class Rating(StrEnum):
    """Long-term credit rating on the Indian agency scale (CRISIL/ICRA/CARE style).

    Ordered from safest to riskiest. ``notch`` gives a numeric rank, used for
    monotonicity constraints: a worse rating must never imply a tighter spread.
    """

    AAA = "AAA"
    AA_PLUS = "AA+"
    AA = "AA"
    AA_MINUS = "AA-"
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    BBB_PLUS = "BBB+"
    BBB = "BBB"
    BBB_MINUS = "BBB-"
    BB = "BB"
    B = "B"
    C = "C"
    D = "D"

    @property
    def notch(self) -> int:
        """0 for AAA, increasing by one per notch down the scale."""
        return _RATING_ORDER.index(self)

    @property
    def is_investment_grade(self) -> bool:
        return self.notch <= Rating.BBB_MINUS.notch


_RATING_ORDER: tuple[Rating, ...] = tuple(Rating)


class DayCount(StrEnum):
    """Day-count convention: how the fraction of a year between two dates is measured.

    It decides how much interest has accrued since the last coupon.
    """

    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"


class Frequency(IntEnum):
    """Coupon payments per year."""

    ANNUAL = 1
    SEMIANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class Scenario(StrEnum):
    """Synthetic market regime (see ``credence.market_sim.scenarios``)."""

    CALM = "calm"
    RATE_SHOCK = "rate_shock"
    """RBI-style policy surprise: G-sec curve +200 bp, credit spreads +25 bp."""
    CREDIT_EVENT = "credit_event"
    """IL&FS-style sector blow-up: NBFC/HFC spreads +200 bp, downgrades, trading dries up."""
    LIQUIDITY_DROUGHT = "liquidity_drought"
    """Market-wide: 75% fewer trades, noisier prints, higher liquidity premia."""
