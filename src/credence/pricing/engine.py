"""Vectorized bond pricing: yield → price, price → yield, duration and convexity.

Street convention, numerically identical to QuantLib ``BondFunctions`` with a
yield compounded at the coupon frequency:

    dirty = Σ CF_i · (1 + y/f)^(-f·t_i)

where ``t_i`` is the year fraction from settlement to cash flow ``i`` under the
bond's own day count, built step by step one coupon period at a time.

Two-stage design:

1. ``_Kernel`` precomputes everything that depends only on the **settlement date**:
   which cash flows remain, their times ``t_i`` and the accrued interest.
2. The yield-dependent hot loop, which the yield solver runs many times, is then
   just one ``power`` and one weighted sum over the matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from credence.errors import PricingError
from credence.pricing.book import FACE, BondBook
from credence.pricing.daycount import year_fraction

FloatArray = NDArray[np.float64]

#: Bracket for the yield solver. Outside this range a price is treated as a data error.
YIELD_LOWER, YIELD_UPPER = -0.5, 2.0
PRICE_TOLERANCE = 1e-11
"""Solver stops when the repriced dirty price is within this of the target (per 100)."""
MAX_ITERATIONS = 100

SettleInput = date | np.datetime64 | NDArray[np.datetime64]


@dataclass(frozen=True, slots=True)
class PriceAnalytics:
    """Per-bond results; every array has shape ``(n_bonds,)``. Prices per 100 face."""

    clean: FloatArray
    dirty: FloatArray
    accrued: FloatArray
    modified_duration: FloatArray
    """-(1/P)·dP/dy: % price change per unit change in yield."""
    convexity: FloatArray
    """(1/P)·d²P/dy²: the curvature of the price/yield relationship."""


def _as_settle_array(book: BondBook, settle: SettleInput) -> NDArray[np.datetime64]:
    s = np.asarray(settle, dtype="datetime64[D]")
    if s.ndim == 0:
        s = np.full(book.size, s, dtype="datetime64[D]")
    if s.shape != (book.size,):
        raise ValueError(f"settle must be a scalar or have shape ({book.size},), got {s.shape}")
    return s


def _check_finite(name: str, arr: FloatArray, book: BondBook) -> None:
    bad = ~np.isfinite(arr)
    if bad.any():
        ids = [book.bond_ids[i] for i in np.flatnonzero(bad)[:5]]
        raise PricingError(f"non-finite {name} for bonds {ids}")


@dataclass(frozen=True, slots=True)
class _Kernel:
    """Settlement-dependent state, reused across every yield evaluation."""

    f: FloatArray  # (n,) compounding frequency
    t: FloatArray  # (n, k) time to each cash flow, in years
    amount: FloatArray  # (n, k) remaining coupon amounts (0 if paid or padding)
    t_maturity: FloatArray  # (n,) time to the redemption payment
    accrued: FloatArray  # (n,)

    @classmethod
    def build(cls, book: BondBook, settle: SettleInput) -> _Kernel:
        s = _as_settle_array(book, settle)
        early = s < book.issue
        late = s >= book.maturity
        if early.any() or late.any():
            ids = [book.bond_ids[i] for i in np.flatnonzero(early | late)[:5]]
            raise PricingError(f"settlement must be in [issue, maturity) for bonds {ids}")

        s2 = s[:, None]
        # A coupon paid ON the settlement date belongs to the seller: strictly after.
        alive = book.valid & (book.accrual_end > s2)
        in_period = alive & (book.accrual_start <= s2)
        conv, freq = book.convention[:, None], book.frequency[:, None]
        s_full = np.broadcast_to(s2, book.accrual_start.shape)
        accrued_yf = np.where(
            in_period,
            year_fraction(book.accrual_start, s_full, book.ref_start, book.ref_end, conv, freq),
            0.0,
        )
        # Time step to each remaining coupon. For the current period it is
        # "full period - already accrued" (QuantLib's stepwise convention).
        # For later periods it is the full period.
        step = np.where(alive, book.coupon_yf - accrued_yf, 0.0)
        t = np.cumsum(step, axis=1)
        last = book.valid.sum(axis=1) - 1
        rows = np.arange(book.size)
        return cls(
            f=book.frequency.astype(np.float64),
            t=t,
            amount=np.where(alive, book.coupon_amount, 0.0),
            t_maturity=t[rows, last],
            accrued=FACE * book.coupon_rate * accrued_yf.sum(axis=1),
        )

    def _base(self, y: FloatArray) -> FloatArray:
        base = 1.0 + y / self.f
        if (base <= 0).any():
            raise PricingError("yield must exceed -frequency (1 + y/f must be positive)")
        return base

    def dirty(self, y: FloatArray) -> FloatArray:
        base = self._base(y)
        df = base[:, None] ** (-self.f[:, None] * self.t)
        df_red = base ** (-self.f * self.t_maturity)
        return (self.amount * df).sum(axis=1) + FACE * df_red

    def dirty_and_derivatives(self, y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Dirty price with its first and second derivatives in yield, all analytic."""
        base = self._base(y)
        f2 = self.f[:, None]
        df = base[:, None] ** (-f2 * self.t)
        df_red = base ** (-self.f * self.t_maturity)
        cf_df = self.amount * df
        red_df = FACE * df_red
        p = cf_df.sum(axis=1) + red_df
        dp = -((cf_df * self.t).sum(axis=1) + red_df * self.t_maturity) / base
        d2p = (
            (cf_df * self.t * (self.t + 1.0 / f2)).sum(axis=1)
            + red_df * self.t_maturity * (self.t_maturity + 1.0 / self.f)
        ) / base**2
        return p, dp, d2p


def _as_float_array(book: BondBook, name: str, x: float | FloatArray) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(book.size, float(arr))
    if arr.shape != (book.size,):
        raise ValueError(f"{name} must be a scalar or have shape ({book.size},), got {arr.shape}")
    _check_finite(name, arr, book)
    return arr


def price_from_yield(
    book: BondBook, settle: SettleInput, ytm: float | FloatArray
) -> PriceAnalytics:
    """Price every bond in the book at the given yield(s) to maturity."""
    y = _as_float_array(book, "ytm", ytm)
    k = _Kernel.build(book, settle)
    dirty, dp, d2p = k.dirty_and_derivatives(y)
    return PriceAnalytics(
        clean=dirty - k.accrued,
        dirty=dirty,
        accrued=k.accrued,
        modified_duration=-dp / dirty,
        convexity=d2p / dirty,
    )


def accrued_interest(book: BondBook, settle: SettleInput) -> FloatArray:
    return _Kernel.build(book, settle).accrued


def yield_from_price(
    book: BondBook,
    settle: SettleInput,
    clean_price: float | FloatArray,
    *,
    strict: bool = True,
) -> FloatArray:
    """Solve for the yield that reproduces each clean price.

    Safeguarded Newton's method, run on all bonds at once. Price falls strictly
    as yield rises (all cash flows are positive), so the root is unique. The method
    keeps a bracket [lo, hi] around it, and any Newton step that would leave the
    bracket is replaced by bisection. That guarantees convergence while keeping
    Newton's fast convergence near the root.

    With ``strict=False``, prices implying a yield outside the solver bracket give
    ``NaN`` for that row instead of failing the whole batch. The caller can then
    quarantine those rows (one bad trade must not block 20,000 good ones).
    """
    clean = _as_float_array(book, "clean_price", clean_price)
    if (clean <= 0).any():
        raise PricingError("clean price must be positive")
    k = _Kernel.build(book, settle)
    target = clean + k.accrued

    lo = np.full(book.size, YIELD_LOWER)
    hi = np.full(book.size, YIELD_UPPER)
    out_of_range = (target > k.dirty(lo)) | (target < k.dirty(hi))
    if out_of_range.any():
        if strict:
            ids = [book.bond_ids[i] for i in np.flatnonzero(out_of_range)[:5]]
            raise PricingError(
                f"price implies a yield outside [{YIELD_LOWER:.0%}, {YIELD_UPPER:.0%}] for {ids}"
            )
        # Swap in a solvable dummy target so the batch converges; reported as NaN below.
        target = np.where(out_of_range, k.dirty(np.full(book.size, 0.05)), target)

    y = np.clip(book.coupon_rate.copy(), lo, hi)  # coupon rate: a good first guess
    for _ in range(MAX_ITERATIONS):
        p, dp, _ = k.dirty_and_derivatives(y)
        err = p - target
        if (np.abs(err) <= PRICE_TOLERANCE).all():
            return np.where(out_of_range, np.nan, y)
        # Price falls as yield rises: if p > target the root lies above y.
        lo = np.where(err > 0, y, lo)
        hi = np.where(err < 0, y, hi)
        newton = y - err / dp
        inside = (newton > lo) & (newton < hi)
        y_next = np.where(inside, newton, 0.5 * (lo + hi))
        y = np.where(np.abs(err) <= PRICE_TOLERANCE, y, y_next)
    raise PricingError(f"yield solver did not converge in {MAX_ITERATIONS} iterations")
