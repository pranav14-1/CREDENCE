"""Coupon schedule generation: the dates on which a bond pays interest.

Market convention (and QuantLib's ``DateGeneration.Backward``): dates are counted
**backward from maturity** in steps of ``12 / frequency`` months. If the issue date
doesn't fall on one of those dates, the first period is a **short stub**.

Simplifications, documented in the README: dates are unadjusted (no holiday
calendar), and there are no ex-coupon or record-date effects.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from credence.contracts.enums import Frequency


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Shift ``d`` by a number of months, clamping to the last valid day.

    With ``end_of_month=True`` the result is always the last day of its month, so a
    bond maturing on 31 Aug pays on 28/29 Feb and 31 Aug, not 28 Feb and 28 Aug.
    """
    year, month0 = divmod(d.year * 12 + (d.month - 1) + months, 12)
    month = month0 + 1
    last = calendar.monthrange(year, month)[1]
    return date(year, month, last if end_of_month else min(d.day, last))


@dataclass(frozen=True, slots=True)
class CouponSchedule:
    """Coupon periods of one bond, in date order. All tuples have the same length.

    ``accrual_end[i]`` is also the payment date of coupon ``i``. The reference period
    ``[ref_start[i], ref_end[i]]`` is the regular period the coupon belongs to. It
    differs from the accrual period only for a short first stub.
    """

    accrual_start: tuple[date, ...]
    accrual_end: tuple[date, ...]
    ref_start: tuple[date, ...]
    ref_end: tuple[date, ...]

    def __len__(self) -> int:
        return len(self.accrual_end)


@lru_cache(maxsize=16_384)
def build_schedule(issue: date, maturity: date, frequency: Frequency) -> CouponSchedule:
    """Generate the coupon schedule. Cached: a bond's terms never change."""
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")
    step = 12 // int(frequency)
    eom = is_month_end(maturity)

    # Walk backward from maturity. Each date is computed from maturity directly (not
    # from the previous date) so day-of-month clamping can't drift: 31 -> 30 -> 28...
    ends: list[date] = []
    k = 0
    while (d := add_months(maturity, -k * step, eom)) > issue:
        ends.append(d)
        k += 1
    first_is_regular = d == issue
    ends.reverse()

    starts = [issue, *ends[:-1]]
    ref_starts = list(starts)
    if not first_is_regular:
        # Short stub: its reference period is the full regular period ending on
        # the first coupon date (QuantLib FixedRateLeg convention).
        ref_starts[0] = add_months(ends[0], -step, eom)

    return CouponSchedule(
        accrual_start=tuple(starts),
        accrual_end=tuple(ends),
        ref_start=tuple(ref_starts),
        ref_end=tuple(ends),
    )
