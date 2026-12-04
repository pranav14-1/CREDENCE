"""Day-count conventions, vectorized over NumPy date arrays.

A day-count convention answers one question: what fraction of a year lies between
two dates? That fraction sets how much interest a bond has earned (accrued) and how
far in the future each cash flow is, for discounting.

All functions take ``datetime64[D]`` arrays and broadcast like any NumPy ufunc, so
one call handles thousands of bonds.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from credence.contracts.enums import DayCount

DateArray = NDArray[np.datetime64]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Stable integer code per convention, so a whole book can be dispatched with masks.
CONVENTIONS: tuple[DayCount, ...] = tuple(DayCount)


def convention_code(dc: DayCount) -> int:
    return CONVENTIONS.index(dc)


_ACT_ACT_ICMA = convention_code(DayCount.ACT_ACT_ICMA)
_ACT_365F = convention_code(DayCount.ACT_365F)
_ACT_360 = convention_code(DayCount.ACT_360)


def ymd(d: DateArray) -> tuple[IntArray, IntArray, IntArray]:
    """Split a ``datetime64[D]`` array into (year, month, day) integer arrays."""
    month_start = d.astype("datetime64[M]")
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    month = month_start.astype(np.int64) % 12 + 1
    day = (d - month_start).astype(np.int64) + 1
    return year, month, day


def thirty_360(start: DateArray, end: DateArray) -> FloatArray:
    """30/360 Bond Basis (30/360 ISDA): every month counts as 30 days.

    Rules: a start day of 31 becomes 30; an end day of 31 becomes 30 only if the
    (adjusted) start day is 30. February is not adjusted.
    """
    y1, m1, d1 = ymd(start)
    y2, m2, d2 = ymd(end)
    d1 = np.minimum(d1, 30)
    d2 = np.where((d2 == 31) & (d1 == 30), 30, d2)
    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return np.asarray(days, dtype=np.float64) / 360.0


def year_fraction(
    start: DateArray,
    end: DateArray,
    ref_start: DateArray,
    ref_end: DateArray,
    convention: IntArray,
    frequency: IntArray,
) -> FloatArray:
    """Year fraction between ``start`` and ``end`` under each element's convention.

    ``ref_start``/``ref_end`` is the regular coupon period containing the interval.
    Only ACT/ACT-ICMA uses it: there the fraction is
    ``days / (frequency * days_in_reference_period)``, so every regular coupon
    period counts as exactly ``1 / frequency`` years.

    Every convention is evaluated and the right one is then selected per element.
    That costs a little arithmetic but keeps the code branch-free and vectorized.
    """
    days = (end - start).astype(np.int64)
    # Guard: padded cells may have empty reference periods; they are masked by callers.
    ref_days = np.maximum((ref_end - ref_start).astype(np.int64), 1)
    icma = days / (frequency * ref_days)
    result: FloatArray = np.select(
        [convention == _ACT_ACT_ICMA, convention == _ACT_365F, convention == _ACT_360],
        [icma, days / 365.0, days / 360.0],
        default=thirty_360(start, end),
    )
    return result
