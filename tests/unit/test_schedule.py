"""Coupon schedule generation."""

from __future__ import annotations

from datetime import date

import pytest
from hypothesis import given
from tests.strategies import bonds

from credence.contracts import Bond, Frequency
from credence.pricing.schedule import add_months, build_schedule, is_month_end


def test_regular_annual() -> None:
    s = build_schedule(date(2024, 3, 15), date(2027, 3, 15), Frequency.ANNUAL)
    assert s.accrual_end == (date(2025, 3, 15), date(2026, 3, 15), date(2027, 3, 15))
    assert s.accrual_start == (date(2024, 3, 15), date(2025, 3, 15), date(2026, 3, 15))
    assert s.ref_start == s.accrual_start


def test_short_first_stub() -> None:
    s = build_schedule(date(2024, 5, 1), date(2026, 3, 15), Frequency.SEMIANNUAL)
    assert s.accrual_start[0] == date(2024, 5, 1)
    assert s.accrual_end[0] == date(2024, 9, 15)
    # The stub's reference period is the full regular period ending on the first coupon.
    assert s.ref_start[0] == date(2024, 3, 15)


def test_end_of_month_rolls_through_february() -> None:
    s = build_schedule(date(2023, 8, 31), date(2025, 8, 31), Frequency.SEMIANNUAL)
    assert s.accrual_end == (
        date(2024, 2, 29),  # leap year
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
    )


def test_no_day_drift_without_end_of_month() -> None:
    """Maturity on the 30th: a February clamp must not drag later dates to the 28th."""
    s = build_schedule(date(2024, 1, 1), date(2025, 5, 30), Frequency.QUARTERLY)
    assert date(2024, 11, 30) in s.accrual_end
    assert date(2025, 2, 28) in s.accrual_end


def test_add_months() -> None:
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 6, end_of_month=True) == date(2024, 8, 31)
    assert add_months(date(2024, 3, 15), -15) == date(2022, 12, 15)
    assert is_month_end(date(2024, 2, 29))
    assert not is_month_end(date(2025, 2, 27))


def test_rejects_inverted_dates() -> None:
    with pytest.raises(ValueError, match="after issue"):
        build_schedule(date(2025, 1, 1), date(2024, 1, 1), Frequency.ANNUAL)


@given(bond=bonds())
def test_schedule_invariants(bond: Bond) -> None:
    """Any valid bond: periods tile [issue, maturity] exactly, in order, with no gaps."""
    s = build_schedule(bond.issue_date, bond.maturity_date, bond.frequency)
    assert len(s) >= 1
    assert s.accrual_start[0] == bond.issue_date
    assert s.accrual_end[-1] == bond.maturity_date
    assert s.accrual_start[1:] == s.accrual_end[:-1]  # contiguous
    assert all(a < b for a, b in zip(s.accrual_start, s.accrual_end, strict=True))
    # Only the first period may be irregular, and only shorter than regular.
    assert s.ref_start[1:] == s.accrual_start[1:]
    assert s.ref_start[0] <= s.accrual_start[0]
