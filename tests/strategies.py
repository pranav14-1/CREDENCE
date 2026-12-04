"""Hypothesis strategies: random but valid bonds, settlement dates and yields.

They deliberately over-sample awkward cases: month-end maturities, leap years,
short stubs, settlement on or right next to coupon dates, and zero coupons.
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta

from hypothesis import strategies as st

from credence.contracts import Bond, DayCount, Frequency, Rating
from credence.pricing import build_schedule


@st.composite
def bonds(
    draw: st.DrawFn,
    conventions: tuple[DayCount, ...] = tuple(DayCount),
    min_coupon: float = 0.0,
) -> Bond:
    issue = draw(st.dates(min_value=date(1995, 1, 1), max_value=date(2040, 12, 31)))
    tenor_days = draw(st.integers(min_value=20, max_value=365 * 30))
    maturity = issue + timedelta(days=tenor_days)
    if draw(st.booleans()):  # snap to month end: exercises end-of-month rolling
        maturity = maturity.replace(day=calendar.monthrange(maturity.year, maturity.month)[1])
        if maturity <= issue:
            maturity = issue + timedelta(days=31)
    return Bond(
        bond_id="P1",
        issuer_id="I1",
        sector="NBFC",
        rating=draw(st.sampled_from(list(Rating))),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(
            st.one_of(st.just(min_coupon), st.floats(min_value=min_coupon, max_value=0.20))
        ),
        frequency=draw(st.sampled_from(list(Frequency))),
        day_count=draw(st.sampled_from(list(conventions))),
        issue_size_cr=100.0,
    )


@st.composite
def settle_dates(draw: st.DrawFn, bond: Bond) -> date:
    """A settlement date in [issue, maturity), often exactly on or next to a coupon date."""
    sched = build_schedule(bond.issue_date, bond.maturity_date, bond.frequency)
    last_valid = bond.maturity_date - timedelta(days=1)
    anchors = [bond.issue_date, *sched.accrual_end[:-1]]
    near_anchor = st.builds(
        lambda a, off: min(max(a + timedelta(days=off), bond.issue_date), last_valid),
        st.sampled_from(anchors),
        st.integers(min_value=-1, max_value=1),
    )
    anywhere = st.dates(min_value=bond.issue_date, max_value=last_valid)
    return draw(st.one_of(near_anchor, anywhere))


yields = st.floats(min_value=-0.02, max_value=0.40)
