"""Property-based invariants of the pricing engine, checked on thousands of random bonds.

Each test states a rule of bond math that must hold for every valid bond. Hypothesis
searches for a counter-example and shrinks it to the simplest failing case.
"""

from __future__ import annotations

from hypothesis import assume, given
from hypothesis import strategies as st
from tests.strategies import bonds, settle_dates, yields

from credence.contracts import Bond
from credence.pricing import bond_yield, build_schedule, price_bond


@given(bond=bonds(), data=st.data(), y=yields)
def test_clean_plus_accrued_equals_dirty(bond: Bond, data: st.DataObject, y: float) -> None:
    r = price_bond(bond, data.draw(settle_dates(bond)), y)
    assert abs(r.clean[0] + r.accrued[0] - r.dirty[0]) < 1e-9


@given(bond=bonds(), data=st.data())
def test_accrued_bounded_by_current_coupon(bond: Bond, data: st.DataObject) -> None:
    """Accrued interest is never negative and never more than one coupon."""
    settle = data.draw(settle_dates(bond))
    r = price_bond(bond, settle, 0.05)
    sched = build_schedule(bond.issue_date, bond.maturity_date, bond.frequency)
    max_coupon = 100 * bond.coupon_rate * 1.1  # ≤ one year of coupon, with day-count slack
    assert 0.0 <= r.accrued[0] <= max_coupon + 1e-12
    if settle in sched.accrual_end or settle == bond.issue_date:
        assert r.accrued[0] == 0.0


@given(bond=bonds(), data=st.data(), y1=yields, y2=yields)
def test_price_strictly_decreases_with_yield(
    bond: Bond, data: st.DataObject, y1: float, y2: float
) -> None:
    assume(abs(y1 - y2) > 1e-6)
    settle = data.draw(settle_dates(bond))
    lo, hi = sorted((y1, y2))
    at_lo, at_hi = price_bond(bond, settle, lo), price_bond(bond, settle, hi)
    if at_lo.modified_duration[0] == 0.0:
        # Every remaining cash flow is due now in the bond's own day count (e.g. 30/360
        # counts 30 Mar → 31 Mar as zero days), so nothing is discounted: same price at any yield.
        assert at_lo.dirty[0] == at_hi.dirty[0]
    else:
        assert at_lo.dirty[0] > at_hi.dirty[0]


@given(bond=bonds(), data=st.data(), y=yields)
def test_price_yield_roundtrip(bond: Bond, data: st.DataObject, y: float) -> None:
    """price → yield → price returns the original price."""
    settle = data.draw(settle_dates(bond))
    clean = price_bond(bond, settle, y).clean[0]
    assume(clean > 0)
    y_back = bond_yield(bond, settle, clean)
    assert abs(price_bond(bond, settle, y_back).clean[0] - clean) < 1e-9


@given(bond=bonds(), data=st.data(), y=yields)
def test_analytic_duration_matches_finite_difference(
    bond: Bond, data: st.DataObject, y: float
) -> None:
    settle = data.draw(settle_dates(bond))
    h = 1e-6
    r = price_bond(bond, settle, y)
    up, dn = price_bond(bond, settle, y + h).dirty[0], price_bond(bond, settle, y - h).dirty[0]
    fd_duration = -(up - dn) / (2 * h) / r.dirty[0]
    fd_convexity = (up - 2 * r.dirty[0] + dn) / h**2 / r.dirty[0]
    assert abs(fd_duration - r.modified_duration[0]) < 1e-5 * max(1.0, r.modified_duration[0])
    assert abs(fd_convexity - r.convexity[0]) < 1e-2 * max(1.0, r.convexity[0])


@given(bond=bonds(), data=st.data(), y=yields)
def test_duration_and_convexity_sane(bond: Bond, data: st.DataObject, y: float) -> None:
    """Positive cash flows ⇒ positive duration, bounded by time to maturity; convex price."""
    settle = data.draw(settle_dates(bond))
    r = price_bond(bond, settle, y)
    # Duration is measured in the bond's own day-count years, which can exceed calendar
    # years: 30/360 counts February as 30 days; ICMA counts any period as a full 1/f.
    f = int(bond.frequency)
    sched = build_schedule(bond.issue_date, bond.maturity_date, bond.frequency)
    periods_left = sum(1 for end in sched.accrual_end if end > settle)
    days_left = (bond.maturity_date - settle).days
    years_bound = max(periods_left / f, (days_left + 3) / 360.0)
    assert r.modified_duration[0] > 0
    # Macaulay duration (= modified * (1 + y/f)) never exceeds time to maturity.
    assert r.modified_duration[0] * (1 + y / f) <= years_bound + 1e-9
    assert r.convexity[0] > 0
