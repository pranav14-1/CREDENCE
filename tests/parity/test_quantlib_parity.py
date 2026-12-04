"""Numerical parity against QuantLib, the industry-standard open-source library.

QuantLib is a test-only dependency: an independent reference implementation. On
random bonds covering every convention, frequency, stub shape and month-end case, our
clean price, accrued interest, duration and convexity must match it to ~1e-9.
"""

from __future__ import annotations

from datetime import date

import pytest
import QuantLib as ql  # noqa: N813  (conventional alias)
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.strategies import bonds, settle_dates, yields

from credence.contracts import Bond, DayCount, Frequency
from credence.pricing import price_bond
from credence.pricing.schedule import is_month_end

pytestmark = pytest.mark.parity

_QL_DC = {
    DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    DayCount.ACT_365F: ql.Actual365Fixed(),
    DayCount.ACT_360: ql.Actual360(),
    DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
}
_QL_FREQ = {
    Frequency.ANNUAL: ql.Annual,
    Frequency.SEMIANNUAL: ql.Semiannual,
    Frequency.QUARTERLY: ql.Quarterly,
    Frequency.MONTHLY: ql.Monthly,
}


def _ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _quantlib(bond: Bond, settle: date, y: float) -> tuple[float, float, float, float]:
    ql.Settings.instance().evaluationDate = _ql_date(settle)
    freq, dc = _QL_FREQ[bond.frequency], _QL_DC[bond.day_count]
    schedule = ql.Schedule(
        _ql_date(bond.issue_date),
        _ql_date(bond.maturity_date),
        ql.Period(freq),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        # End-of-month rolling is a term of the bond: on iff maturity is a month end.
        # (Passing True for every bond makes QuantLib snap a stub's reference start to a
        # month end whenever the first coupon happens to land on one, e.g. 29 Feb.)
        is_month_end(bond.maturity_date),
    )
    qb = ql.FixedRateBond(0, 100.0, schedule, [bond.coupon_rate], dc)
    s = _ql_date(settle)
    return (
        ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, freq, s),
        ql.BondFunctions.accruedAmount(qb, s),
        ql.BondFunctions.duration(qb, y, dc, ql.Compounded, freq, ql.Duration.Modified, s),
        ql.BondFunctions.convexity(qb, y, dc, ql.Compounded, freq, s),
    )


@settings(max_examples=1_000)
@given(bond=bonds(), data=st.data(), y=yields)
def test_matches_quantlib(bond: Bond, data: st.DataObject, y: float) -> None:
    settle = data.draw(settle_dates(bond))
    ours = price_bond(bond, settle, y)
    clean, accrued, duration, convexity = _quantlib(bond, settle, y)
    assert ours.clean[0] == pytest.approx(clean, rel=1e-10, abs=1e-9)
    assert ours.accrued[0] == pytest.approx(accrued, rel=1e-10, abs=1e-9)
    assert ours.modified_duration[0] == pytest.approx(duration, rel=1e-9, abs=1e-9)
    assert ours.convexity[0] == pytest.approx(convexity, rel=1e-9, abs=1e-9)


def test_reference_bond_exact() -> None:
    """A pinned case (stub, month-end, leap year) kept as a fixed regression anchor."""
    bond = Bond(
        bond_id="REF",
        issuer_id="I",
        sector="NBFC",
        rating="AA",
        issue_date=date(2024, 2, 10),
        maturity_date=date(2029, 8, 31),
        coupon_rate=0.085,
        frequency=Frequency.SEMIANNUAL,
        issue_size_cr=100.0,
    )
    ours = price_bond(bond, date(2026, 6, 10), 0.09)
    clean, accrued, duration, convexity = _quantlib(bond, date(2026, 6, 10), 0.09)
    assert ours.clean[0] == pytest.approx(clean, abs=1e-12)
    assert ours.accrued[0] == pytest.approx(accrued, abs=1e-12)
    assert ours.modified_duration[0] == pytest.approx(duration, abs=1e-12)
    assert ours.convexity[0] == pytest.approx(convexity, abs=1e-12)
