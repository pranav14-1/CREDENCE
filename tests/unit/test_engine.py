"""Pricing engine: closed-form cases, error handling and batch/single consistency."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from credence.contracts import Bond, DayCount, Frequency
from credence.errors import PricingError
from credence.pricing import (
    BondBook,
    accrued_interest,
    bond_yield,
    price_bond,
    price_from_yield,
    yield_from_price,
)


def _bond(**kw: object) -> Bond:
    base: dict[str, object] = {
        "bond_id": "B",
        "issuer_id": "I",
        "sector": "NBFC",
        "rating": "AA",
        "issue_date": date(2024, 3, 15),
        "maturity_date": date(2029, 3, 15),
        "coupon_rate": 0.08,
        "frequency": Frequency.ANNUAL,
        "day_count": DayCount.ACT_ACT_ICMA,
        "issue_size_cr": 100.0,
    }
    return Bond(**(base | kw))  # type: ignore[arg-type]


class TestClosedForm:
    @pytest.mark.parametrize("freq", list(Frequency))
    def test_par_bond_prices_at_par_on_coupon_date(self, freq: Frequency) -> None:
        """When yield = coupon, a bond on a coupon date is worth exactly 100."""
        r = price_bond(_bond(frequency=freq), date(2024, 3, 15), 0.08)
        assert r.clean[0] == pytest.approx(100.0, abs=1e-10)
        assert r.accrued[0] == 0.0

    def test_zero_coupon(self) -> None:
        r = price_bond(_bond(coupon_rate=0.0), date(2024, 3, 15), 0.07)
        assert r.dirty[0] == pytest.approx(100 / 1.07**5, abs=1e-10)

    def test_zero_coupon_duration_is_maturity_over_one_plus_y(self) -> None:
        r = price_bond(_bond(coupon_rate=0.0), date(2024, 3, 15), 0.07)
        assert r.modified_duration[0] == pytest.approx(5 / 1.07, rel=1e-12)

    def test_redemption_due_now_in_30_360_is_par_at_any_yield(self) -> None:
        """30/360 counts 30 Mar → 31 Mar as zero days, so nothing is left to discount.

        Regression: Hypothesis found this case against an over-strict "price always falls
        as yield rises" property (see docs/AUDIT_LOG.md, entry 10).
        """
        b = _bond(
            coupon_rate=0.0,
            frequency=Frequency.SEMIANNUAL,
            day_count=DayCount.THIRTY_360,
            issue_date=date(2014, 6, 1),
            maturity_date=date(2015, 3, 31),
        )
        for y in (0.0, 0.07, 0.25):
            r = price_bond(b, date(2015, 3, 30), y)
            assert r.dirty[0] == 100.0
            assert r.modified_duration[0] == 0.0

    def test_accrued_halfway_through_period(self) -> None:
        # 2024-03-15 → 2025-03-15 is 365 days; 2024-09-14 is 183 days in.
        acc = accrued_interest(BondBook.from_bonds([_bond()]), date(2024, 9, 14))
        assert acc[0] == pytest.approx(100 * 0.08 * 183 / 365)

    def test_coupon_on_settlement_date_goes_to_seller(self) -> None:
        """Settling on a coupon date: accrued resets to 0 and that coupon is excluded."""
        b = _bond()
        on = price_bond(b, date(2025, 3, 15), 0.08)
        before = price_bond(b, date(2025, 3, 14), 0.08)
        assert on.accrued[0] == 0.0
        assert before.accrued[0] == pytest.approx(8.0 * 364 / 365)
        assert on.dirty[0] < before.dirty[0]  # the ₹8 coupon dropped out


class TestErrors:
    def test_settle_before_issue(self) -> None:
        with pytest.raises(PricingError, match="settlement"):
            price_bond(_bond(), date(2024, 3, 14), 0.08)

    @pytest.mark.parametrize("settle", [date(2029, 3, 15), date(2030, 1, 1)])
    def test_settle_at_or_after_maturity(self, settle: date) -> None:
        with pytest.raises(PricingError, match="settlement"):
            price_bond(_bond(), settle, 0.08)

    @pytest.mark.parametrize("ytm", [float("nan"), float("inf")])
    def test_non_finite_yield(self, ytm: float) -> None:
        with pytest.raises(PricingError, match="non-finite"):
            price_bond(_bond(), date(2025, 1, 1), ytm)

    def test_yield_below_minus_frequency(self) -> None:
        with pytest.raises(PricingError, match="exceed"):
            price_bond(_bond(), date(2025, 1, 1), -1.5)

    @pytest.mark.parametrize("price", [0.0, -10.0])
    def test_non_positive_price(self, price: float) -> None:
        with pytest.raises(PricingError, match="positive"):
            bond_yield(_bond(), date(2025, 1, 1), price)

    @pytest.mark.parametrize("price", [0.5, 100_000.0])
    def test_absurd_price_rejected_not_extrapolated(self, price: float) -> None:
        """Prices implying yields beyond the solver bracket are data errors, not answers."""
        with pytest.raises(PricingError, match="outside"):
            bond_yield(_bond(), date(2025, 1, 1), price)

    def test_shape_mismatch(self) -> None:
        book = BondBook.from_bonds([_bond(), _bond(bond_id="C")])
        with pytest.raises(ValueError, match="shape"):
            price_from_yield(book, date(2025, 1, 1), np.array([0.07, 0.08, 0.09]))

    def test_empty_book(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            BondBook.from_bonds([])


class TestBatch:
    def test_batch_equals_single_bond_loop(self) -> None:
        """The vectorized path and one-at-a-time pricing must agree exactly."""
        bonds = [
            _bond(bond_id="A"),
            _bond(bond_id="B", frequency=Frequency.SEMIANNUAL, day_count=DayCount.THIRTY_360),
            _bond(
                bond_id="C",
                issue_date=date(2023, 7, 3),
                maturity_date=date(2054, 8, 31),
                frequency=Frequency.MONTHLY,
                day_count=DayCount.ACT_365F,
            ),
            _bond(bond_id="D", coupon_rate=0.0, day_count=DayCount.ACT_360),
        ]
        settles = np.array(
            ["2025-01-10", "2026-03-15", "2030-02-28", "2028-12-31"], dtype="datetime64[D]"
        )
        ytms = np.array([0.071, 0.09, 0.065, 0.11])
        batch = price_from_yield(BondBook.from_bonds(bonds), settles, ytms)
        for i, b in enumerate(bonds):
            single = price_bond(b, settles[i].astype(date), float(ytms[i]))
            # Equal up to floating-point summation order (padded vs unpadded rows).
            assert batch.clean[i] == pytest.approx(single.clean[0], rel=1e-14)
            assert batch.modified_duration[i] == pytest.approx(
                single.modified_duration[0], rel=1e-13
            )

    def test_batch_yield_solver(self) -> None:
        bonds = [_bond(bond_id=str(i), coupon_rate=0.05 + 0.01 * i) for i in range(5)]
        book = BondBook.from_bonds(bonds)
        ytms = np.array([0.02, 0.06, 0.10, 0.25, -0.01])
        clean = price_from_yield(book, date(2025, 6, 1), ytms).clean
        np.testing.assert_allclose(
            yield_from_price(book, date(2025, 6, 1), clean), ytms, atol=1e-11
        )
