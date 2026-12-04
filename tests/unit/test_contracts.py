"""Data-contract tests: garbage in must be rejected, never silently priced."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from credence.contracts import Bond, CurvePoint, Interval, Rating, Trade, Valuation


def _bond_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "bond_id": "B1",
        "issuer_id": "I1",
        "sector": "NBFC",
        "rating": "AA",
        "issue_date": date(2024, 1, 1),
        "maturity_date": date(2029, 1, 1),
        "coupon_rate": 0.08,
        "issue_size_cr": 100.0,
    }
    return base | overrides


def _valuation(**overrides: Any) -> Valuation:
    base: dict[str, Any] = {
        "bond_id": "B1",
        "as_of": date(2026, 1, 1),
        "clean_price": 98.0,
        "accrued_interest": 1.5,
        "dirty_price": 99.5,
        "spread_bps": 150.0,
        "price_intervals": (
            Interval(level=0.8, lower=97.5, upper=98.5),
            Interval(level=0.9, lower=97.0, upper=99.0),
        ),
    }
    return Valuation(**(base | overrides))


class TestBond:
    def test_valid_bond_parses(self, sample_bond: Bond) -> None:
        assert sample_bond.rating is Rating.AA
        assert sample_bond.face_value == 100.0

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("coupon_rate", -0.01),  # negative coupon
            ("coupon_rate", 0.75),  # 75% coupon: almost certainly a percent/decimal mix-up
            ("issue_size_cr", 0.0),
            ("face_value", -100.0),
            ("rating", "AAAA"),
            ("bond_id", "   "),  # whitespace-only id is stripped to empty
            ("frequency", 3),  # not a real coupon frequency
            ("day_count", "ACT/999"),
        ],
    )
    def test_rejects_invalid_fields(self, field: str, value: object) -> None:
        with pytest.raises(ValidationError):
            Bond(**_bond_kwargs(**{field: value}))

    def test_rejects_maturity_before_issue(self) -> None:
        with pytest.raises(ValidationError, match="must be after"):
            Bond(**_bond_kwargs(maturity_date=date(2023, 1, 1)))

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            Bond(**_bond_kwargs(colour="blue"))

    def test_is_immutable(self, sample_bond: Bond) -> None:
        with pytest.raises(ValidationError):
            sample_bond.coupon_rate = 0.5  # type: ignore[misc]


class TestRating:
    def test_notches_strictly_ordered_safest_first(self) -> None:
        notches = [r.notch for r in Rating]
        assert notches == sorted(notches)
        assert len(set(notches)) == len(notches)
        assert Rating.AAA.notch == 0

    def test_investment_grade_boundary(self) -> None:
        assert Rating.BBB_MINUS.is_investment_grade
        assert not Rating.BB.is_investment_grade


class TestTradeAndCurve:
    @pytest.mark.parametrize("price", [0.0, -5.0, 5_000.0])
    def test_trade_rejects_absurd_price(self, price: float) -> None:
        with pytest.raises(ValidationError):
            Trade(bond_id="B1", trade_date=date(2026, 1, 1), clean_price=price, notional_cr=5.0)

    def test_curve_rejects_percent_instead_of_decimal(self) -> None:
        with pytest.raises(ValidationError):
            CurvePoint(obs_date=date(2026, 1, 1), tenor_years=5.0, yield_rate=7.1)


class TestValuationInvariants:
    def test_valid_valuation(self) -> None:
        v = _valuation()
        assert v.dirty_price == pytest.approx(v.clean_price + v.accrued_interest)

    def test_rejects_dirty_clean_mismatch(self) -> None:
        with pytest.raises(ValidationError, match="dirty_price"):
            _valuation(dirty_price=100.0)

    def test_rejects_interval_not_containing_point(self) -> None:
        with pytest.raises(ValidationError, match="does not contain"):
            _valuation(price_intervals=(Interval(level=0.9, lower=98.5, upper=99.0),))

    def test_rejects_non_nested_intervals(self) -> None:
        with pytest.raises(ValidationError, match="must contain"):
            _valuation(
                price_intervals=(
                    Interval(level=0.8, lower=97.0, upper=99.0),
                    Interval(level=0.9, lower=97.5, upper=98.5),  # narrower than the 80%!
                )
            )

    def test_rejects_inverted_interval(self) -> None:
        with pytest.raises(ValidationError):
            Interval(level=0.9, lower=2.0, upper=1.0)

    def test_rejects_breakdown_not_summing_to_one(self) -> None:
        with pytest.raises(ValidationError, match="sum to 1"):
            _valuation(uncertainty_breakdown={"curve": 0.5, "staleness": 0.2})

    @given(
        point=st.floats(min_value=1.0, max_value=200.0),
        half_widths=st.lists(
            st.floats(min_value=0.0, max_value=50.0), min_size=1, max_size=5, unique=True
        ),
    )
    def test_symmetric_nested_intervals_always_accepted(
        self, point: float, half_widths: list[float]
    ) -> None:
        """Property: widening intervals around the point always form a valid valuation."""
        levels = [0.5 + 0.09 * i for i in range(len(half_widths))]
        ivs = tuple(
            Interval(level=lvl, lower=point - hw, upper=point + hw)
            for lvl, hw in zip(levels, sorted(half_widths), strict=True)
        )
        v = _valuation(
            clean_price=point, accrued_interest=0.0, dirty_price=point, price_intervals=ivs
        )
        assert all(iv.contains(v.clean_price) for iv in v.price_intervals)
