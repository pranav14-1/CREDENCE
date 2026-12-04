"""G-sec curve: NSS fitting, the fallback chain, as-of lookups and compounding."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from credence.curve import CurveSet, convert_compounding
from credence.curve.nss import fit, nss_yield

TRUE_PARAMS = np.array([0.0715, -0.011, 0.005, 0.002, 1.8, 9.0])
TENORS = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 40], float)


def _curve_frame(points: dict[date, np.ndarray]) -> pl.DataFrame:
    rows = [
        (d, float(t), float(y))
        for d, ts in points.items()
        for t, y in zip(ts, nss_yield(ts, TRUE_PARAMS), strict=True)
    ]
    return pl.DataFrame(rows, schema=["obs_date", "tenor_years", "yield_rate"], orient="row")


def test_fit_recovers_a_known_curve() -> None:
    params, rmse = fit(TENORS, nss_yield(TENORS, TRUE_PARAMS))
    assert rmse < 2e-5  # < 0.2 bp: the grid can't hit tau exactly, yields still match
    grid = np.linspace(0.1, 40, 200)
    assert np.abs(nss_yield(grid, params) - nss_yield(grid, TRUE_PARAMS)).max() < 1e-4


def test_fallback_chain_by_point_count() -> None:
    d0 = date(2025, 1, 1)
    frame = _curve_frame(
        {
            d0: TENORS,  # 13 points → nss
            d0 + timedelta(1): TENORS[[1, 4, 7, 9, 11]],  # 5 points → ns
            d0 + timedelta(2): TENORS[[2, 8]],  # 2 points → linear
            d0 + timedelta(3): TENORS[[5]],  # 1 point → no curve that day
        }
    )
    cs = CurveSet.fit(frame)
    assert cs.method == ("nss", "ns", "linear")
    # Day 4 has no curve of its own: it uses day 3's (linear) curve, as-of.
    y = cs.yields(np.array(["2025-01-04"], dtype="datetime64[D]"), np.array([5.0]))
    assert np.isfinite(y[0])


def test_linear_fallback_is_flat_beyond_quotes() -> None:
    frame = pl.DataFrame(
        {"obs_date": [date(2025, 1, 1)] * 2, "tenor_years": [1.0, 10.0], "yield_rate": [0.06, 0.07]}
    )
    cs = CurveSet.fit(frame)
    y = cs.yields(np.array(["2025-01-01"] * 3, dtype="datetime64[D]"), np.array([0.1, 5.5, 30.0]))
    np.testing.assert_allclose(y, [0.06, 0.065, 0.07])


def test_no_look_ahead_and_staleness_limit() -> None:
    frame = _curve_frame({date(2025, 1, 10): TENORS, date(2025, 1, 20): TENORS})
    cs = CurveSet.fit(frame, max_stale_days=5)
    q = np.array(
        ["2025-01-09", "2025-01-10", "2025-01-15", "2025-01-16", "2025-01-19"],
        dtype="datetime64[D]",
    )
    idx = cs.curve_index(q)
    # Before the first curve: nothing. Never use the later 20 Jan curve for 19 Jan.
    assert idx.tolist() == [-1, 0, 0, -1, -1]
    assert np.isnan(cs.yields(q, np.full(5, 5.0))[[0, 3, 4]]).all()


def test_bad_parametric_fit_falls_back_to_linear() -> None:
    """Very noisy quotes: NSS can't fit within 10 bp, so it degrades to linear."""
    rng = np.random.default_rng(0)
    noisy = nss_yield(TENORS, TRUE_PARAMS) + rng.normal(0, 0.005, len(TENORS))
    frame = pl.DataFrame(
        {"obs_date": [date(2025, 1, 1)] * len(TENORS), "tenor_years": TENORS, "yield_rate": noisy}
    )
    assert CurveSet.fit(frame).method == ("linear",)


def test_compounding_known_value() -> None:
    # 7% semiannual = 7.1225% annual.
    assert convert_compounding(np.array(0.07), 2, np.array(1.0)) == pytest.approx(0.071225)


@given(y=st.floats(min_value=-0.02, max_value=0.4), f=st.sampled_from([1.0, 2.0, 4.0, 12.0]))
def test_compounding_roundtrip(y: float, f: float) -> None:
    there = convert_compounding(np.array(y), 2, np.array(f))
    back = convert_compounding(there, int(f), np.array(2.0))
    assert float(back) == pytest.approx(y, abs=1e-14)


def test_too_few_points_everywhere_is_a_clear_data_error() -> None:
    from credence.errors import ContractViolation

    frame = pl.DataFrame(
        {"obs_date": [date(2025, 1, 1)], "tenor_years": [5.0], "yield_rate": [0.07]}
    )
    with pytest.raises(ContractViolation, match="at least 2 tenors"):
        CurveSet.fit(frame)
