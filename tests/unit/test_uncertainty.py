"""Phase 4 invariants: conformal engine statistics, causality, OOD guard, price ranges."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from tests.conftest import World

from credence.contracts import Bond
from credence.models import ModelRun
from credence.uncertainty import ConformalConfig, calibrate, run_online
from credence.uncertainty.conformal import OnlineConformal, conformal_quantile
from credence.uncertainty.ranges import level_tag, valuation_table

LEVELS = (0.8, 0.9, 0.95)


def _coverage(scores: np.ndarray, q: np.ndarray) -> np.ndarray:
    ok = np.isfinite(q).all(axis=1)
    return (scores[ok, None] <= q[ok]).mean(axis=0)


# ------------------------------------------------------- conformal engine ---
def test_conformal_quantile_is_the_finite_sample_rank() -> None:
    s = np.arange(1.0, 10.0)  # 9 scores
    assert conformal_quantile(s, 0.1) == 9.0  # ⌈10·0.9⌉ = 9th smallest
    assert conformal_quantile(s, 0.5) == 5.0  # ⌈10·0.5⌉ = 5th
    assert conformal_quantile(s[:3], 0.05) == 3.0  # rank 4 > n: capped at the max
    assert np.isnan(conformal_quantile(np.array([]), 0.1))


def test_coverage_matches_promise_on_exchangeable_data() -> None:
    """The textbook guarantee: on i.i.d. scores, a 90 % range covers ~90 %."""
    rng = np.random.default_rng(0)
    scores = np.abs(rng.standard_t(df=4, size=6_000))  # heavy tails: no Gaussian luck
    run = run_online(np.arange(6_000), ["g"] * 6_000, scores, ConformalConfig(gamma=0.0))
    cov = _coverage(scores, run.q)
    np.testing.assert_allclose(cov, LEVELS, atol=0.015)


def test_adaptive_alpha_recovers_after_a_shock() -> None:
    """Errors triple overnight: ACI restores coverage much faster than a static rule."""
    rng = np.random.default_rng(1)
    n, shock = 4_000, 2_500
    scores = np.abs(rng.normal(size=n))
    scores[shock:] *= 3.0
    days = np.arange(n)
    window = slice(shock, shock + 300)
    static = run_online(days, ["g"] * n, scores, ConformalConfig(gamma=0.0, window=2_000))
    aci = run_online(days, ["g"] * n, scores, ConformalConfig(window=2_000))  # default γ
    cov_static = (scores[window] <= static.q[window, 1]).mean()
    cov_aci = (scores[window] <= aci.q[window, 1]).mean()
    assert cov_aci > cov_static + 0.10
    assert cov_aci > 0.75


def test_per_group_quantiles_calibrate_each_group() -> None:
    """A noisy group and a quiet group each get ~90 %, not a pooled average of the two."""
    rng = np.random.default_rng(2)
    n = 6_000
    groups = rng.choice(["quiet", "noisy"], size=n).tolist()
    scale = np.where(np.array(groups) == "noisy", 3.0, 1.0)
    scores = np.abs(rng.normal(size=n)) * scale
    run = run_online(np.arange(n), groups, scores, ConformalConfig(gamma=0.0))
    for g in ("quiet", "noisy"):
        m = (np.array(groups) == g) & np.isfinite(run.q[:, 1])
        assert (scores[m] <= run.q[m, 1]).mean() == pytest.approx(0.9, abs=0.025), g


def test_same_day_trades_never_see_each_other() -> None:
    """All trades on one day are judged with yesterday's state, whatever they turn out to be."""
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(100), 5)
    scores = np.abs(rng.normal(size=500))
    base = run_online(days, ["g"] * 500, scores, ConformalConfig()).q
    bumped = scores.copy()
    bumped[days == 60] *= 100  # a wild day
    q = run_online(days, ["g"] * 500, bumped, ConformalConfig()).q
    np.testing.assert_array_equal(q[days <= 60], base[days <= 60])
    assert not np.allclose(q[days == 61], base[days == 61])


def test_ranges_are_nested_and_wait_for_history() -> None:
    rng = np.random.default_rng(4)
    scores = np.abs(rng.normal(size=400))
    run = run_online(np.arange(400), ["g"] * 400, scores, ConformalConfig(min_scores=30))
    assert np.isnan(run.q[:30]).all()
    assert np.isfinite(run.q[30:]).all()
    assert (np.diff(run.q[30:], axis=1) >= 0).all()


def test_no_trades_to_score_is_a_cold_start() -> None:
    run = run_online(np.array([], dtype=np.int64), [], np.array([]), ConformalConfig())
    assert run.q.shape == (0, 3)
    assert run.predictor.n_scores == 0
    assert np.isnan(run.predictor.quantiles("traded")[0]).all()


def test_unsorted_days_are_rejected() -> None:
    with pytest.raises(ValueError, match="sorted"):
        run_online(np.array([2, 1]), ["g", "g"], np.ones(2), ConformalConfig())


def test_alpha_stays_bounded_after_a_burst_of_misses() -> None:
    pred = OnlineConformal(ConformalConfig(min_scores=5))
    for s in np.linspace(0.1, 1.0, 50):
        pred.update("g", float(s), pred.quantiles("g")[0])
    for _ in range(500):  # every trade a huge miss
        pred.update("g", 1e6, pred.quantiles("g")[0])
    q, _ = pred.quantiles("g")
    assert np.isfinite(q).all()


# ------------------------------------------------------- today's ranges ---
@pytest.fixture(scope="module")
def cal(world: World, model_run: ModelRun):  # type: ignore[no-untyped-def]
    obs, bf, book, _ = world
    return calibrate(model_run, obs, bf, book, LEVELS)


def test_every_valuation_satisfies_the_contract(cal) -> None:  # type: ignore[no-untyped-def]
    v = cal.valuations.filter(pl.col("priced"))
    assert len(cal.records) == v.height > 0
    for r in cal.records:
        lo = [iv.lower for iv in r.price_intervals]
        hi = [iv.upper for iv in r.price_intervals]
        assert all(a < r.clean_price < b for a, b in zip(lo, hi, strict=True))
        assert lo == sorted(lo, reverse=True)
        assert hi == sorted(hi)  # wider at higher confidence
        assert r.uncertainty_breakdown["trade_noise"] > 0


def test_price_range_is_the_exact_image_of_the_spread_range(cal) -> None:  # type: ignore[no-untyped-def]
    """Upper spread ↔ lower price; the price range is not a linear approximation."""
    v = cal.valuations.filter(pl.col("priced"))
    assert (v["spread_lo_90"] < v["spread_bps"]).all()
    assert (v["spread_bps"] < v["spread_hi_90"]).all()
    assert (v["price_lo_90"] < v["clean_price"]).all()
    # convexity: the price falls less for a spread rise than it gains for an equal fall
    down = v["clean_price"] - v["price_lo_90"]
    up = v["price_hi_90"] - v["clean_price"]
    assert (down < up).mean() > 0.95


def test_backtest_coverage_is_near_promise(cal) -> None:  # type: ignore[no-untyped-def]
    online = cal.metrics["online"]
    for lvl in LEVELS:
        assert online[f"coverage_{level_tag(lvl)}"] == pytest.approx(lvl, abs=0.06)


def test_thin_sector_bonds_are_flagged_and_widened(world: World, model_run: ModelRun) -> None:
    """OOD guard: hide a sector's trading history and its bonds go to manual review."""
    obs, bf, book, _ = world
    sector = model_run.valuations["sector"][0]
    out = calibrate(model_run, obs.filter(pl.col("sector") != sector), bf, book, LEVELS)
    v = out.valuations
    flagged = v.filter(pl.col("sector") == sector)
    assert flagged["abstained"].all()
    assert flagged["review_reason"].str.contains("thin sector").all()
    base = calibrate(model_run, obs, bf, book, LEVELS).valuations
    ratio = (flagged["spread_hi_90"] - flagged["spread_bps"]) / flagged["range_scale_bps"]
    usual = (base["spread_hi_90"] - base["spread_bps"]) / base["range_scale_bps"]
    assert ratio.min() > usual.max()  # type: ignore[operator]


def test_cold_start_falls_back_and_asks_for_review(world: World, model_run: ModelRun) -> None:
    obs, bf, book, _ = world
    out = calibrate(model_run, obs, bf, book, LEVELS, ConformalConfig(min_scores=10**9))
    v = out.valuations
    assert v["abstained"].all()
    assert (v["range_method"] == "gaussian fallback (too few scored trades)").all()
    assert len(out.records) == v.filter(pl.col("priced")).height  # still valid contracts


def test_calibration_is_deterministic(world: World, model_run: ModelRun, cal) -> None:  # type: ignore[no-untyped-def]
    obs, bf, book, _ = world
    again = calibrate(model_run, obs, bf, book, LEVELS)
    assert again.valuations.equals(cal.valuations)
    assert again.backtest.equals(cal.backtest)


def test_business_table(cal, small_market) -> None:  # type: ignore[no-untyped-def]
    bonds: tuple[Bond, ...] = small_market.bonds
    t = valuation_table(cal, bonds)
    assert t.height == cal.valuations.height
    assert set(t["status"]) <= {"OK", "REVIEW"}
    assert t["rating"].null_count() == 0
    assert t["bond_id"].is_sorted()


def test_level_tags_are_exact() -> None:
    assert [level_tag(x) for x in (0.8, 0.9, 0.95, 0.975, 0.951)] == [
        "80", "90", "95", "97.5", "95.1",
    ]  # fmt: skip


def test_bond_without_curve_is_unpriced_and_flagged(world: World, model_run: ModelRun) -> None:
    """No fresh G-sec curve → no fake price: the bond is listed for review with the reason."""
    obs, bf, book, _ = world
    v = model_run.valuations
    broken = replace(
        model_run,
        valuations=v.with_columns(
            pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col(c)).alias(c)
            for c in ("bench_yield", "clean_price", "dirty_price", "accrued")
        )
        .with_columns(pl.col("bench_yield").is_not_null().alias("priced"))
        .with_columns(pl.col(c).fill_null(float("nan")) for c in ("bench_yield", "clean_price")),
    )
    out = calibrate(broken, obs, bf, book, LEVELS)
    first = out.valuations.row(0, named=True)
    assert first["abstained"]
    assert "no G-sec curve" in first["review_reason"]
    assert len(out.records) == out.valuations.height - 1
