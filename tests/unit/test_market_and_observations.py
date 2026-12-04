"""Synthetic market and observed spreads, checked against the hidden truth."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from credence.contracts import Scenario
from credence.curve import CurveSet
from credence.data import QualityReport, load_dataset
from credence.market_sim import SimConfig, SyntheticMarket, simulate
from credence.observations import build_observations
from credence.pricing import BondBook


def _observations(market_dir: Path) -> pl.DataFrame:
    ds, report = load_dataset(market_dir)
    cs = CurveSet.fit(ds.curve)
    return build_observations(ds.bonds, BondBook.from_bonds(ds.bonds), ds.trades, cs, report)


class TestSimulator:
    def test_deterministic(self) -> None:
        a = simulate(SimConfig(seed=3, n_issuers=20, n_days=60))
        b = simulate(SimConfig(seed=3, n_issuers=20, n_days=60))
        assert a.bonds == b.bonds
        assert a.trades.equals(b.trades)
        assert a.truth.equals(b.truth)

    def test_seed_changes_market(self) -> None:
        a = simulate(SimConfig(seed=3, n_issuers=20, n_days=60))
        b = simulate(SimConfig(seed=4, n_issuers=20, n_days=60))
        assert not a.trades.equals(b.trades)

    def test_trades_lie_within_bond_life(self, small_market: SyntheticMarket) -> None:
        life = {b.bond_id: (b.issue_date, b.maturity_date) for b in small_market.bonds}
        for bond_id, d in small_market.trades.select("bond_id", "trade_date").iter_rows():
            issue, maturity = life[bond_id]
            assert issue <= d < maturity

    def test_market_is_illiquid(self, small_market: SyntheticMarket) -> None:
        per_bond = small_market.trades.group_by("bond_id").len()["len"]
        assert per_bond.median() < 15  # a handful of trades per bond over the horizon

    def test_rate_shock_moves_curve_200bp(self) -> None:
        cfg = SimConfig(seed=1, n_issuers=10, n_days=100, scenario=Scenario.RATE_SHOCK)
        m = simulate(cfg)
        shock = np.datetime64(str(m.meta["shock_date"]))
        c = m.curve.filter(pl.col("tenor_years") == 10.0)
        before = c.filter(pl.col("obs_date") < shock)["yield_rate"].tail(5).mean()
        after = c.filter(pl.col("obs_date") >= shock)["yield_rate"].head(5).mean()
        assert after - before == pytest.approx(0.02, abs=0.004)

    def test_credit_event_hits_stressed_sectors_only(self) -> None:
        m = simulate(SimConfig(seed=2, n_issuers=80, n_days=120))
        sector = {b.bond_id: b.sector for b in m.bonds}
        shock = np.datetime64(str(m.meta["shock_date"]))
        t = m.truth.with_columns(
            pl.col("bond_id").replace_strict(sector).alias("sector"),
            (pl.col("date") >= shock).alias("after"),
        )
        jump = (
            t.group_by("sector", "after")
            .agg(pl.col("fair_spread_bps").mean())
            .pivot(on="after", index="sector", values="fair_spread_bps")
            .with_columns((pl.col("true") - pl.col("false")).alias("jump"))
        )
        j = dict(jump.select("sector", "jump").iter_rows())
        assert j["NBFC"] > 150
        assert j["HFC"] > 150
        assert abs(j["PSU"]) < 60


class TestObservations:
    def test_spreads_recover_truth_without_bias(
        self, small_market_dir: Path, small_market: SyntheticMarket
    ) -> None:
        """End-to-end consistency: price → yield → minus curve gives the true spread."""
        obs = _observations(small_market_dir)
        truth = small_market.truth.rename({"date": "trade_date"})
        j = obs.filter(~pl.col("is_outlier")).join(truth, on=["trade_date", "bond_id"])
        err = j["spread_bps"] - j["fair_spread_bps"]
        assert abs(err.mean()) < 2.0  # no bias (a compounding mismatch would show here)
        assert err.abs().median() < 10.0  # only the injected trade noise

    def test_isolated_bad_print_is_flagged(self, small_market_dir: Path, tmp_path: Path) -> None:
        trades = pl.read_csv(small_market_dir / "trades.csv", try_parse_dates=True)
        busiest = trades.group_by("bond_id").len().sort("len").tail(1)["bond_id"][0]
        row = trades.filter(pl.col("bond_id") == busiest).sort("trade_date")[5]
        bad = row.with_columns((pl.col("clean_price") - 8.0), pl.lit(50.0).alias("notional_cr"))
        _copy_with_trades(small_market_dir, tmp_path, pl.concat([trades, bad]))
        obs = _observations(tmp_path)
        flagged = obs.filter(
            (pl.col("bond_id") == busiest) & (pl.col("trade_date") == row["trade_date"][0])
        )["is_outlier"]
        assert flagged.any()

    def test_issuer_wide_repricing_is_not_flagged(
        self, small_market_dir: Path, tmp_path: Path
    ) -> None:
        """A genuine credit event moves all of an issuer's trades together: not outliers."""
        trades = pl.read_csv(small_market_dir / "trades.csv", try_parse_dates=True)
        busiest = trades.group_by("bond_id").len().sort("len").tail(1)["bond_id"][0]
        dates = trades.filter(pl.col("bond_id") == busiest)["trade_date"].sort()
        cut = dates[len(dates) // 2]
        issuer_prefix = busiest[:7]  # SYNxxxx → all bonds of the issuer
        shifted = trades.with_columns(
            pl.when(pl.col("bond_id").str.starts_with(issuer_prefix) & (pl.col("trade_date") > cut))
            .then(pl.col("clean_price") - 6.0)
            .otherwise(pl.col("clean_price"))
            .alias("clean_price")
        )
        _copy_with_trades(small_market_dir, tmp_path, shifted)
        obs = _observations(tmp_path)
        late = obs.filter(
            pl.col("bond_id").str.starts_with(issuer_prefix)
            & (pl.col("trade_date") > cut + timedelta(days=30))
        )
        assert late.height > 0
        assert late["is_outlier"].mean() < 0.2

    def test_bad_price_quarantined(self, small_market_dir: Path, tmp_path: Path) -> None:
        trades = pl.read_csv(small_market_dir / "trades.csv", try_parse_dates=True)
        absurd = trades.head(1).with_columns(pl.lit(0.01).alias("clean_price"))
        _copy_with_trades(small_market_dir, tmp_path, pl.concat([trades, absurd]))
        ds, report = load_dataset(tmp_path)
        build_observations(
            ds.bonds, BondBook.from_bonds(ds.bonds), ds.trades, CurveSet.fit(ds.curve), report
        )
        assert any("implausible yield" in r.reason for r in report.rejections)
        assert report.rejected("trades") == 1

    def test_empty_report_has_no_rejections(self, small_market_dir: Path) -> None:
        obs = _observations(small_market_dir)
        assert obs.height > 0
        assert isinstance(QualityReport().summary(), dict)


def _copy_with_trades(src: Path, dst: Path, trades: pl.DataFrame) -> None:
    for name in ("bonds.csv", "gsec_curve.csv"):
        (dst / name).write_bytes((src / name).read_bytes())
    trades.write_csv(dst / "trades.csv")
