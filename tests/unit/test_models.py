"""Phase 3 invariants: peer prior, Kalman filter, GBM gate, valuations."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from credence.contracts import Bond, DayCount, Frequency, Rating
from credence.curve import CurveSet
from credence.data import load_dataset
from credence.errors import InsufficientEvidence
from credence.models import BondFrame, KalmanParams, ModelConfig, PeerModel, run_kalman, run_models
from credence.models.bondframe import busday
from credence.models.kalman import tune
from credence.observations import build_observations
from credence.pricing import BondBook


# ------------------------------------------------------------- fixtures ---
@pytest.fixture(scope="module")
def world(small_market_dir: Path) -> tuple[pl.DataFrame, BondFrame, BondBook, CurveSet]:
    ds, rep = load_dataset(small_market_dir)
    curves = CurveSet.fit(ds.curve)
    book = BondBook.from_bonds(ds.bonds)
    obs = build_observations(ds.bonds, book, ds.trades, curves, rep)
    return obs, BondFrame.from_bonds(ds.bonds), book, curves


@pytest.fixture(scope="module")
def model_run(world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet]):  # type: ignore[no-untyped-def]
    obs, bf, book, curves = world
    return run_models(obs, bf, book, curves)


def _bond(bond_id: str, issuer: str, rating: Rating = Rating.AA, years: int = 5) -> Bond:
    return Bond(
        bond_id=bond_id,
        issuer_id=issuer,
        sector="NBFC",
        rating=rating,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2024 + years, 1, 15),
        coupon_rate=0.085,
        frequency=Frequency.ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_size_cr=500.0,
    )


TOY = BondFrame.from_bonds(
    [_bond("A1", "A"), _bond("A2", "A", years=7), _bond("B1", "B"), _bond("C1", "C")]
)
PRIOR = np.full(TOY.n, 100.0)
V0 = 100.0
START = np.datetime64("2024-03-01")


def _trades(rows: list[tuple[str, str, float]], notional: float = 25.0) -> pl.DataFrame:
    """(date, bond_id, spread) → the columns the filter reads."""
    return pl.DataFrame(
        {
            "source_row": list(range(1, len(rows) + 1)),
            "trade_date": [np.datetime64(d, "D") for d, _, _ in rows],
            "bond_id": [b for _, b, _ in rows],
            "spread_bps": [s for _, _, s in rows],
            "notional_cr": [notional] * len(rows),
            "is_marketable": [True] * len(rows),
        }
    ).with_columns(pl.col("trade_date").cast(pl.Date))


def _snap(run_trades: pl.DataFrame, dates: list[str], params: KalmanParams | None = None):  # type: ignore[no-untyped-def]
    run = run_kalman(run_trades, TOY, PRIOR, V0, params or KalmanParams(), START,
                     snapshot_dates=np.array(dates, dtype="datetime64[D]"))  # fmt: skip
    return run, run.snapshots


# ---------------------------------------------------------- peer model ---
def test_peer_rating_is_monotone(world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet]) -> None:
    """A worse rating is never predicted a tighter spread, all else equal."""
    obs, bf, _, _ = world
    peer = PeerModel.fit(obs, bf)
    steps = peer.coef[peer._rating_cols()]
    assert (steps >= 0).all()
    # Same bond, every rating: predictions must be non-decreasing in notch.
    row = np.zeros(peer.max_notch + 1, dtype=np.int64)
    on = np.full(len(row), np.datetime64("2025-01-01"), dtype="datetime64[D]")
    notched = replace(bf, notch=np.arange(peer.max_notch + 1, dtype=np.int64))
    x = peer._design([bf.sector[0]] * len(row), notched.notch, bf.tenor(row, on),
                     bf.log_size[row], bf.age(row, on))  # fmt: skip
    assert np.all(np.diff(x @ peer.coef) >= -1e-9)


def test_peer_shrinks_thin_issuers(
    world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet],
) -> None:
    obs, bf, _, _ = world
    peer = PeerModel.fit(obs, bf)
    counts = dict(obs.group_by("issuer_id").len().iter_rows())
    thin = [i for i, n in counts.items() if n == 1 and i in peer.issuer_effect]
    thick = [i for i, n in counts.items() if n >= 20 and i in peer.issuer_effect]
    assert thin
    assert thick
    # One trade → at most 1/(1+3) of the raw residual survives.
    assert np.mean([abs(peer.issuer_effect[i]) for i in thin]) < peer.resid_var**0.5
    assert peer.resid_var >= 25.0


def test_peer_needs_data(world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet]) -> None:
    obs, bf, _, _ = world
    with pytest.raises(ValueError, match="at least one"):
        PeerModel.fit(obs.head(0), bf)


# -------------------------------------------------------- Kalman filter ---
def test_never_traded_bond_falls_back_to_prior_variance() -> None:
    """No trades at all → mean = prior, variance = peer variance + sector factor variance."""
    _, s = _snap(_trades([("2024-02-01", "A1", 100.0)]), ["2024-03-01"])
    row = s.filter(pl.col("bond_id") == "C1")
    assert row["mean"][0] == pytest.approx(100.0)
    assert row["var_state"][0] == pytest.approx(V0 + KalmanParams().factor_init_var)


def test_variance_grows_with_staleness_and_is_capped() -> None:
    trades = _trades([("2024-03-04", "A1", 130.0)])
    dates = ["2024-03-05", "2024-04-05", "2024-07-05", "2025-03-05", "2026-03-05"]
    p = KalmanParams()
    _, s = _snap(trades, dates, p)
    a1 = s.filter(pl.col("bond_id") == "A1").sort("date")
    var = a1["var_state"].to_numpy()
    assert np.all(np.diff(var) > 0), "uncertainty must grow while a bond goes untraded"
    # Bond + issuer parts revert to at most the peer variance; only the sector random walk grows.
    own = (a1["var_issuer"] + a1["var_bond"]).to_numpy()
    assert own[-1] <= V0 * 1.01
    # Mean decays back toward the prior once the evidence goes stale.
    gap = np.abs(a1["mean"].to_numpy() - 100.0)
    assert gap[0] > 10
    assert np.all(np.diff(gap) < 0)


def test_trade_moves_sister_bonds_more_than_other_issuers() -> None:
    """Same-issuer bonds learn more from a trade than bonds of other issuers (waterfall)."""
    run, s = _snap(_trades([("2024-03-04", "A1", 125.0)]), ["2024-03-04"])
    assert not run.predictions["gated"][0]  # an ordinary ~2 sd trade, not a suspected bad print
    mean = dict(zip(s["bond_id"], s["mean"], strict=True))
    assert mean["A1"] > mean["A2"] > mean["B1"] > 100.0
    assert mean["B1"] == pytest.approx(mean["C1"])


def test_filter_is_causal() -> None:
    """Predictions for early trades are identical whether or not later trades exist."""
    rows = [("2024-03-04", "A1", 110.0), ("2024-03-12", "B1", 95.0), ("2024-04-02", "A2", 120.0),
            ("2024-05-06", "C1", 300.0), ("2024-05-07", "A1", 90.0)]  # fmt: skip
    full = run_kalman(_trades(rows), TOY, PRIOR, V0, KalmanParams(), START).predictions
    part = run_kalman(_trades(rows[:3]), TOY, PRIOR, V0, KalmanParams(), START).predictions
    assert full.head(3).equals(part)


def test_isolated_bad_print_is_gated() -> None:
    rows = [("2024-03-04", "A1", 100.0), ("2024-03-05", "A1", 600.0)]
    run, s = _snap(_trades(rows), ["2024-03-06"])
    pred = run.predictions
    assert pred["gated"].to_list() == [False, True]
    assert run.n_gated == 1
    assert s.filter(pl.col("bond_id") == "A1")["mean"][0] < 110.0  # estimate untouched


def test_confirmed_issuer_move_is_accepted() -> None:
    """Two big same-direction surprises from one issuer = issuer event (e.g. downgrade)."""
    rows = [("2024-03-04", "A1", 400.0), ("2024-03-06", "A2", 410.0), ("2024-03-07", "A1", 405.0)]
    run, s = _snap(_trades(rows), ["2024-03-08"])
    assert run.predictions["gated"].to_list() == [True, False, False]
    assert run.n_regime == 1
    mean = dict(zip(s["bond_id"], s["mean"], strict=True))
    assert mean["A1"] > 300
    assert mean["A2"] > 300
    assert mean["B1"] < 200, "an issuer event must not reprice the whole sector"


def test_confirmed_sector_move_is_accepted() -> None:
    rows = [("2024-03-04", "A1", 400.0), ("2024-03-05", "B1", 400.0), ("2024-03-06", "C1", 400.0)]
    run, s = _snap(_trades(rows), ["2024-03-07"])
    assert run.predictions["regime"].to_list() == [False, True, False]
    assert s.filter(pl.col("bond_id") == "C1")["mean"][0] > 300


def test_tuning_picks_from_grid_by_likelihood(
    world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet],
) -> None:
    obs, bf, _, _ = world
    start = np.datetime64(obs["trade_date"].min(), "D") + np.timedelta64(20, "D")
    prior = np.full(bf.n, float(obs["spread_bps"].median()))  # type: ignore[arg-type]
    best, trials = tune(obs, bf, prior, 400.0, start)
    lls = {(t["q_factor"], t["r_base"], t["tau_days"], t["issuer_share"]): t["loglik"]
           for t in trials}  # fmt: skip
    assert lls[(best.q_factor, best.r_base, best.tau_days, best.issuer_share)] == max(lls.values())


def test_busday_skips_weekends() -> None:
    fri, mon = np.datetime64("2024-03-08"), np.datetime64("2024-03-11")
    assert int(busday(mon) - busday(fri)) == 1


# ------------------------------------------------- orchestration / GBM ---
def test_models_beat_simple_baselines(model_run) -> None:  # type: ignore[no-untyped-def]
    m = model_run.metrics
    assert m["n_test"] >= 50
    assert m["mae_model"] < m["mae_last_trade"]
    assert m["mae_model"] < m["mae_peer"]


def test_periods_are_time_ordered(model_run) -> None:  # type: ignore[no-untyped-def]
    p = model_run.periods
    assert p.warmup < p.train_end < p.valid_end <= p.as_of
    assert model_run.predictions["trade_date"].min() >= p.warmup


def test_gbm_off_means_no_correction(model_run) -> None:  # type: ignore[no-untyped-def]
    if model_run.gate.enabled:
        pytest.skip("gate switched on for this market")
    pred = model_run.predictions
    assert (pred["gbm_adj"] == 0).all()
    assert (pred["pred_spread"] == pred["mean"]).all()


def test_gbm_correction_is_causal(
    world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet],
) -> None:
    """Forced on, the correction only touches trades after its training window."""
    obs, bf, book, curves = world
    run = run_models(obs, bf, book, curves, ModelConfig(gbm_min_gain=-1.0))
    assert run.gate.enabled
    pred = run.predictions
    before = pred.filter(pl.col("trade_date") < run.periods.train_end)
    after = pred.filter(pl.col("trade_date") >= run.periods.train_end)
    assert (before["gbm_adj"] == 0).all()
    assert (after["gbm_adj"] != 0).any()


def test_run_is_deterministic(world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet]) -> None:
    obs, bf, book, curves = world
    cfg = ModelConfig(gbm_min_gain=-1.0)  # include the GBM path
    a = run_models(obs, bf, book, curves, cfg)
    b = run_models(obs, bf, book, curves, cfg)
    assert a.predictions.equals(b.predictions)
    assert a.valuations.equals(b.valuations)


def test_lookahead_outlier_flag_is_ignored(
    world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet], model_run
) -> None:  # type: ignore[no-untyped-def]
    obs, bf, book, curves = world
    flipped = obs.with_columns(~pl.col("is_outlier"))
    assert run_models(flipped, bf, book, curves).predictions.equals(model_run.predictions)


def test_valuations_are_consistent(model_run) -> None:  # type: ignore[no-untyped-def]
    v = model_run.valuations.filter(pl.col("priced"))
    assert v.height > 0
    assert (v["dirty_price"] - v["clean_price"] - v["accrued"]).abs().max() < 1e-9  # type: ignore[operator]
    assert (v["ytm"] - v["bench_yield"] - v["spread_bps"] / 1e4).abs().max() < 1e-12  # type: ignore[operator]
    shares = v["share_sector"] + v["share_issuer"] + v["share_bond"]
    assert (shares - 1).abs().max() < 1e-9  # type: ignore[operator]
    assert (v["spread_sd_bps"] > 0).all()
    assert (v["price_sd"] > 0).all()
    assert set(v["evidence"]) <= {"traded", "issuer", "sector", "matrix"}
    # Only bonds alive on the as-of date are valued.
    assert v["bond_id"].n_unique() == v.height


def test_too_few_trades_is_explicit(
    world: tuple[pl.DataFrame, BondFrame, BondBook, CurveSet],
) -> None:
    obs, bf, book, curves = world
    with pytest.raises(InsufficientEvidence, match="at least 100"):
        run_models(obs.head(50), bf, book, curves)
