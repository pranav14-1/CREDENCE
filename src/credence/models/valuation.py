"""Runs the spread models in time order and turns their output into prices.

Time is split by trade date, so nothing is ever learned from the future:

    | warm-up | train              | validation | test            |
      peer      tune Kalman noise     GBM gate     honest scores
      prior     fit GBM correction

1. **Peer model** (matrix pricing), fitted on warm-up trades → a prior for every bond.
2. **Kalman filter** from the warm-up date on. Noise levels are tuned by likelihood on
   the train window. Each trade is predicted *before* the filter sees it, so every
   prediction is an honest out-of-sample forecast.
3. **LightGBM correction** of the filter's remaining error (e.g. systematic drift for
   long-stale bonds). Trained on the train window and kept **only if it beats the
   filter alone by ≥ 2 % on the validation window**; otherwise switched off. A
   correction that does not help is never shipped.
4. **Valuations** at the as-of date: spread → yield (G-sec curve + spread) → price, with
   the evidence behind each estimate (AMFI waterfall: traded / issuer / sector / matrix).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from credence.curve import CurveSet
from credence.errors import InsufficientEvidence
from credence.models.bondframe import BondFrame, DateArray, FloatArray, IntArray
from credence.models.kalman import FilterRun, KalmanParams, run_kalman, tune
from credence.models.peer import PeerModel
from credence.pricing import BondBook, price_from_yield

MIN_TRADES = 100
EVIDENCE_LABELS = ("traded", "issuer", "sector", "matrix")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    warmup_frac: float = 0.15
    train_frac: float = 0.50
    valid_frac: float = 0.70
    gbm_min_gain: float = 0.02
    """Relative MAE improvement on validation needed to switch the GBM correction on."""
    evidence_days: int = 20
    """Business days a trade counts as recent evidence for the waterfall label."""
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Periods:
    warmup: np.datetime64
    train_end: np.datetime64
    valid_end: np.datetime64
    as_of: np.datetime64

    @classmethod
    def from_dates(cls, dates: DateArray, cfg: ModelConfig) -> Periods:
        u = np.unique(np.asarray(dates, dtype="datetime64[D]"))
        if len(u) < 20:
            raise InsufficientEvidence(
                f"need trades on at least 20 distinct dates to split time; got {len(u)}"
            )

        def q(f: float) -> np.datetime64:
            return np.datetime64(u[int(f * (len(u) - 1))], "D")

        return cls(
            q(cfg.warmup_frac), q(cfg.train_frac), q(cfg.valid_frac), np.datetime64(u[-1], "D")
        )


@dataclass(frozen=True)
class GbmGate:
    enabled: bool
    mae_filter: float
    mae_corrected: float
    n_valid: int

    @property
    def gain(self) -> float:
        return 1 - self.mae_corrected / self.mae_filter if self.mae_filter > 0 else 0.0


@dataclass(frozen=True)
class ModelRun:
    periods: Periods
    peer: PeerModel
    params: KalmanParams
    tuning: pl.DataFrame
    gate: GbmGate
    predictions: pl.DataFrame
    """Every trade from warm-up on, with the forecast made *before* it was seen."""
    valuations: pl.DataFrame
    """One row per live bond at the as-of date."""
    test: pl.DataFrame
    """Test-window trades with CREDENCE and baseline forecasts side by side."""
    metrics: dict[str, float] = field(default_factory=dict)
    filter_stats: dict[str, int] = field(default_factory=dict)


def _before(d: np.datetime64) -> pl.Expr:
    return pl.col("trade_date") < pl.lit(d)


# --------------------------------------------------------------------- GBM ---

_GBM_PARAMS: dict[str, Any] = {
    "objective": "huber",
    "alpha": 15.0,  # bp: errors beyond this count linearly, so bad prints cannot dominate
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "lambda_l2": 1.0,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbose": -1,
}
_GBM_ROUNDS = 150
GBM_FEATURES = (
    "log_days_own", "log_days_issuer", "log_days_sector", "factor_move_20d",
    "rating_notch", "log_size", "tenor_years", "sd_state",
)  # fmt: skip


def _features(df: pl.DataFrame, bf: BondFrame, on: DateArray) -> FloatArray:
    rows = np.array([bf.index[b] for b in df["bond_id"].to_list()], dtype=np.int64)
    cols = [
        np.log1p(np.clip(df["days_own"].to_numpy(), 0, 2_000)),
        np.log1p(np.clip(df["days_issuer"].to_numpy(), 0, 2_000)),
        np.log1p(np.clip(df["days_sector"].to_numpy(), 0, 2_000)),
        df["factor_move_20d"].to_numpy(),
        df["rating_notch"].to_numpy().astype(float),
        df["log_size"].to_numpy(),
        bf.tenor(rows, on),
        np.sqrt(np.maximum(df["var_state"].to_numpy(), 0.0)),
    ]
    return np.column_stack(cols).astype(np.float64)


def _fit_gbm(x: FloatArray, y: FloatArray, seed: int) -> lgb.Booster:
    data = lgb.Dataset(x, y, feature_name=list(GBM_FEATURES), free_raw_data=False)
    return lgb.train({**_GBM_PARAMS, "seed": seed}, data, num_boost_round=_GBM_ROUNDS)


def _gbm_adjust(
    pred: pl.DataFrame, bf: BondFrame, periods: Periods, cfg: ModelConfig
) -> tuple[FloatArray, GbmGate, lgb.Booster | None]:
    """Per-prediction GBM correction (0 where off), the gate decision, and the final model.

    Each correction comes from a model trained strictly on earlier trades:
    validation trades use a model fitted on train; test trades a refit on train+valid.
    """
    on = pred["trade_date"].to_numpy().astype("datetime64[D]")
    x = _features(pred, bf, on)
    resid = (pred["spread_bps"] - pred["mean"]).to_numpy()
    usable = ~pred["gated"].to_numpy()
    train = usable & (on < periods.train_end)
    valid = (on >= periods.train_end) & (on < periods.valid_end)
    score = valid & pred["is_marketable"].to_numpy()
    adj = np.zeros(pred.height)
    if train.sum() < 200 or score.sum() < 50:
        return adj, GbmGate(False, float("nan"), float("nan"), int(score.sum())), None

    m1 = _fit_gbm(x[train], resid[train], cfg.seed)
    corr = np.asarray(m1.predict(x[score]))
    mae_f = float(np.abs(resid[score]).mean())
    mae_c = float(np.abs(resid[score] - corr).mean())
    gate = GbmGate(mae_c <= (1 - cfg.gbm_min_gain) * mae_f, mae_f, mae_c, int(score.sum()))
    if not gate.enabled:
        return adj, gate, None
    adj[valid] = np.asarray(m1.predict(x[valid]))
    m2 = _fit_gbm(x[usable & (on < periods.valid_end)], resid[usable & (on < periods.valid_end)],
                  cfg.seed)  # fmt: skip
    test = on >= periods.valid_end
    if test.any():
        adj[test] = np.asarray(m2.predict(x[test]))
    return adj, gate, m2


# --------------------------------------------------------------- pipeline ---


def run_models(
    obs: pl.DataFrame,
    bf: BondFrame,
    book: BondBook,
    curves: CurveSet,
    cfg: ModelConfig | None = None,
) -> ModelRun:
    """Fit, filter and value. ``obs`` must be the output of ``build_observations``.

    The ``is_outlier`` column of ``obs`` is deliberately **not** used: it compares
    each trade with later trades (look-ahead), so it is for data-quality reporting only.
    The filter does its own causal outlier gating.
    """
    cfg = cfg or ModelConfig()
    if obs.height < MIN_TRADES:
        raise InsufficientEvidence(
            f"need at least {MIN_TRADES} priced trades to fit the spread models; got {obs.height}"
        )
    obs = obs.select(
        "source_row", "trade_date", "bond_id", "spread_bps", "notional_cr", "is_marketable"
    ).sort("trade_date", "source_row")
    periods = Periods.from_dates(obs["trade_date"].to_numpy(), cfg)

    warm = obs.filter(_before(periods.warmup))
    if warm.height < 30:
        raise InsufficientEvidence(f"warm-up window has only {warm.height} trades (need 30)")
    peer = PeerModel.fit(warm, bf)
    prior_on = np.maximum(bf.issue, periods.warmup)
    prior = peer.predict(bf, np.arange(bf.n, dtype=np.int64), prior_on)
    v0 = peer.resid_var

    params, trials = tune(obs.filter(_before(periods.train_end)), bf, prior, v0, periods.warmup)
    run = run_kalman(obs, bf, prior, v0, params, periods.warmup,
                     snapshot_dates=np.array([periods.as_of]))  # fmt: skip

    pred = run.predictions.join(obs.select("source_row", "trade_date"), on="source_row")
    adj, gate, booster = _gbm_adjust(pred, bf, periods, cfg)
    pred = pred.with_columns(
        pl.Series("gbm_adj", adj),
        (pl.col("mean") + pl.Series(adj)).alias("pred_spread"),
        pl.Series(
            "evidence",
            evidence_label(
                pred["days_own"].to_numpy(),
                pred["days_issuer"].to_numpy(),
                pred["days_sector"].to_numpy(),
                cfg.evidence_days,
            ),
            dtype=pl.String,
        ),
    )

    valuations = _valuations(run, bf, book, curves, booster, periods, cfg)
    test = _test_frame(obs, pred, bf, periods)
    return ModelRun(
        periods=periods,
        peer=peer,
        params=params,
        tuning=pl.DataFrame(trials).sort("loglik", descending=True),
        gate=gate,
        predictions=pred,
        valuations=valuations,
        test=test,
        metrics=_test_metrics(test),
        filter_stats={"gated": run.n_gated, "regime": run.n_regime},
    )


def evidence_label(
    days_own: IntArray, days_issuer: IntArray, days_sector: IntArray, window: int
) -> list[str]:
    """AMFI-waterfall label: the most specific evidence seen within ``window`` business days."""
    label = np.select(
        [days_own <= window, days_issuer <= window, days_sector <= window],
        list(EVIDENCE_LABELS[:3]),
        default=EVIDENCE_LABELS[3],
    )
    return [str(s) for s in label]


def _valuations(
    run: FilterRun,
    bf: BondFrame,
    book: BondBook,
    curves: CurveSet,
    booster: lgb.Booster | None,
    periods: Periods,
    cfg: ModelConfig,
) -> pl.DataFrame:
    snap = run.snapshots.filter(pl.col("date") == pl.lit(periods.as_of))
    if snap.is_empty():
        return snap
    rows = np.array([bf.index[b] for b in snap["bond_id"].to_list()], dtype=np.int64)
    on = np.full(len(rows), periods.as_of, dtype="datetime64[D]")
    adj = (
        np.asarray(booster.predict(_features(snap, bf, on)))
        if booster is not None
        else np.zeros(len(rows))
    )
    spread = snap["mean"].to_numpy() + adj
    sd = np.sqrt(np.maximum(snap["var_state"].to_numpy(), 0.0))
    sub = book.take(rows)
    tenor = bf.tenor(rows, on)
    bench = curves.yields(on, tenor, to_frequency=sub.frequency.astype(float))
    ok = np.isfinite(bench)
    ytm = bench + spread / 1e4
    clean = np.full(len(rows), np.nan)
    dirty, accrued, mdur = clean.copy(), clean.copy(), clean.copy()
    if ok.any():
        pa = price_from_yield(book.take(rows[ok]), on[ok], ytm[ok])
        clean[ok], dirty[ok], accrued[ok], mdur[ok] = (
            pa.clean,
            pa.dirty,
            pa.accrued,
            pa.modified_duration,
        )

    parts = np.column_stack([snap[c].to_numpy() for c in ("var_sector", "var_issuer", "var_bond")])
    parts = np.maximum(parts, 0.0)  # covariance attribution can dip below 0; show shares ≥ 0
    shares = parts / np.maximum(parts.sum(axis=1, keepdims=True), 1e-12)
    return pl.DataFrame(
        {
            "bond_id": snap["bond_id"],
            "as_of": on,
            "sector": snap["sector"],
            "issuer_id": snap["issuer_id"],
            "rating_notch": snap["rating_notch"],
            "tenor_years": tenor,
            "spread_bps": spread,
            "spread_sd_bps": sd,
            "gbm_adj_bps": adj,
            "bench_yield": bench,
            "ytm": ytm,
            "clean_price": clean,
            "accrued": accrued,
            "dirty_price": dirty,
            "price_sd": clean * mdur * sd / 1e4,
            "evidence": evidence_label(
                snap["days_own"].to_numpy(),
                snap["days_issuer"].to_numpy(),
                snap["days_sector"].to_numpy(),
                cfg.evidence_days,
            ),
            "days_since_trade": snap["days_own"],
            "share_sector": shares[:, 0],
            "share_issuer": shares[:, 1],
            "share_bond": shares[:, 2],
            "priced": ok,
        }
    )


def _test_frame(
    obs: pl.DataFrame, pred: pl.DataFrame, bf: BondFrame, periods: Periods
) -> pl.DataFrame:
    """Marketable test-window trades with every method's forecast side by side.

    * last_trade: the bond's own previous traded spread, carried forward;
    * peer: matrix pricing refitted on all trades before the test window.
    Only trades where every method has a forecast are kept, so comparisons are fair.
    """
    carry = obs.with_columns(pl.col("spread_bps").shift(1).over("bond_id").alias("last_trade"))
    test = (
        pred.filter(~_before(periods.valid_end) & pl.col("is_marketable"))
        .join(carry.select("source_row", "last_trade"), on="source_row")
        .drop_nulls("last_trade")
        .sort("trade_date", "source_row")
    )
    if test.is_empty():
        return test.with_columns(pl.lit(None, dtype=pl.Float64).alias("peer"))
    rows = np.array([bf.index[b] for b in test["bond_id"].to_list()], dtype=np.int64)
    on = test["trade_date"].to_numpy().astype("datetime64[D]")
    peer_now = PeerModel.fit(obs.filter(_before(periods.valid_end)), bf)
    return test.with_columns(pl.Series("peer", peer_now.predict(bf, rows, on))).select(
        "source_row", "trade_date", "bond_id", "sector", "evidence", "gated", "z",
        "spread_bps", "pred_spread", "mean", "last_trade", "peer",
    )  # fmt: skip


def _test_metrics(test: pl.DataFrame) -> dict[str, float]:
    """Mean absolute error (bp) of each method on the shared test trades."""
    if test.is_empty():
        return {}
    y = test["spread_bps"].to_numpy()

    def mae(col: str) -> float:
        return float(np.mean(np.abs(y - test[col].to_numpy())))

    z = test.filter(~pl.col("gated"))["z"]
    return {
        "n_test": float(test.height),
        "mae_last_trade": mae("last_trade"),
        "mae_peer": mae("peer"),
        "mae_filter": mae("mean"),
        "mae_model": mae("pred_spread"),
        "z_std": float(z.std() or 0.0),  # type: ignore[arg-type]
    }
