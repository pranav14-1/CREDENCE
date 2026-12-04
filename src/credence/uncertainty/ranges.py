"""Calibrated price ranges for every bond, plus the evidence that they are honest.

What a range means: *"a 90 % range is where a marketable-size trade in this bond would
print today, 9 times out of 10"*. That is the claim that can be checked on real data,
because trades are observed and the "true" price is not. It is what independent price
verification (IPV) teams test against.

Steps:

1. Score every causal forecast against the marketable trade that followed (from the
   warm-up date on) with online Mondrian conformal + ACI (see ``conformal``).
2. Today's spread range = spread ± q · scale, with today's quantiles for the bond's
   evidence group and a standard marketable lot.
3. **Out-of-distribution guard.** A bond unlike anything the model learned from (rating
   or maturity outside the traded range, thin sector, no recent evidence at all) is
   widened to the most conservative group's quantiles × ``OOD_WIDEN`` and flagged
   ``abstained`` for manual review, the valuation-committee route under AMFI rules.
4. Spread range → yield range → price range, exactly: price falls as yield rises, so
   the upper spread bound gives the lower price bound.
5. Every row passes through the ``Valuation`` contract (point inside every range,
   ranges nested, dirty = clean + accrued, uncertainty shares sum to 1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import polars as pl
from scipy.stats import norm

from credence.contracts import Bond, Interval, Valuation
from credence.models import ModelRun
from credence.models.bondframe import BondFrame, busday
from credence.pricing import BondBook, price_from_yield
from credence.uncertainty.conformal import ConformalConfig, ConformalRun, run_online

OOD_WIDEN = 1.5
COLD_START_WIDEN = 1.5
"""Before enough scores exist, ranges fall back to the model's Gaussian width × this."""
THIN_SECTOR_TRADES = 30
TENOR_SLACK = 0.10
GROUPS = ("traded", "issuer", "sector", "matrix")


@dataclass(frozen=True)
class Calibration:
    levels: tuple[float, ...]
    backtest: pl.DataFrame
    """Marketable trades from the warm-up date on: forecast, range multipliers, hits."""
    valuations: pl.DataFrame
    """Today's value and price ranges per bond (flat table, for files and reports)."""
    records: tuple[Valuation, ...]
    """The same, as validated ``Valuation`` contracts."""
    metrics: dict[str, object] = field(default_factory=dict)


def level_tag(level: float) -> str:
    """Column suffix for a confidence level: 0.9 → "90", 0.975 → "97.5" (exact, no collisions)."""
    return f"{level * 100:.4g}"


def calibrate(
    models: ModelRun,
    obs: pl.DataFrame,
    bf: BondFrame,
    book: BondBook,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    cfg: ConformalConfig | None = None,
) -> Calibration:
    cfg = replace(cfg or ConformalConfig(), levels=tuple(sorted(levels)))
    bt, run = _backtest(models, cfg)
    ref_notional = float(
        obs.filter(pl.col("is_marketable"))["notional_cr"].median() or 25.0  # type: ignore[arg-type]
    )
    flat = _today(models, obs, bf, book, run, cfg, ref_notional)
    records = tuple(_records(flat, cfg.levels))
    metrics = _metrics(bt, models, cfg) | {
        "reference_lot_cr": ref_notional,
        "n_valued": len(records),
        "n_abstained": int(flat["abstained"].sum()) if flat.height else 0,
        "n_unpriced": int((~flat["priced"]).sum()) if flat.height else 0,
    }
    return Calibration(cfg.levels, bt, flat, records, metrics)


# -------------------------------------------------------------- backtest ---


def _backtest(models: ModelRun, cfg: ConformalConfig) -> tuple[pl.DataFrame, ConformalRun]:
    p = models.predictions.filter(pl.col("is_marketable")).sort("trade_date", "source_row")
    scale = np.sqrt(p["var_state"].to_numpy() + p["obs_var"].to_numpy())
    err = (p["spread_bps"] - p["pred_spread"]).to_numpy()
    score = np.abs(err) / scale
    groups = p["evidence"].to_list()
    days = busday(p["trade_date"].to_numpy().astype("datetime64[D]"))
    run = run_online(days, groups, score, cfg)

    cols: dict[str, object] = {"scale": scale, "score": score, "own_group": run.own_group}
    for k, lvl in enumerate(cfg.levels):
        t = level_tag(lvl)
        q = run.q[:, k]
        cols[f"q{t}"] = q
        cols[f"hit{t}"] = np.where(np.isfinite(q), score <= q, False)
        cols[f"gauss_hit{t}"] = score <= norm.ppf(0.5 + lvl / 2)
    bt = p.select(
        "source_row", "trade_date", "bond_id", "sector", "evidence", "spread_bps", "pred_spread"
    ).with_columns(**{k: pl.Series(k, v) for k, v in cols.items()})  # type: ignore[arg-type]
    return bt, run


def _metrics(bt: pl.DataFrame, models: ModelRun, cfg: ConformalConfig) -> dict[str, object]:
    """Coverage on the test window and on the whole online period, vs the Gaussian baseline."""
    out: dict[str, object] = {}
    t90 = level_tag(0.9) if 0.9 in cfg.levels else level_tag(cfg.levels[len(cfg.levels) // 2])
    windows = {
        "test": bt.filter(pl.col("trade_date") >= pl.lit(models.periods.valid_end)),
        "online": bt.filter(pl.col("trade_date") >= pl.lit(models.periods.train_end)),
    }
    for name, w in windows.items():
        w = w.filter(pl.col(f"q{t90}").is_not_nan())
        if w.is_empty():
            continue
        m: dict[str, object] = {"n": w.height}
        for lvl in cfg.levels:
            t = level_tag(lvl)
            m[f"coverage_{t}"] = float(w[f"hit{t}"].mean())  # type: ignore[arg-type]
            m[f"gaussian_coverage_{t}"] = float(w[f"gauss_hit{t}"].mean())  # type: ignore[arg-type]
        m[f"width_{t90}_bps"] = float((2 * w[f"q{t90}"] * w["scale"]).mean())  # type: ignore[arg-type]
        by_ev = w.group_by("evidence").agg(pl.col(f"hit{t90}").mean()).sort("evidence")
        m[f"coverage_{t90}_by_evidence"] = {g: float(c) for g, c in by_ev.iter_rows()}
        monthly = (
            w.group_by(pl.col("trade_date").dt.truncate("1mo").alias("month"))
            .agg(
                pl.col(f"hit{t90}").mean().alias("c"),
                pl.col(f"gauss_hit{t90}").mean().alias("g"),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") >= 30)
        )
        if monthly.height:
            m[f"worst_month_coverage_{t90}"] = float(monthly["c"].min())  # type: ignore[arg-type]
            m[f"worst_month_gaussian_{t90}"] = float(monthly["g"].min())  # type: ignore[arg-type]
        out[name] = m
    return out


# ---------------------------------------------------------- today's ranges ---


def _ood_reasons(v: pl.DataFrame, obs: pl.DataFrame) -> list[str]:
    """Why each bond (if at all) is outside what the model has learned from."""
    notch_lo, notch_hi = int(obs["rating_notch"].min()), int(obs["rating_notch"].max())  # type: ignore[arg-type]
    t_lo = float(obs["tenor_years"].min()) * (1 - TENOR_SLACK)  # type: ignore[arg-type]
    t_hi = float(obs["tenor_years"].max()) * (1 + TENOR_SLACK)  # type: ignore[arg-type]
    sector_n = dict(obs.group_by("sector").len().iter_rows())
    reasons: list[str] = []
    for notch, tenor, sector, ev in v.select(
        "rating_notch", "tenor_years", "sector", "evidence"
    ).iter_rows():  # fmt: skip
        r = []
        if not notch_lo <= notch <= notch_hi:
            r.append("rating outside traded range")
        if not t_lo <= tenor <= t_hi:
            r.append("maturity outside traded range")
        if sector_n.get(sector, 0) < THIN_SECTOR_TRADES:
            r.append("thin sector")
        if ev == "matrix":
            r.append("no recent trades in bond, issuer or sector")
        reasons.append("; ".join(r))
    return reasons


def _today(
    models: ModelRun,
    obs: pl.DataFrame,
    bf: BondFrame,
    book: BondBook,
    run: ConformalRun,
    cfg: ConformalConfig,
    ref_notional: float,
) -> pl.DataFrame:
    v = models.valuations
    if v.is_empty():
        return v
    pred = run.predictor
    var_state = v["spread_sd_bps"].to_numpy() ** 2
    r_ref = models.params.obs_var(ref_notional, True)
    scale = np.sqrt(var_state + r_ref)

    ready = pred.n_scores >= cfg.min_scores
    group_q = {g: pred.quantiles(g)[0] for g in GROUPS}
    widest = np.vstack(list(group_q.values())).max(axis=0) if ready else None
    gauss = np.array([norm.ppf(0.5 + lvl / 2) for lvl in cfg.levels]) * COLD_START_WIDEN
    reasons = _ood_reasons(v, obs)
    q = np.empty((v.height, len(cfg.levels)))
    method: list[str] = []
    for i, (ev, why) in enumerate(zip(v["evidence"].to_list(), reasons, strict=True)):
        if widest is None:
            q[i], m = gauss, "gaussian fallback (too few scored trades)"
        elif why:
            q[i], m = widest * OOD_WIDEN, "conservative (out of distribution)"
        else:
            q[i], m = group_q[ev], "conformal"
        method.append(m)
    priced = v["priced"].to_numpy()
    reasons = [
        r if ok else "; ".join(x for x in (r, "no G-sec curve within staleness limit") if x)
        for r, ok in zip(reasons, priced, strict=True)
    ]
    if widest is None:  # cold start: no history to calibrate against → always review
        reasons = [r or "too few scored trades to calibrate ranges" for r in reasons]
    abstained = np.array([bool(r) for r in reasons])

    spread = v["spread_bps"].to_numpy()
    bench = v["bench_yield"].to_numpy()
    rows = np.array([bf.index[b] for b in v["bond_id"].to_list()], dtype=np.int64)
    on = v["as_of"].to_numpy().astype("datetime64[D]")
    cols: dict[str, object] = {}
    for k, lvl in enumerate(cfg.levels):
        t = level_tag(lvl)
        lo_s, hi_s = spread - q[:, k] * scale, spread + q[:, k] * scale
        lo_p = np.full(v.height, np.nan)
        hi_p = lo_p.copy()
        if priced.any():
            sub = book.take(rows[priced])
            lo_p[priced] = price_from_yield(
                sub, on[priced], bench[priced] + hi_s[priced] / 1e4
            ).clean
            hi_p[priced] = price_from_yield(
                sub, on[priced], bench[priced] + lo_s[priced] / 1e4
            ).clean
        cols |= {f"spread_lo_{t}": lo_s, f"spread_hi_{t}": hi_s,
                 f"price_lo_{t}": lo_p, f"price_hi_{t}": hi_p}  # fmt: skip

    total = var_state + r_ref
    share = {
        "market": v["share_sector"].to_numpy() * var_state / total,
        "issuer": v["share_issuer"].to_numpy() * var_state / total,
        "bond": v["share_bond"].to_numpy() * var_state / total,
        "trade_noise": np.full(v.height, r_ref) / total,
    }
    return v.with_columns(
        pl.Series("range_scale_bps", scale),
        pl.Series("range_method", method, dtype=pl.String),
        pl.Series("abstained", abstained),
        pl.Series("review_reason", reasons, dtype=pl.String),
        *[pl.Series(k, np.asarray(c)) for k, c in cols.items()],
        *[pl.Series(f"unc_{k}", s) for k, s in share.items()],
    )


def _records(flat: pl.DataFrame, levels: tuple[float, ...]) -> list[Valuation]:
    """Build validated contracts; a bond the curve cannot price is not given a fake number."""
    out: list[Valuation] = []
    if flat.is_empty():
        return out
    for row in flat.filter(pl.col("priced")).iter_rows(named=True):
        ivs = tuple(
            Interval(
                level=lvl,
                lower=row[f"price_lo_{level_tag(lvl)}"],
                upper=row[f"price_hi_{level_tag(lvl)}"],
            )
            for lvl in levels
        )
        out.append(
            Valuation(
                bond_id=row["bond_id"],
                as_of=row["as_of"],
                clean_price=row["clean_price"],
                accrued_interest=row["accrued"],
                dirty_price=row["dirty_price"],
                spread_bps=row["spread_bps"],
                price_intervals=ivs,
                abstained=row["abstained"],
                uncertainty_breakdown={
                    k: row[f"unc_{k}"] for k in ("market", "issuer", "bond", "trade_noise")
                },
            )
        )
    return out


def valuation_table(cal: Calibration, bonds: Sequence[Bond]) -> pl.DataFrame:
    """The business-facing file: one row per bond, prices and ranges rounded for reading."""
    v = cal.valuations
    if v.is_empty():
        return v
    rating = pl.DataFrame(
        {"bond_id": [b.bond_id for b in bonds], "rating": [b.rating.value for b in bonds]}
    )
    ranges = [
        pl.col(f"price_{side}_{level_tag(lvl)}").round(4)
        for lvl in cal.levels
        for side in ("lo", "hi")
    ]
    return (
        v.join(rating, on="bond_id", how="left")
        .select(
            "bond_id", "as_of", "issuer_id", "sector", "rating",
            pl.col("tenor_years").round(2),
            pl.col("clean_price").round(4), *ranges,
            pl.col("accrued").round(4), pl.col("dirty_price").round(4),
            (pl.col("ytm") * 100).round(4).alias("ytm_pct"),
            pl.col("spread_bps").round(1),
            "evidence", "days_since_trade",
            pl.when(pl.col("abstained")).then(pl.lit("REVIEW")).otherwise(pl.lit("OK"))
            .alias("status"),
            "review_reason", "range_method",
        )
        .sort("bond_id")
    )  # fmt: skip
