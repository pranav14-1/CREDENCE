"""Scores CREDENCE against simple baselines with standard forecast-evaluation rules.

Everything here is scored on forecasts made *before* the trade they are compared
with (out of sample), on marketable trades only (AMFI: smaller trades are not
representative).

* **Point accuracy:** MAE, RMSE and bias vs. "last trade carried forward" and "similar
  bonds" (matrix pricing).
* **Ranges:** coverage (did the trade land inside?), average width, and the
  **interval score** (Gneiting & Raftery, 2007): width plus a penalty of 2/α per bp
  missed. It rewards narrow ranges *only* if they still cover, so a method cannot win
  by being over- or under-confident. The **weighted interval score** (WIS; Bracher et
  al., 2021) combines all levels and the point forecast; it approximates the CRPS.
* **Calibration curve:** delivered vs. promised coverage at 9 levels from 10 % to
  95 %, re-run with the same causal online procedure.
* **Through time:** monthly coverage of the 90 % range, which shows how each method
  behaves through a shock without needing to know when the shock happened.
* **Synthetic only:** when the simulator's hidden truth is available, errors against
  the true fair spread, labelled as such.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm

from credence.models import ModelRun
from credence.models.bondframe import FloatArray, busday
from credence.uncertainty import Calibration, ConformalConfig, run_online
from credence.uncertainty.ranges import level_tag

CURVE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
METHOD_LABELS = {
    "pred_spread": "CREDENCE",
    "last_trade": "Last trade carried forward",
    "peer": "Similar bonds only (matrix)",
}


@dataclass(frozen=True)
class Evaluation:
    point: pl.DataFrame
    """method, n, mae, rmse, bias (bp) on the shared test trades."""
    ranges: pl.DataFrame
    """method, level, coverage, width_bps, interval_score on the test window."""
    wis: dict[str, float]
    calibration_curve: pl.DataFrame
    """level, credence, normal: delivered coverage over the online period."""
    monthly: pl.DataFrame
    """month, n, credence, normal (90 % coverage), width_bps."""
    by_evidence: pl.DataFrame
    showcase: pl.DataFrame
    """Forecast path, ranges and trades for one well-traded bond (for the report)."""
    truth: dict[str, float] = field(default_factory=dict)
    shock_date: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "point_accuracy_bps": self.point.to_dicts(),
            "ranges": self.ranges.to_dicts(),
            "weighted_interval_score_bps": self.wis,
            "calibration_curve": self.calibration_curve.to_dicts(),
            "monthly_coverage_90": [
                r | {"month": str(r["month"])} for r in self.monthly.to_dicts()
            ],
            "by_evidence": self.by_evidence.to_dicts(),
            "synthetic_truth_check": self.truth or None,
            "shock_date": self.shock_date,
        }


def interval_score(y: FloatArray, lo: FloatArray, hi: FloatArray, alpha: float) -> FloatArray:
    """Gneiting & Raftery (2007): width + (2/α)·distance outside the range."""
    result: FloatArray = (
        (hi - lo)
        + (2.0 / alpha) * np.maximum(lo - y, 0.0)
        + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    )
    return result


def weighted_interval_score(
    y: FloatArray, median: FloatArray, halfwidths: list[FloatArray], levels: tuple[float, ...]
) -> FloatArray:
    """Bracher et al. (2021): (½|y−m| + Σ (α_k/2)·IS_αk) / (K + ½)."""
    total = 0.5 * np.abs(y - median)
    for h, lvl in zip(halfwidths, levels, strict=True):
        a = 1.0 - lvl
        total = total + (a / 2.0) * interval_score(y, median - h, median + h, a)
    result: FloatArray = total / (len(levels) + 0.5)
    return result


def evaluate(
    models: ModelRun,
    cal: Calibration,
    data_dir: Path | None = None,
    conformal: ConformalConfig | None = None,
) -> Evaluation:
    conformal = conformal or ConformalConfig()
    periods = models.periods
    bt = cal.backtest
    test_bt = bt.filter(pl.col("trade_date") >= pl.lit(periods.valid_end)).filter(
        pl.all_horizontal(pl.col(f"q{level_tag(lvl)}").is_not_nan() for lvl in cal.levels)
    )
    online = bt.filter(pl.col("trade_date") >= pl.lit(periods.train_end))

    return Evaluation(
        point=_point(models.test),
        ranges=_ranges(test_bt, cal.levels),
        wis=_wis(test_bt, cal.levels),
        calibration_curve=_curve(bt, periods.train_end, conformal),
        monthly=_monthly(online),
        by_evidence=_by_evidence(test_bt, models.test),
        showcase=_showcase(bt, periods.train_end),
        truth=_truth(models, test_bt, data_dir),
        shock_date=_shock_date(data_dir),
    )


# --------------------------------------------------------------- metrics ---


def _point(test: pl.DataFrame) -> pl.DataFrame:
    rows = []
    if not test.is_empty():
        y = test["spread_bps"].to_numpy()
        for col, label in METHOD_LABELS.items():
            e = test[col].to_numpy() - y
            rows.append(
                {
                    "method": label,
                    "n": len(e),
                    "mae": float(np.mean(np.abs(e))),
                    "rmse": float(np.sqrt(np.mean(e**2))),
                    "bias": float(np.mean(e)),
                }
            )
    schema = {"method": pl.String, "n": pl.Int64, "mae": pl.Float64, "rmse": pl.Float64,
              "bias": pl.Float64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)


def _halfwidths(bt: pl.DataFrame, levels: tuple[float, ...], method: str) -> list[FloatArray]:
    scale = bt["scale"].to_numpy()
    if method == "CREDENCE":
        return [bt[f"q{level_tag(lvl)}"].to_numpy() * scale for lvl in levels]
    return [norm.ppf(0.5 + lvl / 2) * scale for lvl in levels]


def _ranges(bt: pl.DataFrame, levels: tuple[float, ...]) -> pl.DataFrame:
    rows = []
    if not bt.is_empty():
        y, m = bt["spread_bps"].to_numpy(), bt["pred_spread"].to_numpy()
        for method in ("CREDENCE", "Normal curve"):
            for lvl, h in zip(levels, _halfwidths(bt, levels, method), strict=True):
                rows.append(
                    {
                        "method": method,
                        "level": lvl,
                        "coverage": float(np.mean(np.abs(y - m) <= h)),
                        "width_bps": float(np.mean(2 * h)),
                        "interval_score": float(np.mean(interval_score(y, m - h, m + h, 1 - lvl))),
                    }
                )
    schema = {"method": pl.String, "level": pl.Float64, "coverage": pl.Float64,
              "width_bps": pl.Float64, "interval_score": pl.Float64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)


def _wis(bt: pl.DataFrame, levels: tuple[float, ...]) -> dict[str, float]:
    if bt.is_empty():
        return {}
    y, m = bt["spread_bps"].to_numpy(), bt["pred_spread"].to_numpy()
    out = {}
    for method in ("CREDENCE", "Normal curve"):
        h = _halfwidths(bt, levels, method)
        out[method] = float(np.mean(weighted_interval_score(y, m, h, levels)))
    return out


def _curve(bt: pl.DataFrame, start: np.datetime64, cfg: ConformalConfig) -> pl.DataFrame:
    """Re-run the online procedure at many levels; score from ``start`` on."""
    schema = {"level": pl.Float64, "credence": pl.Float64, "normal": pl.Float64}
    if bt.is_empty():
        return pl.DataFrame(schema=schema)
    days = busday(bt["trade_date"].to_numpy().astype("datetime64[D]"))
    score = bt["score"].to_numpy()
    run = run_online(days, bt["evidence"].to_list(), score, replace(cfg, levels=CURVE_LEVELS))
    on = bt["trade_date"].to_numpy().astype("datetime64[D]")
    keep = (on >= start) & np.isfinite(run.q).all(axis=1)
    if not keep.any():
        return pl.DataFrame(schema=schema)
    z = norm.ppf(0.5 + np.asarray(CURVE_LEVELS) / 2)
    return pl.DataFrame(
        {
            "level": list(CURVE_LEVELS),
            "credence": (score[keep, None] <= run.q[keep]).mean(axis=0),
            "normal": (score[keep, None] <= z[None, :]).mean(axis=0),
        }
    )


def group_means(df: pl.DataFrame, key: str, values: dict[str, pl.Expr]) -> pl.DataFrame:
    """Count and mean per group, with sequential sums (``np.bincount``).

    A parallel group-by adds floats in a thread-dependent order, so its means can differ
    in the last bits between runs. Reports and metrics must be byte-reproducible.
    """
    cols = df.select(pl.col(key), *[e.alias(name) for name, e in values.items()])
    keys = cols[key]
    uniq, inv = np.unique(keys.to_numpy(), return_inverse=True)
    n = np.bincount(inv, minlength=len(uniq))
    out: dict[str, object] = {key: pl.Series(key, uniq).cast(keys.dtype), "n": n}
    for name in values:
        sums = np.bincount(inv, weights=cols[name].cast(pl.Float64).to_numpy(), minlength=len(uniq))
        out[name] = sums / n
    return pl.DataFrame(out)


def _monthly(online: pl.DataFrame) -> pl.DataFrame:
    if online.is_empty() or "q90" not in online.columns:
        return pl.DataFrame(
            schema={
                "month": pl.Date,
                "n": pl.Int64,
                "credence": pl.Float64,
                "normal": pl.Float64,
                "width_bps": pl.Float64,
            }
        )
    w = online.filter(pl.col("q90").is_not_nan()).with_columns(
        pl.col("trade_date").dt.truncate("1mo").alias("month")
    )
    return group_means(
        w,
        "month",
        {
            "credence": pl.col("hit90"),
            "normal": pl.col("gauss_hit90"),
            "width_bps": 2 * pl.col("q90") * pl.col("scale"),
        },
    ).filter(pl.col("n") >= 20)


def _by_evidence(bt: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    order = {"traded": 0, "issuer": 1, "sector": 2, "matrix": 3}
    mae = group_means(
        test, "evidence", {"mae_bps": (pl.col("spread_bps") - pl.col("pred_spread")).abs()}
    ).drop("n")
    if bt.is_empty() or "q90" not in bt.columns:
        return mae
    cov = group_means(
        bt,
        "evidence",
        {"coverage_90": pl.col("hit90"), "width_90_bps": 2 * pl.col("q90") * pl.col("scale")},
    )
    return (
        cov.join(mae, on="evidence", how="left")
        .with_columns(pl.col("evidence").replace_strict(order, default=9).alias("_o"))
        .sort("_o")
        .drop("_o")
    )


def _showcase(bt: pl.DataFrame, start: np.datetime64) -> pl.DataFrame:
    """The most-traded bond's forecasts, 80/95 % ranges and actual trades over time."""
    online = bt.filter(pl.col("trade_date") >= pl.lit(start))
    if online.is_empty() or not {"q80", "q95"} <= set(online.columns):
        return pl.DataFrame()
    top = online.group_by("bond_id").len().sort(["len", "bond_id"], descending=[True, False])
    bond = top["bond_id"][0]
    return (
        online.filter(pl.col("bond_id") == bond)
        .filter(pl.col("q95").is_not_nan())
        .select(
            "bond_id", "trade_date", "spread_bps", "pred_spread",
            (pl.col("pred_spread") - pl.col("q80") * pl.col("scale")).alias("lo80"),
            (pl.col("pred_spread") + pl.col("q80") * pl.col("scale")).alias("hi80"),
            (pl.col("pred_spread") - pl.col("q95") * pl.col("scale")).alias("lo95"),
            (pl.col("pred_spread") + pl.col("q95") * pl.col("scale")).alias("hi95"),
        )
    )  # fmt: skip


def _truth(models: ModelRun, bt: pl.DataFrame, data_dir: Path | None) -> dict[str, float]:
    """Synthetic runs only: errors against the simulator's hidden fair spread."""
    path = data_dir / "truth.parquet" if data_dir is not None else None
    if path is None or not path.exists() or models.test.is_empty():
        return {}
    truth = pl.read_parquet(path).rename({"date": "trade_date"})
    t = models.test.join(truth, on=["trade_date", "bond_id"])
    if t.is_empty():
        return {}
    fair = t["fair_spread_bps"].to_numpy()
    out = {
        f"mae_vs_truth_{k}": float(np.mean(np.abs(t[k].to_numpy() - fair)))
        for k in ("pred_spread", "last_trade", "peer", "spread_bps")
    }
    b = bt.join(truth, on=["trade_date", "bond_id"])
    if not b.is_empty() and "q90" in b.columns:
        miss = (b["fair_spread_bps"] - b["pred_spread"]).abs() / b["scale"]
        out["fair_value_inside_90"] = float((miss <= b["q90"]).mean())  # type: ignore[arg-type]
    return out | {"n": float(t.height)}


def _shock_date(data_dir: Path | None) -> str | None:
    path = data_dir / "scenario.json" if data_dir is not None else None
    if path is None or not path.exists():
        return None
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    shock = meta.get("shock_date") if meta.get("scenario") != "calm" else None
    return str(shock) if shock else None
