"""Turn raw trades into observed credit spreads, the quantity the models learn from.

    trade clean price ─(yield solver)─▶ bond yield
    G-sec curve at the bond's remaining maturity, same compounding ─▶ benchmark yield
    spread = bond yield − benchmark yield

Two flags follow Indian valuation practice (the AMFI waterfall, valuation agencies):

* ``is_marketable``: trades below a minimum lot are not representative for price
  discovery. CRISIL's secondary-trade threshold is ₹5 crore; it is configurable.
* ``is_outlier``: robust z-score of the spread against **its own neighbours**: other
  trades in the same bond within ±30 days, or else in the same issuer within ±14 days.
  The band is wider for small trades, which are noisier.

  Why neighbours and not a rating bucket? In a credit event a whole sector reprices.
  Against a rating bucket those genuine crash trades look abnormal and get flagged,
  which teaches the model to ignore the crash. Neighbours reprice together, so only
  isolated prints stand out. With too few neighbours a trade is not assessed
  (``outlier_basis = "insufficient"``) rather than guessed at.

Rows are flagged, not deleted: the models decide how much to trust each trade, and
every exclusion stays auditable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from credence.contracts import Bond
from credence.curve import CurveSet
from credence.data.quality import QualityReport
from credence.pricing import BondBook, yield_from_price

TENOR_BANDS: tuple[tuple[float, str], ...] = (
    (1.0, "0-1y"),
    (3.0, "1-3y"),
    (5.0, "3-5y"),
    (10.0, "5-10y"),
)


def _tenor_band(tenor: pl.Expr) -> pl.Expr:
    """Residual-maturity bucket label, e.g. ``3-5y``; ``10y+`` beyond the last edge."""
    expr: pl.Expr = pl.lit("10y+")
    for edge, label in reversed(TENOR_BANDS):
        expr = pl.when(tenor < edge).then(pl.lit(label)).otherwise(expr)
    return expr


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    min_marketable_lot_cr: float = 5.0
    outlier_z: float = 5.0
    """Robust z-score threshold for marketable trades; non-marketable get 1.5x this."""
    mad_floor_bps: float = 15.0
    """Minimum dispersion in bp, so a few near-identical neighbours don't flag normal noise."""
    neighbour_rules: tuple[tuple[str, int, int], ...] = (("bond_id", 30, 2), ("issuer_id", 14, 3))
    """(group column, window in days, minimum neighbours), tried in order."""


def bond_index(bonds: Sequence[Bond]) -> dict[str, int]:
    return {b.bond_id: i for i, b in enumerate(bonds)}


def build_observations(
    bonds: Sequence[Bond],
    book: BondBook,
    trades: pl.DataFrame,
    curves: CurveSet,
    report: QualityReport,
    cfg: ObservationConfig | None = None,
) -> pl.DataFrame:
    cfg = cfg or ObservationConfig()
    if trades.is_empty():
        return pl.DataFrame()
    index = bond_index(bonds)
    rows = np.array([index[b] for b in trades["bond_id"].to_list()], dtype=np.intp)
    sub = book.take(rows)
    settle = trades["trade_date"].to_numpy().astype("datetime64[D]")

    ytm = yield_from_price(sub, settle, trades["clean_price"].to_numpy(), strict=False)
    tenor = (sub.maturity - settle).astype(np.int64) / 365.0
    bench = curves.yields(settle, tenor, to_frequency=sub.frequency.astype(float))
    spread_bps = (ytm - bench) * 1e4

    bad_yield = ~np.isfinite(ytm)
    no_curve = np.isfinite(ytm) & ~np.isfinite(bench)
    src = (
        trades["source_row"].to_numpy()
        if "source_row" in trades.columns
        else np.arange(1, trades.height + 1)
    )
    for i in np.flatnonzero(bad_yield):
        report.reject("trades", int(src[i]), "clean_price: implies an implausible yield")
    for i in np.flatnonzero(no_curve):
        report.reject("trades", int(src[i]), "trade_date: no G-sec curve within staleness limit")
    keep = ~(bad_yield | no_curve)

    bond_attr = pl.DataFrame(
        {
            "bond_id": [b.bond_id for b in bonds],
            "issuer_id": [b.issuer_id for b in bonds],
            "sector": [b.sector for b in bonds],
            "rating": [b.rating.value for b in bonds],
            "rating_notch": [b.rating.notch for b in bonds],
        }
    )
    obs = (
        trades.with_columns(
            pl.Series("ytm", ytm),
            pl.Series("bench_yield", bench),
            pl.Series("spread_bps", spread_bps),
            pl.Series("tenor_years", tenor),
        )
        .filter(pl.Series(keep))
        .join(bond_attr, on="bond_id", how="left")
        .with_columns(
            (pl.col("notional_cr") >= cfg.min_marketable_lot_cr).alias("is_marketable"),
            _tenor_band(pl.col("tenor_years")).alias("tenor_band"),
        )
    )
    return _flag_outliers(obs, cfg)


def _flag_outliers(obs: pl.DataFrame, cfg: ObservationConfig) -> pl.DataFrame:
    n = obs.height
    day = obs["trade_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    spread = obs["spread_bps"].to_numpy()
    ref = np.full(n, np.nan)
    scale = np.full(n, np.nan)
    basis = np.full(n, "insufficient", dtype=object)

    for col, window, min_n in cfg.neighbour_rules:
        groups = obs.with_row_index("_i").group_by(col).agg(pl.col("_i"))["_i"].to_list()
        for members in groups:
            idx = np.asarray(members, dtype=np.intp)
            todo = idx[np.isnan(ref[idx])]
            if len(idx) <= min_n or len(todo) == 0:
                continue
            for i in todo:
                near = idx[(np.abs(day[idx] - day[i]) <= window) & (idx != i)]
                if len(near) >= min_n:
                    s = spread[near]
                    med = float(np.median(s))
                    ref[i] = med
                    scale[i] = max(1.4826 * float(np.median(np.abs(s - med))), cfg.mad_floor_bps)
                    basis[i] = col.removesuffix("_id")

    z = (spread - ref) / scale
    limit = np.where(obs["is_marketable"].to_numpy(), cfg.outlier_z, 1.5 * cfg.outlier_z)
    return obs.with_columns(
        pl.Series("ref_spread_bps", ref),
        pl.Series("robust_z", z),
        pl.Series("is_outlier", np.nan_to_num(np.abs(z), nan=0.0) > limit),
        pl.Series("outlier_basis", basis.astype(str)),
    )
