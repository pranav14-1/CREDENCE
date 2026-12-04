"""Seeded synthetic Indian corporate bond market.

What it produces, in the published input format (``bonds``, ``trades``,
``gsec_curve``), plus a hidden ``truth`` table that is used only for evaluation:

* **G-sec curve:** NSS factors follow mean-reverting random walks around
  Indian-like levels (short end about 6%, 10y about 7%). Quotes carry 1 bp noise;
  some tenors and whole days are missing, as in real feeds.
* **Issuers:** a rating (skewed to AAA/AA, like the Indian market), a sector, and a
  credit spread built from a rating-by-tenor base, a sector premium, sector and
  market-wide factors, and an issuer-specific component. Ratings migrate over time.
  ``bonds.rating`` holds the rating at the *start* of the data, so the engine must
  notice later deterioration from market evidence, as with a stale rating in practice.
* **Bonds:** 1 to 6 per issuer, SEBI ACT/ACT day count, mostly annual coupons,
  coupons set near par at issue, and some bonds issued during the window (cold start).
* **Trades:** sparse and clustered. Large, young, highly rated bonds trade more.
  Small trades are noisier, and about 1.5% are outliers (fat-finger or distressed prints).

Every random draw comes from ``make_rng(seed, ...)`` streams: the same seed always
gives the same market.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from credence.config import make_rng
from credence.contracts import Bond, DayCount, Frequency, Rating
from credence.contracts.enums import Scenario
from credence.curve import convert_compounding
from credence.curve.nss import nss_yield
from credence.data import write_dataset
from credence.market_sim.scenarios import EFFECTS
from credence.pricing import BondBook, price_from_yield
from credence.pricing.schedule import add_months

FloatArray = NDArray[np.float64]

# Rating → base spread (bp) at 5y. Index = Rating.notch.
_RATINGS = list(Rating)[:12]  # AAA … B
BASE_SPREAD_BPS = np.array([55, 80, 105, 135, 175, 215, 260, 330, 400, 480, 650, 850], float)
RATING_WEIGHTS = np.array([30, 15, 14, 10, 8, 7, 5, 4, 4, 3, 0, 0], float)
RATING_LIQUIDITY = np.array([1.5, 1.3, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.3, 0.2])
SECTOR_PREMIUM_BPS = {
    "PSU": -15.0, "Bank": -5.0, "NBFC": 35.0, "HFC": 45.0,
    "Infra": 25.0, "Manufacturing": 5.0, "Power": 15.0, "Telecom": 30.0,
}  # fmt: skip
SECTORS = tuple(SECTOR_PREMIUM_BPS)
SECTOR_WEIGHTS = np.array([12, 12, 22, 10, 12, 14, 10, 8], float)

# G-sec NSS factor dynamics: mean, annual volatility, mean-reversion speed.
CURVE_MEAN = np.array([0.0715, -0.0110, 0.0050, 0.0020])
CURVE_VOL = np.array([0.0060, 0.0070, 0.0090, 0.0050])
CURVE_KAPPA = np.array([0.5, 1.0, 1.0, 1.0])
CURVE_TAUS = (1.8, 9.0)
CURVE_TENORS = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 40], float)

TENOR_CHOICES = np.array([1, 2, 3, 4, 5, 7, 10, 15])
TENOR_WEIGHTS = np.array([8, 12, 20, 10, 25, 12, 10, 3], float)
_DT = 1.0 / 252.0


class SimConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = Field(default=42, ge=0)
    scenario: Scenario = Scenario.CREDIT_EVENT
    n_issuers: int = Field(default=250, ge=5)
    n_days: int = Field(default=500, ge=30, description="Business days simulated")
    start: date = date(2024, 9, 2)
    shock_at: float = Field(default=0.6, gt=0.0, lt=1.0)


@dataclass(frozen=True)
class SyntheticMarket:
    bonds: tuple[Bond, ...]
    trades: pl.DataFrame
    curve: pl.DataFrame
    truth: pl.DataFrame
    """date, bond_id, fair_spread_bps: the noise-free spread. Evaluation only."""
    meta: dict[str, object]

    def write(self, out_dir: Path) -> None:
        write_dataset(out_dir, self.bonds, self.trades, self.curve)
        self.truth.write_parquet(out_dir / "truth.parquet")
        (out_dir / "scenario.json").write_text(json.dumps(self.meta, indent=2) + "\n")


def _ou_paths(
    rng: np.random.Generator,
    n_days: int,
    size: int,
    vol: float,
    kappa: float,
    vol_mult: FloatArray | None = None,
) -> FloatArray:
    """Mean-reverting (Ornstein-Uhlenbeck) paths around 0, shape (n_days, size).

    ``vol_mult`` (shape (n_days, size)) scales the daily shocks, e.g. a regime change.
    """
    x = np.zeros((n_days, size))
    shocks = rng.standard_normal((n_days, size)) * vol * np.sqrt(_DT)
    if vol_mult is not None:
        shocks *= vol_mult
    for t in range(1, n_days):
        x[t] = x[t - 1] * (1 - kappa * _DT) + shocks[t]
    return x


def simulate(cfg: SimConfig) -> SyntheticMarket:
    eff = EFFECTS[cfg.scenario]
    rng_curve, rng_issuer, rng_bond, rng_trade = (make_rng(cfg.seed, 10, k) for k in range(4))
    days = np.busday_offset(np.datetime64(cfg.start, "D"), np.arange(cfg.n_days), roll="forward")
    n_days = cfg.n_days
    shock = int(cfg.shock_at * n_days)
    after = np.arange(n_days) >= shock

    # ---------------------------------------------------------------- G-sec curve ---
    factors = np.empty((n_days, 4))
    factors[0] = CURVE_MEAN
    eps = rng_curve.standard_normal((n_days, 4)) * CURVE_VOL * np.sqrt(_DT)
    for t in range(1, n_days):
        factors[t] = factors[t - 1] + CURVE_KAPPA * (CURVE_MEAN - factors[t - 1]) * _DT + eps[t]
    factors[after, 0] += eff.curve_level_jump
    curve_params = np.column_stack([factors, np.tile(CURVE_TAUS, (n_days, 1))])

    obs_rows: list[tuple[np.datetime64, float, float]] = []
    for t in range(n_days):
        if t > 0 and rng_curve.random() < 0.02:
            continue  # whole day missing: tests the carry-forward fallback
        keep = rng_curve.random(len(CURVE_TENORS)) > 0.03
        y = nss_yield(CURVE_TENORS[keep], curve_params[t]) + rng_curve.normal(0, 1e-4, keep.sum())
        obs_rows += [
            (days[t], float(T), float(v)) for T, v in zip(CURVE_TENORS[keep], y, strict=True)
        ]
    curve_df = pl.DataFrame(
        {
            "obs_date": [r[0].astype(date) for r in obs_rows],
            "tenor_years": [r[1] for r in obs_rows],
            "yield_rate": np.round([r[2] for r in obs_rows], 6),
        }
    )

    # -------------------------------------------------------------------- issuers ---
    n_iss = cfg.n_issuers
    notch0 = rng_issuer.choice(len(_RATINGS), n_iss, p=RATING_WEIGHTS / RATING_WEIGHTS.sum())
    sector_idx = rng_issuer.choice(len(SECTORS), n_iss, p=SECTOR_WEIGHTS / SECTOR_WEIGHTS.sum())
    stressed = np.isin(np.array(SECTORS)[sector_idx], eff.stressed_sectors)

    notch = np.empty((n_iss, n_days), dtype=np.int64)
    notch[:, 0] = notch0
    p_down = (0.02 + 0.01 * notch0) * _DT
    p_up = 0.015 * _DT
    u = rng_issuer.random((n_iss, n_days))
    forced = stressed & (rng_issuer.random(n_iss) < eff.downgrade_prob)
    for t in range(1, n_days):
        prev = notch[:, t - 1]
        step = np.where(u[:, t] < p_down, 1, np.where(u[:, t] > 1 - p_up, -1, 0))
        if t == shock:
            step = step + forced
        notch[:, t] = np.clip(prev + step, 0, len(_RATINGS) - 1)

    hit = np.isin(np.array(SECTORS), eff.stressed_sectors)
    sector_vol = np.where(after[:, None] & hit[None, :], eff.sector_vol_mult, 1.0)
    sector_f = _ou_paths(rng_issuer, n_days, len(SECTORS), 0.0060 * 1e4, 2.0, sector_vol)
    sector_f[np.ix_(after, hit)] += eff.sector_jump_bps
    market_f = _ou_paths(rng_issuer, n_days, 1, vol=0.0040 * 1e4, kappa=1.5)[:, 0]
    market_f[after] += eff.market_spread_jump_bps
    idio_static = rng_issuer.normal(0, 0.15 * BASE_SPREAD_BPS[notch0])
    idio_dyn = _ou_paths(rng_issuer, n_days, n_iss, vol=0.0035 * 1e4, kappa=3.0).T
    issuer_spread_ex_term = (
        np.array([SECTOR_PREMIUM_BPS[s] for s in SECTORS])[sector_idx][:, None]
        + sector_f[:, sector_idx].T
        + market_f[None, :]
        + idio_static[:, None]
        + idio_dyn
    )  # (n_iss, n_days), excludes the rating × tenor base

    # ---------------------------------------------------------------------- bonds ---
    bonds: list[Bond] = []
    bond_issuer: list[int] = []
    latest_issue = days[int(0.9 * n_days)].astype(date)
    window = (latest_issue - date(cfg.start.year - 8, cfg.start.month, 1)).days
    for i in range(n_iss):
        for j in range(min(1 + rng_bond.poisson(1.8), 6)):
            freq = Frequency(int(rng_bond.choice([1, 2, 4, 12], p=[0.8, 0.1, 0.05, 0.05])))
            for _ in range(50):
                tenor = int(rng_bond.choice(TENOR_CHOICES, p=TENOR_WEIGHTS / TENOR_WEIGHTS.sum()))
                if freq is Frequency.MONTHLY:
                    tenor = min(tenor, 5)  # monthly-pay retail NCDs are short-dated
                issue = latest_issue - np.timedelta64(
                    int(rng_bond.integers(0, window)), "D"
                ).astype(object)
                maturity = add_months(issue, 12 * tenor)
                if (maturity - cfg.start).days > 30:
                    break
            tenor_years = (maturity - max(issue, cfg.start)).days / 365.0
            par_guess = float(
                convert_compounding(
                    nss_yield(np.array([tenor_years]), curve_params[0]), 2, np.array([float(freq)])
                )[0]
            )
            spread_guess = (
                BASE_SPREAD_BPS[notch0[i]] * _term_mult(np.array(tenor_years))
                + issuer_spread_ex_term[i, 0]
            ) / 1e4
            drift = rng_bond.normal(0, 0.006) if issue < cfg.start else 0.0
            bonds.append(
                Bond(
                    bond_id=f"SYN{i:04d}B{j:02d}",
                    issuer_id=f"ISS{i:04d}",
                    sector=SECTORS[sector_idx[i]],
                    rating=_RATINGS[notch0[i]],
                    issue_date=issue,
                    maturity_date=maturity,
                    coupon_rate=round(max(par_guess + float(spread_guess) + drift, 0.04), 4),
                    frequency=freq,
                    day_count=DayCount.ACT_ACT_ICMA,
                    issue_size_cr=float(
                        np.clip(round(rng_bond.lognormal(np.log(300), 1.0)), 10, 10_000)
                    ),
                )
            )
            bond_issuer.append(i)

    book = BondBook.from_bonds(bonds)
    iss = np.array(bond_issuer)
    t_rem = (book.maturity[:, None] - days[None, :]).astype(np.int64) / 365.0  # (n_b, n_days)
    alive = (book.issue[:, None] <= days[None, :]) & (book.maturity[:, None] > days[None, :])
    age = np.maximum((days[None, :] - book.issue[:, None]).astype(np.int64), 0) / 365.0
    size = np.array([b.issue_size_cr for b in bonds])
    liq_premium = (
        8.0
        + 12.0 * np.clip((np.log(5000) - np.log(size)) / np.log(500), 0, 1)[:, None]
        + 1.0 * age
        + np.where(after, eff.liquidity_premium_jump_bps, 0.0)[None, :]
    )
    true_spread = np.maximum(
        BASE_SPREAD_BPS[notch[iss]] * _term_mult(np.maximum(t_rem, 0.0))
        + issuer_spread_ex_term[iss]
        + liq_premium,
        5.0,
    )

    # --------------------------------------------------------------------- trades ---
    liq_scale = np.where(after, eff.liquidity_mult, 1.0)[None, :]
    if eff.stressed_sectors:
        liq_scale = np.where(stressed[iss][:, None], liq_scale, 1.0)
    lam = (
        0.035
        * (size / 300.0)[:, None] ** 0.6
        * np.exp(-age / 4.0)
        * RATING_LIQUIDITY[notch[iss]]
        * np.where(age < 60 / 365, 3.0, 1.0)
        * liq_scale
    )
    counts = np.minimum(rng_trade.poisson(np.where(alive, lam, 0.0)), 3)
    b_idx, d_idx = np.nonzero(counts)
    reps = counts[b_idx, d_idx]
    b_idx, d_idx = np.repeat(b_idx, reps), np.repeat(d_idx, reps)
    n_tr = len(b_idx)

    notional = np.maximum(np.round(rng_trade.lognormal(np.log(8.0), 1.0, n_tr), 2), 0.1)
    noise_mult = np.where(after[d_idx], eff.noise_mult, 1.0)
    if eff.stressed_sectors:
        noise_mult = np.where(stressed[iss[b_idx]], noise_mult, 1.0)
    noise = rng_trade.normal(0, 1, n_tr) * (2.0 + 20.0 / np.sqrt(notional)) * noise_mult
    is_outlier = rng_trade.random(n_tr) < 0.015
    noise += is_outlier * rng_trade.choice([-1, 1], n_tr) * rng_trade.uniform(60, 250, n_tr)

    sub = book.take(b_idx)
    t_days = days[d_idx]
    bench = convert_compounding(
        nss_yield(t_rem[b_idx, d_idx], curve_params[d_idx]), 2, sub.frequency.astype(float)
    )
    ytm = bench + (true_spread[b_idx, d_idx] + noise) / 1e4
    price = np.round(price_from_yield(sub, t_days, ytm).clean, 4)
    trades = pl.DataFrame(
        {
            "bond_id": [bonds[b].bond_id for b in b_idx],
            "trade_date": t_days,
            "clean_price": price,
            "notional_cr": notional,
        }
    ).sort("trade_date", "bond_id")

    # ---------------------------------------------------------------------- truth ---
    tb, td = np.nonzero(alive)
    truth = pl.DataFrame(
        {
            "date": days[td],
            "bond_id": [bonds[b].bond_id for b in tb],
            "fair_spread_bps": np.round(true_spread[tb, td], 4),
            "true_rating_notch": notch[iss[tb], td],
        }
    )
    meta: dict[str, object] = {
        "scenario": cfg.scenario.value,
        "seed": cfg.seed,
        "start": str(days[0]),
        "end": str(days[-1]),
        "shock_date": str(days[shock]),
        "stressed_sectors": list(eff.stressed_sectors),
        "n_issuers": n_iss,
        "n_bonds": len(bonds),
        "n_trades": n_tr,
        "outlier_trades_injected": int(is_outlier.sum()),
    }
    return SyntheticMarket(tuple(bonds), trades, curve_df, truth, meta)


def _term_mult(t: FloatArray) -> FloatArray:
    """Credit term structure: spreads widen with maturity, flattening after 10 years."""
    result: FloatArray = 0.75 + 0.05 * np.minimum(t, 10.0)
    return result
