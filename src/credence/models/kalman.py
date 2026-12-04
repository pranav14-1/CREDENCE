"""Helper B: a Kalman filter per sector, the bond's own history plus market movement.

State per sector, with three layers that mirror the AMFI valuation waterfall
(same bond → same issuer → same sector):

    s_b(t) = f(t) + u_i(t) + a_b(t)        bond b of issuer i
    f    : the sector's common spread move since the start        (random walk)
    u_i  : the issuer's level relative to its peer prior           (mean-reverts to 0)
    a_b  : the bond's own level, mean-reverting to its peer prior m_b

    each layer decays by φ^Δ over Δ business days, φ = exp(−1/τ); the sector factor
    does not decay. A trade in bond b:  y = f + u_i + a_b + ε,  ε ~ N(0, R)
    R = r_base + r_size / notional     (smaller trades are noisier)
        × 4 below the marketable lot   (AMFI: not representative)

What this buys:

* **One trade informs its neighbours.** A trade moves its issuer level, so the issuer's
  other bonds update, and the sector factor, so every bond in the sector updates.
* **Uncertainty grows with staleness and is capped.** With no trades for a long time
  a bond's variance levels off at the peer-model variance: a never-traded bond falls
  back to matrix pricing, the last step of the waterfall.
* **Causal outlier handling.** A trade more than ``gate_z`` standard deviations from
  the prediction is held back as a suspected bad print. It is accepted as a genuine
  move once confirmed by another same-direction surprise within ``regime_window`` days:
  from the same issuer (issuer event, e.g. downgrade → issuer variance raised) or from
  another issuer in the sector (sector event → factor variance raised).

Exact Kalman algebra throughout; one update costs O(n²) for a sector with n state
entries, which is milliseconds even for the largest sector.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
import polars as pl

from credence.models.bondframe import BondFrame, DateArray, FloatArray, IntArray, busday

NEVER = 10_000  # "days since last trade" for a bond that has never traded


@dataclass(frozen=True, slots=True)
class KalmanParams:
    q_factor: float = 20.0
    """Sector factor variance per business day (bp²)."""
    r_base: float = 25.0
    """Trade noise floor (bp²)."""
    r_size: float = 400.0
    """Trade noise that shrinks with size: r_size / notional (bp² · ₹ crore)."""
    tau_days: float = 250.0
    """Business days for issuer and bond levels to revert most of the way to the prior."""
    issuer_share: float = 0.6
    """Share of the peer-model variance attributed to the issuer (vs the single bond)."""
    factor_init_var: float = 25.0
    gate_z: float = 4.0
    regime_window: int = 10
    non_marketable_mult: float = 4.0

    def obs_var(self, notional: float, marketable: bool) -> float:
        r = self.r_base + self.r_size / max(notional, 0.1)
        return r if marketable else r * self.non_marketable_mult


@dataclass
class _Sector:
    """Mutable filter state for one sector: [factor, issuers..., bonds...]."""

    members: IntArray  # global bond rows
    slot: dict[int, tuple[int, int]]  # global bond row → (issuer state idx, bond state idx)
    mu: FloatArray  # reversion targets: factor slot unused, issuers 0, bonds prior
    stat_var: FloatArray  # stationary variance per slot (factor slot unused)
    x: FloatArray
    p: FloatArray
    day: int
    hist_day: list[int] = field(default_factory=list)
    hist_factor: list[float] = field(default_factory=list)
    suspicious: list[tuple[int, int, int, str]] = field(default_factory=list)
    """Held-back surprises: (day, sign, bond row, issuer)."""
    last_day: int = -NEVER

    @classmethod
    def create(cls, members: IntArray, bf: BondFrame, prior: FloatArray, v0: float,
               prm: KalmanParams, day: int) -> _Sector:  # fmt: skip
        issuers = sorted({bf.issuer[b] for b in members})
        iss_idx = {iss: 1 + k for k, iss in enumerate(issuers)}
        n_i, n_b = len(issuers), len(members)
        slot = {int(b): (iss_idx[bf.issuer[b]], 1 + n_i + k) for k, b in enumerate(members)}
        mu = np.concatenate([[0.0], np.zeros(n_i), prior[members]])
        stat = np.concatenate(
            [[0.0], np.full(n_i, prm.issuer_share * v0), np.full(n_b, (1 - prm.issuer_share) * v0)]
        )
        p0 = np.diag(np.concatenate([[prm.factor_init_var], stat[1:]]))
        g = cls(members=members, slot=slot, mu=mu, stat_var=stat, x=mu.copy(), p=p0, day=day)
        g._log_factor()
        return g

    def predict_to(self, day: int, prm: KalmanParams) -> None:
        dt = day - self.day
        if dt <= 0:
            return
        decay = math.exp(-dt / prm.tau_days)
        phi = np.full(len(self.x), decay)
        phi[0] = 1.0  # the sector factor is a random walk
        self.x[1:] = self.mu[1:] + decay * (self.x[1:] - self.mu[1:])
        self.p *= np.outer(phi, phi)
        q = self.stat_var * (1 - decay * decay)
        q[0] = prm.q_factor * dt
        self.p[np.diag_indices_from(self.p)] += q
        self.day = day
        self._log_factor()

    def _log_factor(self) -> None:
        self.hist_day.append(self.day)
        self.hist_factor.append(float(self.x[0]))

    def factor_move(self, lookback: int) -> float:
        """Change in the sector factor over the last ``lookback`` business days."""
        i = int(np.searchsorted(np.asarray(self.hist_day), self.day - lookback, side="right")) - 1
        return float(self.x[0]) - (self.hist_factor[i] if i >= 0 else 0.0)

    def _ph(self, b: int) -> tuple[FloatArray, int, int]:
        i, j = self.slot[b]
        return self.p[:, 0] + self.p[:, i] + self.p[:, j], i, j

    def moments(self, b: int) -> tuple[float, float, float, float, float]:
        """Spread mean, variance, and the variance attributed to sector / issuer / bond.

        Attribution is by covariance with the total (Euler decomposition), so the three
        parts sum exactly to the variance.
        """
        ph, i, j = self._ph(b)
        var = float(ph[0] + ph[i] + ph[j])
        mean = float(self.x[0] + self.x[i] + self.x[j])
        return mean, var, float(ph[0]), float(ph[i]), float(ph[j])

    def update(self, b: int, y: float, r: float) -> None:
        ph, i, j = self._ph(b)
        s = ph[0] + ph[i] + ph[j] + r
        innov = y - (self.x[0] + self.x[i] + self.x[j])
        self.x += ph * (innov / s)
        self.p -= np.outer(ph, ph) / s
        self.p = 0.5 * (self.p + self.p.T)
        self._log_factor()


@dataclass(frozen=True)
class FilterRun:
    predictions: pl.DataFrame
    """One row per trade processed: the estimate *before* that trade was seen."""
    snapshots: pl.DataFrame
    """End-of-day estimates for every live bond on each snapshot date."""
    loglik: float
    n_gated: int
    n_regime: int


def run_kalman(
    obs: pl.DataFrame,
    bf: BondFrame,
    prior_mean: FloatArray,
    v0: float,
    params: KalmanParams,
    start: np.datetime64,
    snapshot_dates: DateArray | None = None,
) -> FilterRun:
    """Filter all trades from ``start`` onward. Earlier trades only set recency history."""
    start_day = int(busday(start))
    sectors = {
        sec: _Sector.create(
            np.array([i for i, s in enumerate(bf.sector) if s == sec], dtype=np.int64),
            bf,
            prior_mean,
            v0,
            params,
            start_day,
        )
        for sec in sorted(set(bf.sector))
    }

    obs = obs.sort("trade_date", "source_row")
    days = busday(obs["trade_date"].to_numpy().astype("datetime64[D]"))
    rows = np.array([bf.index[b] for b in obs["bond_id"].to_list()], dtype=np.int64)
    spread = obs["spread_bps"].to_numpy()
    notional = obs["notional_cr"].to_numpy()
    marketable = obs["is_marketable"].to_numpy()
    source = obs["source_row"].to_numpy()

    rec = _Recency(bf)
    hist = days < start_day
    for d, r in zip(days[hist], rows[hist], strict=True):
        rec.traded(int(r), int(d), sectors[bf.sector[r]])

    snap_lookup: dict[int, np.datetime64] = {}
    if snapshot_dates is not None:
        sd = np.asarray(snapshot_dates, dtype="datetime64[D]")
        snap_lookup = dict(zip(busday(sd).tolist(), sd, strict=True))
    snap_days = sorted(d for d in snap_lookup if d >= start_day)

    pred: list[tuple[object, ...]] = []
    snaps: list[tuple[object, ...]] = []
    loglik, n_gated, n_regime = 0.0, 0, 0
    live = np.flatnonzero(~hist)
    t_i = s_i = 0
    while t_i < len(live) or s_i < len(snap_days):
        next_trade = int(days[live[t_i]]) if t_i < len(live) else np.iinfo(np.int64).max
        if s_i < len(snap_days) and snap_days[s_i] < next_trade:
            _snapshot(sectors, bf, snap_days[s_i], snap_lookup, rec, params, snaps)
            s_i += 1
            continue
        k = live[t_i]
        t_i += 1
        day, b = int(days[k]), int(rows[k])
        g = sectors[bf.sector[b]]
        g.predict_to(day, params)
        mean, var, c_f, c_i, c_b = g.moments(b)
        r = params.obs_var(float(notional[k]), bool(marketable[k]))
        innov = float(spread[k]) - mean
        s = var + r
        z = innov / math.sqrt(s)
        gated = regime = False
        if abs(z) > params.gate_z:
            gated, regime = _gate(g, b, bf.issuer[b], day, innov, params)
        if not gated:
            g.update(b, float(spread[k]), r)
        loglik += -0.5 * (math.log(2 * math.pi * s) + min(z * z, params.gate_z**2))
        n_gated += gated
        n_regime += regime
        pred.append((
            int(source[k]), b, float(spread[k]), float(notional[k]), bool(marketable[k]),
            mean, var, c_f, c_i, c_b, r, z, gated, regime, *rec.features(b, day, g),
        ))  # fmt: skip
        rec.traded(b, day, g)
    for d in snap_days[s_i:]:
        _snapshot(sectors, bf, d, snap_lookup, rec, params, snaps)

    return FilterRun(
        predictions=_frame(pred, _PRED_COLS, bf),
        snapshots=_frame(snaps, _SNAP_COLS, bf),
        loglik=loglik,
        n_gated=n_gated,
        n_regime=n_regime,
    )


def _gate(
    g: _Sector, b: int, issuer: str, day: int, innov: float, prm: KalmanParams
) -> tuple[bool, bool]:
    """Decide whether a large surprise is a bad print (gated) or a genuine move (regime)."""
    sign = 1 if innov > 0 else -1
    g.suspicious = [e for e in g.suspicious if day - e[0] <= prm.regime_window]
    same_issuer = [e for e in g.suspicious if e[1] == sign and e[3] == issuer]
    other_issuer = [e for e in g.suspicious if e[1] == sign and e[3] != issuer]
    if same_issuer:  # issuer repriced (e.g. downgrade): let the issuer level move
        i, _ = g.slot[b]
        g.p[i, i] += innov * innov
        used = same_issuer
    elif other_issuer:  # sector repriced: let the shared factor move
        g.p[0, 0] += innov * innov
        used = other_issuer
    else:
        g.suspicious.append((day, sign, b, issuer))
        return True, False
    g.suspicious = [e for e in g.suspicious if e not in used]
    return False, True


@dataclass
class _Recency:
    """Business days since the last trade in the bond, its issuer and its sector."""

    bf: BondFrame
    own: IntArray = field(init=False)
    issuer: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.own = np.full(self.bf.n, -NEVER, dtype=np.int64)

    def traded(self, b: int, day: int, g: _Sector) -> None:
        self.own[b] = day
        self.issuer[self.bf.issuer[b]] = day
        g.last_day = day

    def features(self, b: int, day: int, g: _Sector) -> tuple[int, int, int, float]:
        return (
            day - int(self.own[b]),
            day - self.issuer.get(self.bf.issuer[b], -NEVER),
            day - g.last_day,
            g.factor_move(20),
        )


_STATE_COLS = ("mean", "var_state", "var_sector", "var_issuer", "var_bond")
_RECENCY_COLS = ("days_own", "days_issuer", "days_sector", "factor_move_20d")
_PRED_COLS = (
    "source_row", "_b", "spread_bps", "notional_cr", "is_marketable",
    *_STATE_COLS, "obs_var", "z", "gated", "regime", *_RECENCY_COLS,
)  # fmt: skip
_SNAP_COLS = ("date", "_b", *_STATE_COLS, *_RECENCY_COLS)


def _snapshot(
    sectors: dict[str, _Sector],
    bf: BondFrame,
    day: int,
    lookup: dict[int, np.datetime64],
    rec: _Recency,
    params: KalmanParams,
    out: list[tuple[object, ...]],
) -> None:
    d = lookup[day]
    for g in sectors.values():
        g.predict_to(day, params)
        for b in g.members:
            if bf.issue[b] <= d < bf.maturity[b]:
                out.append((d, int(b), *g.moments(int(b)), *rec.features(int(b), day, g)))


def _frame(rows: list[tuple[object, ...]], cols: Sequence[str], bf: BondFrame) -> pl.DataFrame:
    schema = [c for c in cols if c != "_b"]
    extra = ["bond_id", "sector", "issuer_id", "rating_notch", "log_size"]
    if not rows:
        return pl.DataFrame(schema=schema + extra)
    df = pl.DataFrame(rows, schema=list(cols), orient="row")
    b = df["_b"].to_numpy()
    return df.drop("_b").with_columns(
        pl.Series("bond_id", [bf.ids[i] for i in b]),
        pl.Series("sector", [bf.sector[i] for i in b]),
        pl.Series("issuer_id", [bf.issuer[i] for i in b]),
        pl.Series("rating_notch", bf.notch[b]),
        pl.Series("log_size", bf.log_size[b]),
    )


def tune(
    obs: pl.DataFrame,
    bf: BondFrame,
    prior_mean: FloatArray,
    v0: float,
    start: np.datetime64,
    base: KalmanParams | None = None,
) -> tuple[KalmanParams, list[dict[str, float]]]:
    """Choose noise levels by maximum likelihood on the given (training) trades.

    The filter gives the exact likelihood of each trade given everything before it
    (prediction-error decomposition), so parameters are learned from the data, not
    hard-coded. Search: a 3×3 grid over sector and trade noise, then mean-reversion
    speed, then the issuer/bond variance split.
    """
    base = base or KalmanParams()
    cache: dict[KalmanParams, float] = {}

    def score(p: KalmanParams) -> float:
        if p not in cache:
            cache[p] = run_kalman(obs, bf, prior_mean, v0, p, start).loglik
        return cache[p]

    grid = [
        replace(base, q_factor=base.q_factor * qf, r_base=base.r_base * rs, r_size=base.r_size * rs)
        for qf, rs in product((0.25, 1.0, 4.0), (0.25, 1.0, 4.0))
    ]
    best = max(grid, key=score)
    best = max((replace(best, tau_days=t) for t in (60.0, 250.0, 1000.0)), key=score)
    best = max((replace(best, issuer_share=s) for s in (0.3, 0.6, 0.85)), key=score)
    trials = [
        {"q_factor": p.q_factor, "r_base": p.r_base, "r_size": p.r_size, "tau_days": p.tau_days,
         "issuer_share": p.issuer_share, "loglik": ll}
        for p, ll in cache.items()
    ]  # fmt: skip
    return best, trials
