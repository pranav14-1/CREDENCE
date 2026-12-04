"""Helper A, the peer model: what do *similar* bonds pay? (matrix pricing)

This is the "similar issuers" step of the AMFI valuation waterfall, and the standard
fallback when a bond has no usable trades. It gives every bond a starting estimate,
including bonds that have never traded.

    spread ≈ intercept + sector effect + rating steps + tenor curve
             + size effect + age effect + issuer effect (shrunk)

Design choices:

* **Rating monotonicity is enforced.** The rating enters as cumulative steps
  1[notch ≥ k] whose coefficients are constrained ≥ 0 (bounded least squares), so a
  worse rating can never be predicted a tighter spread, even on thin data.
* **Issuer effects are shrunk** toward zero by n / (n + k): an issuer with one trade
  borrows most of its estimate from its peers (partial pooling).
* **Robust fit:** fit, drop residuals beyond 4 robust standard deviations, refit.
* **Small ridge penalty:** keeps sector dummies stable when a sector has few trades.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import lsq_linear

from credence.models.bondframe import BondFrame, DateArray, FloatArray, IntArray

TENOR_KNOTS = (1.0, 3.0, 5.0, 10.0)
RIDGE = 1.0
ISSUER_SHRINK_K = 3.0
NON_MARKETABLE_WEIGHT = 0.5


@dataclass(frozen=True)
class PeerModel:
    sectors: tuple[str, ...]
    max_notch: int
    coef: FloatArray
    issuer_effect: dict[str, float]
    resid_var: float
    """Robust residual variance (bp²): the uncertainty of a pure matrix estimate."""
    n_obs: int

    def _design(self, sector: tuple[str, ...] | list[str], notch: IntArray, tenor: FloatArray,
                log_size: FloatArray, age: FloatArray) -> FloatArray:  # fmt: skip
        n = len(notch)
        cols = [np.ones(n)]
        cols += [np.array([s == sec for s in sector], dtype=float) for sec in self.sectors]
        cols += [(notch >= k).astype(float) for k in range(1, self.max_notch + 1)]
        t = np.clip(tenor, 0.0, 40.0)
        cols += [t] + [np.maximum(t - k, 0.0) for k in TENOR_KNOTS]
        cols += [log_size - np.log(300.0), age]
        return np.column_stack(cols)

    def _rating_cols(self) -> slice:
        start = 1 + len(self.sectors)
        return slice(start, start + self.max_notch)

    @classmethod
    def fit(cls, obs: pl.DataFrame, bf: BondFrame) -> PeerModel:
        """Fit on observed trades (only those up to the as-of date should be passed in)."""
        if obs.is_empty():
            raise ValueError("peer model needs at least one observed trade")
        rows = np.array([bf.index[b] for b in obs["bond_id"].to_list()], dtype=np.int64)
        on = obs["trade_date"].to_numpy().astype("datetime64[D]")
        y = obs["spread_bps"].to_numpy()
        w = np.where(obs["is_marketable"].to_numpy(), 1.0, NON_MARKETABLE_WEIGHT)
        shell = cls(
            sectors=tuple(sorted(set(bf.sector))),
            max_notch=int(bf.notch.max()),
            coef=np.empty(0),
            issuer_effect={},
            resid_var=0.0,
            n_obs=0,
        )
        x = shell._design([bf.sector[r] for r in rows], bf.notch[rows], bf.tenor(rows, on),
                          bf.log_size[rows], bf.age(rows, on))  # fmt: skip

        keep = np.ones(len(y), dtype=bool)
        for _ in range(2):  # fit, drop gross outliers, refit
            coef = shell._solve(x[keep], y[keep], w[keep])
            resid = y - x @ coef
            mad = float(np.median(np.abs(resid[keep] - np.median(resid[keep]))))
            keep = np.abs(resid) <= 4 * max(1.4826 * mad, 5.0)

        # Sequential sums (bincount), not a parallel group-by: the result must not depend
        # on thread scheduling, or reruns would differ in the last bits.
        issuer = np.array([bf.issuer[r] for r in rows])
        names, inv = np.unique(issuer[keep], return_inverse=True)
        cnt = np.bincount(inv)
        mean = np.bincount(inv, weights=resid[keep]) / cnt
        shrunk = mean * cnt / (cnt + ISSUER_SHRINK_K)
        effects = {str(n): float(e) for n, e in zip(names, shrunk, strict=True)}
        adj = resid[keep] - shrunk[inv]
        mad = float(np.median(np.abs(adj - np.median(adj))))
        return cls(
            sectors=shell.sectors,
            max_notch=shell.max_notch,
            coef=coef,
            issuer_effect=effects,
            resid_var=max((1.4826 * mad) ** 2, 25.0),
            n_obs=int(keep.sum()),
        )

    def _solve(self, x: FloatArray, y: FloatArray, w: FloatArray) -> FloatArray:
        sw = np.sqrt(w)[:, None]
        p = x.shape[1]
        ridge = np.sqrt(RIDGE) * np.eye(p)[1:]  # no penalty on the intercept
        a = np.vstack([x * sw, ridge])
        b = np.concatenate([y * sw[:, 0], np.zeros(p - 1)])
        lb = np.full(p, -np.inf)
        lb[self._rating_cols()] = 0.0  # worse rating ⇒ spread never tighter
        return np.asarray(lsq_linear(a, b, bounds=(lb, np.full(p, np.inf)), method="bvls").x)

    def predict(self, bf: BondFrame, rows: IntArray, on: DateArray) -> FloatArray:
        """Matrix spread (bp) for bonds ``rows`` on dates ``on``."""
        x = self._design([bf.sector[r] for r in rows], bf.notch[rows], bf.tenor(rows, on),
                         bf.log_size[rows], bf.age(rows, on))  # fmt: skip
        iss = np.array([self.issuer_effect.get(bf.issuer[r], 0.0) for r in rows])
        result: FloatArray = x @ self.coef + iss
        return result
