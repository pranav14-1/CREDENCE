"""Online conformal prediction: ranges sized by the model's own recent mistakes.

For every trade the model has already made a forecast *before* seeing it. The
normalized miss

    score = |traded spread − forecast| / scale,    scale = √(state variance + trade noise)

says how wrong the model was relative to how wrong it expected to be. A 90 % range
is then  forecast ± q · scale,  where q is the 90th percentile of past scores. This is
*split conformal prediction*: it holds whatever the model's errors look like, as long
as the recent past resembles the near future.

Two refinements keep that true for illiquid credit:

* **Per-group (Mondrian) quantiles.** A bond valued from its own trade yesterday and a
  bond valued from its sector alone are not equally predictable. Each evidence group
  (traded / issuer / sector / matrix) gets its own quantile, falling back to the pooled
  quantile until the group has ``min_group`` scores.
* **Adaptive conformal inference** (Gibbs & Candès, 2021). After every scored trade the
  working miss-rate is nudged:  α ← α + γ·(α_target − miss). A run of misses after a
  shock widens the ranges within days, and they narrow again once the market calms.
  Rolling windows let old calm-period scores age out.

Strictly causal: trades on day *t* are judged with scores from days before *t* only.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from credence.models.bondframe import FloatArray


@dataclass(frozen=True, slots=True)
class ConformalConfig:
    levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    gamma: float = 0.005
    """ACI step size; 0.005 is the value recommended by Gibbs & Candès."""
    window: int = 1_000
    """Most recent scores kept in the pooled window."""
    group_window: int = 400
    min_group: int = 50
    """Scores a group needs before it gets its own quantile."""
    min_scores: int = 30
    """Below this many scores in total, no calibrated range is available yet."""
    alpha_bounds: tuple[float, float] = (0.25, 2.0)
    """Working α is kept within these multiples of the target, so one burst of misses
    cannot produce an infinite range and a calm spell cannot shrink it to nothing."""


def conformal_quantile(sorted_scores: FloatArray, alpha: float) -> float:
    """Finite-sample conformal quantile: the ⌈(n+1)(1−α)⌉-th smallest score.

    If that rank exceeds n (too few scores for the requested level), the largest
    score is used, a documented and conservative-as-possible cap.
    """
    n = len(sorted_scores)
    if n == 0:
        return math.nan
    k = math.ceil((n + 1) * (1.0 - alpha))
    return float(sorted_scores[min(max(k, 1), n) - 1])


@dataclass
class OnlineConformal:
    """Rolling Mondrian conformal predictor with adaptive α, one α per level."""

    cfg: ConformalConfig = field(default_factory=ConformalConfig)
    pooled: deque[float] = field(init=False)
    groups: dict[str, deque[float]] = field(default_factory=dict)
    alpha: FloatArray = field(init=False)
    _cache: dict[str, FloatArray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pooled = deque(maxlen=self.cfg.window)
        self.alpha = 1.0 - np.asarray(self.cfg.levels, dtype=np.float64)

    @property
    def target(self) -> FloatArray:
        return 1.0 - np.asarray(self.cfg.levels, dtype=np.float64)

    @property
    def n_scores(self) -> int:
        return len(self.pooled)

    def _sorted(self, group: str) -> tuple[FloatArray, bool]:
        """Scores for ``group`` (own if enough, else pooled), sorted; and whether own."""
        own = self.groups.get(group)
        src, key = (own, f"group:{group}") if own and len(own) >= self.cfg.min_group else (
            self.pooled, "pooled")  # fmt: skip
        if key not in self._cache:
            self._cache[key] = np.sort(np.array(src, dtype=np.float64))
        return self._cache[key], src is own

    def quantiles(self, group: str) -> tuple[FloatArray, bool]:
        """Score multipliers q per level (nested: non-decreasing in level), and own-group flag.

        NaN while fewer than ``min_scores`` scores exist.
        """
        if self.n_scores < self.cfg.min_scores:
            return np.full(len(self.alpha), np.nan), False
        scores, own = self._sorted(group)
        lo, hi = self.cfg.alpha_bounds
        a = np.clip(self.alpha, self.target * lo, np.minimum(self.target * hi, 0.99))
        q = np.array([conformal_quantile(scores, float(x)) for x in a])
        return np.maximum.accumulate(q), own  # a 95 % range always contains the 90 % one

    def update(self, group: str, score: float, q_used: FloatArray) -> None:
        """Record one scored trade. ``q_used`` are the multipliers it was judged with."""
        if np.isfinite(q_used).all():
            miss = (score > q_used).astype(np.float64)
            self.alpha = self.alpha + self.cfg.gamma * (self.target - miss)
        self.pooled.append(score)
        self.groups.setdefault(group, deque(maxlen=self.cfg.group_window)).append(score)
        self._cache.clear()


@dataclass(frozen=True)
class ConformalRun:
    q: FloatArray
    """(n_trades, n_levels) multipliers each trade was judged with (NaN: not yet calibrated)."""
    own_group: np.ndarray
    predictor: OnlineConformal
    """State after the last day: used for today's valuations."""


def run_online(
    days: np.ndarray, groups: list[str], scores: FloatArray, cfg: ConformalConfig
) -> ConformalRun:
    """Score trades day by day. Inputs must be sorted by day.

    All trades of one day are judged with the state from the end of the previous day,
    then the day's scores are added in order.
    """
    if len(days) and np.any(np.diff(days.astype(np.int64)) < 0):
        raise ValueError("trades must be sorted by day")
    pred = OnlineConformal(cfg)
    n, k = len(scores), len(cfg.levels)
    q = np.full((n, k), np.nan)
    own = np.zeros(n, dtype=bool)
    if n == 0:  # nothing to score yet: every later range uses the cold-start fallback
        return ConformalRun(q=q, own_group=own, predictor=pred)
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends, strict=True):
        for i in range(s, e):
            q[i], own[i] = pred.quantiles(groups[i])
        for i in range(s, e):
            pred.update(groups[i], float(scores[i]), q[i])
    return ConformalRun(q=q, own_group=own, predictor=pred)
