"""Daily G-sec benchmark curves with a safe fallback chain and no look-ahead.

Per observation date, try in order and keep the first that passes sanity checks:

    1. NSS            (needs ≥ 6 points)  smooth, standard
    2. Nelson-Siegel  (needs ≥ 4 points)  fewer parameters, more robust
    3. linear         (needs ≥ 2 points)  interpolates the actual quotes, flat beyond them
    4. no curve that day: queries use the most recent earlier curve, at most
       ``max_stale_days`` old. A curve from a later date is never used.

Sanity check for parametric fits: RMSE ≤ 10 bp, and the fitted curve stays within
2 percentage points of the observed range at every tenor (no wild wiggles).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from credence.curve import nss
from credence.errors import ContractViolation

FloatArray = NDArray[np.float64]

MAX_FIT_RMSE = 0.0010  # 10 bp
_CHECK_TENORS = np.geomspace(0.1, 40.0, 60)


def convert_compounding(y: FloatArray, from_freq: int, to_freq: FloatArray) -> FloatArray:
    """Re-express a yield compounded ``from_freq`` times a year at ``to_freq``.

    Indian G-sec yields are semiannual; an annual-coupon corporate bond's yield is
    annual. Comparing them without conversion creates a fake spread of a few bp.
    """
    result: FloatArray = to_freq * ((1.0 + y / from_freq) ** (from_freq / to_freq) - 1.0)
    return result


def _plausible(params: FloatArray, y: FloatArray) -> bool:
    fitted = nss.nss_yield(_CHECK_TENORS, params)
    lo, hi = y.min() - 0.02, y.max() + 0.02
    return bool(np.isfinite(fitted).all() and fitted.min() >= lo and fitted.max() <= hi)


@dataclass(frozen=True)
class CurveSet:
    dates: NDArray[np.datetime64]  # (D,) sorted observation dates that have a curve
    method: tuple[str, ...]  # (D,) "nss" | "ns" | "linear"
    params: FloatArray  # (D, 6) NSS params; NaN for linear days
    rmse: FloatArray  # (D,) in-sample fit error (decimal)
    n_points: NDArray[np.int64]  # (D,)
    points: dict[int, tuple[FloatArray, FloatArray]]  # raw quotes for linear days
    compounding: int
    max_stale_days: int

    @classmethod
    def fit(cls, curve: pl.DataFrame, *, compounding: int = 2, max_stale_days: int = 5) -> CurveSet:
        dates: list[object] = []
        methods: list[str] = []
        params: list[FloatArray] = []
        rmses: list[float] = []
        counts: list[int] = []
        points: dict[int, tuple[FloatArray, FloatArray]] = {}
        for (d,), grp in curve.sort("obs_date", "tenor_years").group_by(
            "obs_date", maintain_order=True
        ):
            t = grp["tenor_years"].to_numpy().astype(np.float64)
            y = grp["yield_rate"].to_numpy().astype(np.float64)
            method, p, rmse = _fit_day(t, y)
            if method is None:
                continue  # < 2 points: no curve; the as-of lookup carries forward
            if method == "linear":
                points[len(dates)] = (t, y)
            dates.append(d)
            methods.append(method)
            params.append(p)
            rmses.append(rmse)
            counts.append(len(t))
        if not dates:
            raise ContractViolation(
                "gsec_curve: no date has at least 2 tenors, so no benchmark curve can be built. "
                "Provide several tenors per date (ideally 6 or more, e.g. 0.5y to 30y)."
            )
        return cls(
            dates=np.array(dates, dtype="datetime64[D]"),
            method=tuple(methods),
            params=np.array(params),
            rmse=np.array(rmses),
            n_points=np.array(counts, dtype=np.int64),
            points=points,
            compounding=compounding,
            max_stale_days=max_stale_days,
        )

    def curve_index(self, on: NDArray[np.datetime64]) -> NDArray[np.int64]:
        """Index of the curve to use for each query date, or -1 if none is fresh enough.

        Strictly as-of: the latest curve dated on or before the query date.
        """
        idx = np.searchsorted(self.dates, on, side="right") - 1
        safe = np.maximum(idx, 0)
        age = (on - self.dates[safe]).astype(np.int64)
        ok = (idx >= 0) & (age <= self.max_stale_days)
        return np.where(ok, idx, -1).astype(np.int64)

    def yields(
        self,
        on: NDArray[np.datetime64],
        tenor: FloatArray,
        to_frequency: FloatArray | None = None,
    ) -> FloatArray:
        """Benchmark yield per (date, tenor). NaN where no curve is fresh enough.

        If ``to_frequency`` is given, yields are converted to that compounding
        (e.g. each bond's own coupon frequency) so spreads compare like with like.
        """
        on = np.asarray(on, dtype="datetime64[D]")
        tenor = np.asarray(tenor, dtype=np.float64)
        idx = self.curve_index(on)
        out = np.full(on.shape, np.nan)
        has = idx >= 0
        out[has] = nss.nss_yield(tenor[has], self.params[idx[has]])
        for i in np.unique(idx[has]):
            if self.method[i] == "linear":
                m = idx == i
                t, y = self.points[int(i)]
                out[m] = np.interp(tenor[m], t, y)  # flat beyond the quoted range
        if to_frequency is not None:
            out = convert_compounding(out, self.compounding, np.asarray(to_frequency, float))
        return out

    def diagnostics(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "obs_date": self.dates,
                "method": list(self.method),
                "n_points": self.n_points,
                "rmse_bps": self.rmse * 1e4,
            }
        )


def _fit_day(t: FloatArray, y: FloatArray) -> tuple[str | None, FloatArray, float]:
    nan_params = np.full(6, np.nan)
    for method, min_pts, svensson in (("nss", 6, True), ("ns", 4, False)):
        if len(t) >= min_pts:
            p, rmse = nss.fit(t, y, svensson=svensson)
            if rmse <= MAX_FIT_RMSE and _plausible(p, y):
                return method, p, rmse
    if len(t) >= 2:
        return "linear", nan_params, 0.0
    return None, nan_params, float("nan")
