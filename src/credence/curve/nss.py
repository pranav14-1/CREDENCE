"""Nelson-Siegel-Svensson (NSS) yield-curve model.

NSS describes the whole yield curve with six numbers:

    y(T) = b0                                   long-run level
         + b1 · L(T, tau1)                      slope (short end vs long end)
         + b2 · [L(T, tau1) − e^(−T/tau1)]      first hump
         + b3 · [L(T, tau2) − e^(−T/tau2)]      second hump
    where L(T, tau) = (1 − e^(−T/tau)) / (T/tau)

It is the standard parametric curve family used by central banks for government
yield curves.

Fitting: for fixed decay rates (tau1, tau2) the model is *linear* in b0..b3. So we
search a fixed grid of tau pairs and solve each with least squares, all pairs at once
as a batched 4x4 linear solve. This is deterministic and needs no starting guess. A
nonlinear optimizer would be faster to write but can return different local optima
for nearly identical inputs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

TAU1_GRID = np.geomspace(0.25, 6.0, 14)
TAU2_GRID = np.geomspace(2.0, 30.0, 14)
_RIDGE = 1e-10


def _slope_loading(t: FloatArray, tau: FloatArray) -> FloatArray:
    x = t / tau
    return np.where(x < 1e-8, 1.0 - x / 2.0, -np.expm1(-x) / np.maximum(x, 1e-300))


def nss_basis(t: FloatArray, tau1: FloatArray, tau2: FloatArray) -> FloatArray:
    """Design matrix, shape ``broadcast(t, tau1, tau2) + (4,)``."""
    l1 = _slope_loading(t, tau1)
    l2 = _slope_loading(t, tau2)
    return np.stack([np.ones_like(l1), l1, l1 - np.exp(-t / tau1), l2 - np.exp(-t / tau2)], axis=-1)


def nss_yield(t: FloatArray, params: FloatArray) -> FloatArray:
    """Evaluate NSS. ``params[..., :]`` = (b0, b1, b2, b3, tau1, tau2), broadcast with ``t``."""
    basis = nss_basis(t, params[..., 4], params[..., 5])
    result: FloatArray = (basis * params[..., :4]).sum(axis=-1)
    return result


def _tau_pairs(svensson: bool) -> FloatArray:
    if not svensson:
        # Plain Nelson-Siegel: the 4th factor is switched off (b3 forced to 0 below).
        return np.stack([TAU1_GRID, np.full_like(TAU1_GRID, 10.0)], axis=1)
    t1, t2 = np.meshgrid(TAU1_GRID, TAU2_GRID, indexing="ij")
    keep = t2 >= 1.5 * t1  # distinct humps; equal taus make the factors collinear
    return np.stack([t1[keep], t2[keep]], axis=1)


def fit(t: FloatArray, y: FloatArray, *, svensson: bool = True) -> tuple[FloatArray, float]:
    """Best fit over the tau grid. Returns (params[6], rmse)."""
    taus = _tau_pairs(svensson)  # (G, 2)
    x = nss_basis(t[None, :], taus[:, :1], taus[:, 1:2])  # (G, n, 4)
    if not svensson:
        x = x[..., :3]
    k = x.shape[-1]
    xt = np.swapaxes(x, 1, 2)
    a = xt @ x + _RIDGE * np.eye(k)
    b = xt @ y[:, None]
    beta = np.linalg.solve(a, b)[..., 0]  # (G, k)
    resid = (x @ beta[..., None])[..., 0] - y[None, :]
    sse = (resid**2).sum(axis=1)
    g = int(np.argmin(sse))
    coeffs = np.zeros(4)
    coeffs[:k] = beta[g]
    params = np.concatenate([coeffs, taus[g]])
    return params, float(np.sqrt(sse[g] / len(t)))
