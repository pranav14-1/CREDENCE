"""CREDENCE: illiquid bond valuation with calibrated, regime-adaptive uncertainty.

Pipeline (each stage is its own subpackage):

    contracts    -> typed, validated input/output schemas (the data contract)
    pricing      -> deterministic cash-flow / day-count / price<->yield engine
    curve        -> government benchmark yield curve fitting
    market_sim   -> seeded synthetic market generator with stress regimes
    models       -> spread estimators (peer prior, Kalman staleness, GBM residual)
    calibration  -> conformal intervals, per-group coverage, ACI, OOD guard
    evaluation   -> baselines and proper scoring (coverage, CRPS, interval score)
    report       -> static HTML report
"""

__version__ = "0.1.0"
