# bondval: Illiquid Bond Valuation with Calibrated Uncertainty

**Yubi Engineering Campus Challenge: Problem 2, Illiquid Asset Valuation & Uncertainty Calibration**

Prices fixed-income instruments that rarely trade. For each bond it gives a point estimate
**and** prediction intervals whose stated confidence holds empirically, per segment and through
market regime shifts.

## Quick start

```bash
make run          # builds the pinned Docker image and runs the full pipeline → ./out
```

Requirements: Docker and GNU Make. A cold build plus run currently takes about 70 s, within
the 3-minute limit.

| Command | What it does |
|---|---|
| `make run` | Evaluator entry point: Docker build, then the end-to-end pipeline |
| `make run SEED=7` | Same, with a different master seed |
| `make docker-test` | Full test suite inside the pinned container |
| `make setup` | Local virtualenv, installed exactly from `uv.lock` (needs [uv](https://docs.astral.sh/uv/)) |
| `make test` / `make test-all` | Fast tests / full suite with coverage |
| `make check` | Lint, strict type check and tests (what CI runs) |
| `make local-run` | Run the pipeline without Docker |

## Architecture

```
market data ─▶ contracts ─▶ curve ─▶ observed spreads ─┬─▶ models: peer prior ─────┐
 (simulated     (validated   (G-sec                    ├─▶ models: Kalman staleness ┼─▶ spread + σ
  or real)       schemas)     curve fit)               └─▶ models: GBM residual ───┘
                                                                                     │
          report ◀── evaluation ◀── pricing (spread → ₹ price) ◀── calibration ◀────┘
                                                                  (conformal, Mondrian, ACI,
                                                                   OOD guard)
```

We model the **credit spread** over the government curve, not the price. Spreads are
comparable across bonds and move slowly; an exact, deterministic pricing engine then turns
the spread back into a price.

## Repository layout

```
src/bondval/
├── contracts/    typed input/output schemas; invariants enforced at construction
├── pricing/      day counts, schedules, accrued, price↔yield            (Phase 1)
├── curve/        G-sec benchmark curve fitting                          (Phase 2)
├── market_sim/   seeded synthetic market + stress regimes               (Phase 2)
├── models/       spread estimators                                      (Phase 3)
├── calibration/  conformal / Mondrian / ACI / OOD guard                 (Phase 4)
├── evaluation/   baselines + proper scoring rules                       (Phase 5)
├── report/       static HTML report                                     (Phase 5)
├── config.py     frozen run config + independent seeded RNG streams
├── errors.py     typed domain errors
└── cli.py        `bondval run | version`
tests/
├── unit/         component tests + property-based tests (Hypothesis)
└── e2e/          CLI end-to-end
```

## Reproducibility

- Python dependencies are pinned exactly in `pyproject.toml`, and every transitive dependency
  is hash-locked in `uv.lock`. Installs use `--frozen`, which fails rather than re-resolving.
- Docker base images are pinned by digest; the one system package (`libgomp1`) is version-pinned.
- Each run writes `out/run_manifest.json` (code version, library versions, config, seed).
- Randomness comes only from `config.make_rng(seed, stream)`: independent, seeded streams
  per component.

## Pricing engine (Phase 1)

- **Conventions:** ACT/ACT-ICMA, ACT/365F, ACT/360 and 30/360 Bond Basis. Annual, semiannual,
  quarterly and monthly coupons. Backward schedule generation with short first stubs and
  end-of-month rolling.
- **Outputs:** clean and dirty price, accrued interest, yield to maturity (compounded at the
  coupon frequency), modified duration and convexity. Duration and convexity are analytic.
- **Verified:** parity with QuantLib to ~1e-10 on 1,000 random bonds per test run (20,000 in a
  one-off stress run). Property tests cover monotonicity, convexity, price↔yield round trips,
  finite-difference derivatives and accrued-interest bounds.
- **Speed:** a `BondBook` compiles term sheets once into padded NumPy matrices. Pricing then
  splits into a settlement-dependent precompute and a yield-dependent hot loop that the
  solver reuses. On a laptop CPU with about 6.8k bonds: **≈64k bonds/s** for price, duration
  and convexity, **≈30k bonds/s** for the yield solve. That's about 28× faster than pricing
  one bond at a time.
- **Known simplifications:** unadjusted dates (no holiday calendar) and no ex-coupon/record-date
  handling.

## Data conventions

Rates are decimal fractions (8.5% = `0.085`). Prices are per 100 of face value; "clean"
excludes accrued interest. Spreads are in basis points only at the output boundary. Ratings use
the Indian agency scale (AAA … D).

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Scaffold, pinned build, Docker, CI, data contracts | ✅ done |
| 1 | Pricing engine + QuantLib parity | ✅ done |
| 2 | Market simulator + curve fitting | ⏳ |
| 3 | Spread models | ⏳ |
| 4 | Calibration layer | ⏳ |
| 5 | Evaluation + report | ⏳ |
| 6 | Docs + freeze | ⏳ |
