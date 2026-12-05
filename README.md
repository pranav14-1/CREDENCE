# CREDENCE

**Fair prices for bonds that rarely trade, with a confidence range you can actually trust.**

*Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration*

Most Indian corporate bonds go weeks or months without a trade, yet they still have to be valued
every day for portfolios, fund NAVs and client quotes. CREDENCE estimates a fair price for each
bond from the evidence that does exist: the government yield curve, the bond's own past trades,
and how similar bonds have moved since. Every price comes with a range ("90% sure a trade today
would print between ₹97.10 and ₹99.60") that is tested to be right as often as it claims, including
through market shocks.

---

## At a glance

| | |
|---|---|
| **Pricing accuracy** | Matches QuantLib, the industry-standard library, on **20,000 random bonds** to ~10 decimal places |
| **Pricing speed** | **~64,000 bonds/sec** (price + risk), **28× faster** than one-at-a-time pricing |
| **Valuation accuracy** | On unseen later trades, **35% more accurate** than carrying the last trade forward and **59% more** than matrix pricing (19.7 vs 30.3 vs 47.6 bp) |
| **Honest ranges** | Promised 80 / 90 / 95% → delivered **80.9 / 90.0 / 95.0%** on unseen trades. The model's own normal-curve ranges managed only 73 / 81 / 87% |
| **Ranges hold in stress** | 90% range delivered **89.4–90.9% in all 12 markets**; worst single month 84–88%, vs as low as 63% for normal-curve ranges in a liquidity drought |
| **Proper scoring rules** | Interval score (penalises both misses and needless width) beats normal-curve ranges at every level: 90% range **171 vs 182**, 95% range **249 vs 286**; combined weighted interval score **10.5 vs 11.0** |
| **Robust out of sample** | Beats both baselines in **12 of 12** markets (4 stress scenarios × 3 seeds): **32–52% lower error** than the better of the two |
| **End-to-end run** | 674 bonds and 6,575 trades, from raw files to the HTML report, in **~13 seconds**; `make run` ≈ 18 s with a warm image (limit: 3 min) |
| **Spread recovery** | Average error vs. ground truth **−0.4 bp**: no bias. Typical gap ~6 bp, which is the trade noise itself |
| **G-sec curve fit** | **0.7 bp** average error across 492 trading days |
| **Bad-data handling** | 31 planted errors in a messy file: **all 31 caught and explained**, 6,550 good rows still processed |
| **Test suite** | **181 automated tests** (unit, property-based, QuantLib parity, end-to-end), passing locally and in Docker |
| **Reproducibility** | Every dependency pinned and hash-locked. Same seed → byte-identical outputs, report included; every output's SHA-256 recorded in the manifest |

---

## Quick start

```bash
make run                                          # build the pinned image, run everything → ./out
open out/report.html                              # the valuation report (any browser, works offline)
docker run --rm -v "$PWD/out:/app/out" credence:latest price SYN0005B00 --run /app/out   # one bond
```

Needs only Docker and Make. The pipeline itself runs in about 13 seconds. A first-time build
mostly downloads about 110 MB of pinned Python libraries (around a minute on a normal
connection); later builds reuse them and take seconds.

| Command | What it does |
|---|---|
| `make run` | Build and run end to end on a synthetic market |
| `make run SEED=7` | Same, with a different random market |
| `credence price <bond> [--json]` | One bond's valuation card: price, 80/90/95% ranges, evidence, where the uncertainty comes from |
| `make docker-test` | Run the full test suite inside the container |
| `make check` | Lint, strict type checks and tests (the CI gate) |
| `make setup` / `make local-run` | Run without Docker (needs [uv](https://docs.astral.sh/uv/)) |

---

## How it works

```
  Bond list ─┐
  Trades ────┼─▶ 1. Validate ─▶ 2. G-sec curve ─▶ 3. Spreads ─▶ 4. Estimate ─▶ 5. Honest range ─▶ Price + range
  G-sec rates┘     every row      (daily fit)       from trades    (3 models)     (calibrated)      + "why"
```

1. **Validate.** Every input row is checked. Bad rows are set aside with a reason, never silently used.
2. **G-sec curve.** A smooth government yield curve is fitted each day. This is the risk-free baseline.
3. **Spreads.** Each trade is converted into a **credit spread**: the extra yield over the
   government curve. Spreads are comparable across bonds and move slowly, so they are what we model.
4. **Estimate.** Three helpers estimate today's spread, following the AMFI valuation waterfall
   (same bond → same issuer → same sector → matrix):
   - **Similar bonds** (matrix pricing) gives every bond a starting point, even one that has never traded.
   - **A Kalman filter** updates that estimate with each new trade. A trade moves its own bond most,
     sister bonds of the same issuer next, and the rest of the sector a little. The longer a bond
     goes without trading, the wider its uncertainty grows, up to a cap.
   - **An ML correction** (LightGBM) is used only if it beats the filter by at least 2% on held-out
     data; otherwise it is switched off automatically.
5. **Honest range.** Each range is sized from the model's own recent mistakes (conformal
   prediction), so a 90% range really catches about 90% of the next trades:
   - **Per evidence type.** A bond that traded yesterday gets a tighter range than one valued from
     its sector alone; each group is calibrated separately.
   - **Shock-adaptive.** After a run of misses the ranges widen within days, then narrow again
     once markets calm (adaptive conformal inference).
   - **Knows its limits.** A bond unlike anything seen in training (rating or maturity outside the
     traded range, thin sector, no recent trades nearby) gets a wider range and is marked
     **REVIEW** for a human, the valuation-committee route.

An exact pricing engine turns the spread back into a ₹ price.

---

## Key improvements, with measurements

| Area | Before | After | How |
|---|---|---|---|
| **Stale results** | A run whose model step was skipped left the *previous* run's `valuations.csv` beside the new manifest | **Impossible** | Each run first clears every registered output, writes each file atomically (temp file + rename) and records its checksum |
| **Range reliability** | Model's own normal-curve 90% range: 81% hit rate (73% in the worst month) | **90.0%** (86% worst month) | Online conformal calibration per evidence group, with adaptive α after shocks |
| **Accuracy on unseen trades** | Last trade carried forward: 30.3 bp | **19.7 bp** | Kalman filter with sector, issuer and bond layers; adding the issuer layer alone cut error 20.6 → 19.6 bp |
| **Outlier detection** | 18% precision; flagged *genuine* crash trades | **81% precision**, recall 19% → **45%** | Compare each trade with its own bond's nearby trades, not a broad rating group |
| **Pricing throughput** | ~2,300 bonds/sec (one at a time) | **~64,000 bonds/sec** | Term sheets compiled once into arrays; all bonds priced in one pass |
| **Pricing correctness** | — | **0 mismatches in 20,000** QuantLib comparisons | Randomized parity tests across every convention, stub and month-end case |
| **Container system setup** | 10 MB package index + install (~21 s on a slow link) | **137 KB, ~2 s** | One pinned `.deb`, verified by SHA-256 against Debian's signed index |
| **Docker build context** | — | **146 KB** | Allowlist `.dockerignore`: only what the image needs |
| **Rebuild after a docs or code edit** | Re-downloaded all ~110 MB of libraries | **Seconds** (libraries cached) | Dependencies installed from the lockfile alone, before any project files are copied |
| **Bad input** | — | **Row-level quarantine** | Invalid rows go to `rejected_rows.csv` with row number and reason; the run continues |

The outlier fix matters most: the first version would have taught the model to *ignore* a credit
crash. The diagnosis is recorded in [docs/AI_AUDIT_LOG.md](docs/AI_AUDIT_LOG.md).

---

## What you get

| File | For | Contents |
|---|---|---|
| `report.html` | Everyone | Self-contained report: accuracy vs baselines, are the ranges honest, behaviour through a shock, one bond up close, searchable valuation table. Light theme, opens offline |
| `valuations.csv` | Portfolio / risk teams | One row per bond: price, 80/90/95% price ranges, yield, spread, evidence (traded / issuer / sector / matrix), status OK or REVIEW with the reason |
| `run_manifest.json` | Audit | Versions, config, stage timings, results, and the SHA-256 of every input and output file |
| `evaluation.json` | Model validation | Accuracy, coverage, interval scores, calibration curve, monthly coverage, per-evidence results |
| `data_quality.json`, `rejected_rows.csv` | Data owners | Every rejected row with its reason |
| `range_backtest.parquet` | Model validation | Every past forecast, its range and whether the trade landed inside |
| `predictions.parquet`, `valuations.parquet` | Analysts | Full model detail, including the uncertainty breakdown (market / issuer / bond / trade noise) |

---

## Use your own data

No code changes needed:

```bash
credence template ./mydata          # blank CSV templates + a column guide
credence validate --data ./mydata   # checks everything, explains each problem
credence run --data ./mydata        # full pipeline on your data

# with Docker
docker run --rm -v "$PWD/mydata:/data" -v "$PWD/out:/app/out" credence:latest run --data /data
```

- **Three files**, CSV or Parquet: `bonds`, `trades`, `gsec_curve`.
- **Your own format.** An optional `mapping.json` handles different column names (e.g. `ISIN`),
  rates written in percent, and dates like `DD-MM-YYYY`.
- **Clear feedback.** Problems are reported by file, row and reason, e.g.
  `maturity_date: '31-02-2027' is not a valid date in format %d-%m-%Y`.
- **Synthetic and real data share one path.** The built-in simulator writes the same file format
  and is read through the same loader, so every test run also exercises the real-data path.

---

## Built for Indian market rules

| Rule | Source | In CREDENCE |
|---|---|---|
| Corporate bond interest on Actual/Actual; a year containing 29 Feb counts as 366 days | SEBI circulars (2007, 2013; clarified 2016) | Default day count |
| Holiday coupons paid next working day; later coupon dates unchanged | SEBI | Schedules never shift, so accrued interest matches |
| G-sec yields are semiannual | Market convention | Converted before computing any spread. Skipping this adds a fake spread of a few bp |
| Ignore trades below the marketable lot | AMFI waterfall (circular 83/2019-20); CRISIL uses ₹5 cr | Flagged as non-representative (configurable `--min-lot-cr`) |
| Wider outlier bands for illiquid bonds | CRISIL valuation methodology | Bands 1.5× wider for small trades |

---

## Safety by design

- **Never a fake number.** Impossible inputs raise a clear error instead of returning a price.
- **Never peeks at the future.** A missing curve day falls back to the most recent earlier curve,
  at most 5 days old, never a later one. Models learn in time order (warm-up → train → validation
  → test), and every forecast is made before the trade it is scored on.
- **Fallbacks at every layer.**
  - G-sec curve: NSS → Nelson-Siegel → straight-line interpolation → previous day.
  - Yield solver: Newton's method → bisection.
  - Valuation: bond's own trades → issuer → sector → matrix model. Too little data → the model step is
    skipped with a stated reason, and the data checks still complete.
  - ML correction: kept only if it proves itself on held-out data.
  - Ranges: per-group calibration → pooled calibration → conservative wide range + **REVIEW** flag.
    A bond with no fresh G-sec curve gets no price at all, only a REVIEW row with the reason.
- **Honest about uncertainty.** Trades with too few neighbours to judge are marked
  `insufficient` rather than guessed at.
- **Outputs you can trust.** No file from an earlier run survives a new one; no half-written file
  survives a crash; `credence price` refuses result files whose checksum no longer matches the
  manifest.

---

## Realistic test market

`credence simulate` generates a seeded synthetic market: 250 issuers, about 670 bonds and
2 years of data. Ratings are skewed to AAA/AA as in India, bonds trade a median of **7 times in
2 years**, and ratings are quietly downgraded in the background. Four stress scenarios are
included: `calm`, `rate_shock` (+200 bp), `credit_event` (NBFC/HFC +200 bp, IL&FS-style) and
`liquidity_drought`. The hidden true spreads are kept separately and used only for scoring.

---

## Project layout

```
src/credence/
├── contracts/     data schemas; invalid outputs cannot be constructed
├── pricing/       day counts, coupon schedules, price ↔ yield, duration, convexity
├── data/          file format, loader with quarantine, templates
├── curve/         daily G-sec curve with fallback chain
├── market_sim/    synthetic market and stress scenarios
├── observations.py  trades → credit spreads, lot and outlier flags
├── models/        peer (matrix) model, Kalman filter, gated LightGBM, valuations
├── uncertainty/   online conformal ranges, out-of-distribution guard
├── evaluation.py  scoring vs baselines: MAE, interval score, WIS, calibration curve
├── report/        self-contained HTML report
├── artifacts.py   atomic, checksummed outputs
├── pipeline.py    timed end-to-end stages
└── cli.py         credence run | price | simulate | template | validate
tests/             unit · property-based · QuantLib parity · end-to-end
docs/              AI audit log
```

## Status

| Phase | Scope | |
|---|---|---|
| 0 | Reproducible build, Docker, CI, data contracts | ✅ |
| 1 | Pricing engine, verified against QuantLib | ✅ |
| 2 | Data layer, market simulator, G-sec curve, spreads | ✅ |
| 3 | Spread models: similar bonds, Kalman filter, gated LightGBM | ✅ |
| 4 | Calibrated ranges: conformal, per-segment, shock-adaptive | ✅ |
| 5 | Evaluation vs. baselines, HTML report, `credence price` | ✅ |

---

*Conventions:* rates are decimals (8.5% = `0.085`); prices are clean, per ₹100 face value;
spreads are in basis points (1 bp = 0.01%). *Simplifications:* no holiday calendar and no
record-date handling. Both are standard for valuation work.
