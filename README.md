# CREDENCE

**Fair prices for bonds that rarely trade, with a confidence range you can actually trust.**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![Tests](https://img.shields.io/badge/tests-182%20passing-2ea44f)
![Coverage](https://img.shields.io/badge/coverage-96%25-2ea44f)
![Types](https://img.shields.io/badge/mypy-strict-1f5fa6)
![Docker](https://img.shields.io/badge/run-one%20command-2496ed)

*Yubi Engineering Campus Challenge · Problem 2: Illiquid Asset Valuation & Uncertainty Calibration*

---

## The problem, in one minute

Most Indian corporate bonds go weeks or months without a single trade. Yet funds, banks and
platforms still have to put a price on them **every day**, for fund NAVs, risk limits and
client quotes. With no recent trade, that price is partly a guess, and a single number hides
how much of a guess it is.

CREDENCE does two things:

1. **Estimates a fair price** for every bond from the evidence that does exist: the government
   yield curve, the bond's own past trades, and how its issuer and sector have moved since.
2. **Says how sure it is**, as a range that is checked to be right as often as it claims:
   *"90% sure a trade today would print between ₹102.28 and ₹103.36."*

When it has too little evidence, it says so and flags the bond for a human, instead of
inventing confidence.

---

## Results at a glance

Measured on **1,063 later trades the model had never seen** (out of sample), in a simulated
Indian market with a mid-period credit crisis. The comparison methods are the two things a
desk would otherwise do: carry the last traded price forward, or price off similar bonds.

| What's measured | CREDENCE | Simple alternative | Improvement |
|---|---|---|---|
| Average pricing error vs. the next trade | **19.7 bp** | 30.3 bp (last trade carried forward) | **35% lower** |
| | | 47.6 bp (similar bonds only) | **59% lower** |
| Average error vs. the hidden *true* value | **16.2 bp** | 27.9 bp (last trade) | **42% lower** |
| Systematic bias | **+0.1 bp** | −4.6 bp / −22.1 bp | effectively unbiased |
| A "90% range" actually contains the trade | **90.0%** | 81.2% (textbook normal-curve range) | promise kept |
| … in the worst single month | **85.7%** | 73.5% | +12 points under stress |
| Interval score, 90% / 95% ranges ¹ | **171 / 249** | 182 / 286 | **6% / 13% better** |
| Robustness: 4 stress scenarios × 3 random markets | **12 of 12 wins** | — | 32–52% lower error than the better baseline |

<sub>1 bp (basis point) = 0.01%. A 20 bp error on a 5-year bond is roughly ₹0.85 per ₹100.
¹ Interval score (Gneiting & Raftery, 2007) rewards narrow ranges only if they still contain
the outcome, so a method cannot win by being over- or under-confident.</sub>

![Report overview: headline numbers and accuracy vs baselines](docs/images/report-overview.png)

---

## Quick start

### 1. What you need

| Tool | Check it's ready | Get it |
|---|---|---|
| **Git** | `git --version` | [git-scm.com](https://git-scm.com/downloads) |
| **Docker**, running | `docker info` (no error) | [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Mac / Windows) or Docker Engine (Linux) |
| **Make** | `make --version` | Pre-installed on Linux and macOS. On Windows use WSL, or the plain Docker commands below |

Nothing else: no Python, no libraries. Everything runs inside a pinned container.

### 2. Get the code and run it (one command)

```bash
git clone https://github.com/pranav14-1/yubi-challenge-pranav.git
cd yubi-challenge-pranav
make run
```

`make run` does everything end to end:

1. **Builds** the Docker image from pinned, hash-checked dependencies. The first time this
   downloads about 125 MB of pinned libraries; later runs reuse them.
2. **Runs** the full pipeline on a freshly simulated market of 674 bonds and 6,575 trades
   (about 13 seconds), printing each stage and a results summary.
3. **Writes** every result to `./out`, including the report.

The first run's time depends mostly on your internet speed: about 1–1.5 minutes on a typical
50 Mbit/s connection (measured 5 minutes on a slow ~5 Mbit/s link, of which 3.5 minutes was the
download). Every later run takes about 10–20 seconds.

### 3. See the results

```bash
xdg-open out/report.html        # the valuation report (macOS: open · Windows: start)
make price BOND=SYN0005B00      # one bond's valuation card in the terminal
```

```
SYN0005B00 · ISS0005 · PSU · AA+ · as of 2026-07-31   ✔ OK
 Price   ₹102.82 clean  (+ accrued 3.83 = 106.65 dirty)   yield 6.26% · spread 49 bp
range        price (₹)  spread (bp)
80%    102.48 – 103.16      26 – 73
90%    102.28 – 103.36      12 – 86
95%    102.12 – 103.53       1 – 97
 Based on its own recent trades; last traded 9 business days ago.
 Uncertainty comes from: market 48% · issuer 16% · bond 11% · trade noise 25%
```

### Without Make (plain Docker)

```bash
docker build -t credence .
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" credence
```

### More commands

| Command | What it does |
|---|---|
| `make run SEED=7` | Same pipeline on a different simulated market (any number) |
| `make price BOND=<id>` | One bond's valuation card in the terminal |
| `make docker-test` | Run all 182 tests inside the container |
| `make check` | Lint, strict type checks and tests (needs [uv](https://docs.astral.sh/uv/) locally) |
| `make help` | List every target |

To run on **your own data** instead of a simulated market, see [Use your own data](#use-your-own-data).

---

## How it works

```
  Bonds ──┐
  Trades ─┼─▶ Validate ─▶ G-sec curve ─▶ Spreads ─▶ Estimate ─▶ Calibrate ─▶ Price + range
  G-secs ─┘   every row    (daily)        per trade   (3 helpers)  ranges        + "why"
```

| Step | In plain words | Under the hood |
|---|---|---|
| **1. Validate** | Check every input row; set bad rows aside with a reason | Typed contracts (pydantic), row-level quarantine, `rejected_rows.csv` |
| **2. Government curve** | Find the risk-free rate for every maturity, every day | Nelson-Siegel-Svensson fit with fallbacks (NS → linear → previous day) |
| **3. Spreads** | Turn each trade's price into "extra yield over government bonds", which is comparable across bonds | Exact yield solver (Newton with bisection fallback), SEBI day counts |
| **4. Estimate** | Combine three helpers, following the AMFI valuation waterfall (own trades → issuer → sector → similar bonds) | **Matrix model** (rating-monotone, issuer-shrunk) gives every bond a prior; **Kalman filter** with sector, issuer and bond layers updates it trade by trade; **LightGBM** correction used *only* if it beats the filter by ≥ 2% on held-out data |
| **5. Calibrate ranges** | Size each range from the model's own recent mistakes, so 90% really means 90% | **Online conformal prediction**, calibrated separately per evidence type, with **adaptive conformal inference** to widen after a shock |
| **6. Price + explain** | Convert back to ₹ prices; say what the estimate rests on; flag bonds needing a human | Exact spread → yield → price mapping; out-of-distribution guard; uncertainty split into market / issuer / bond / trade noise |

**Nothing peeks at the future.** Time is split into warm-up → train → validation → test, and
every forecast is made *before* the trade it is scored against.

### Are the ranges honest?

A range that promises *X%* should contain the outcome *X%* of the time. CREDENCE (blue) sits on
the diagonal at every level from 10% to 95%. The textbook normal-curve range (orange) is
consistently over-confident.

![Promised vs delivered coverage](docs/images/report-calibration.png)

### Do they hold up in a crisis?

After the simulated credit shock (NBFC/HFC spreads +200 bp, IL&FS-style), normal-curve ranges
fell to 74% coverage. CREDENCE noticed its own misses, **widened its ranges within weeks** (lower
chart: 61 → 90 bp), then narrowed them as markets calmed.

![Coverage and range width through the shock](docs/images/report-shock.png)

---

## Engineering improvements, measured

Each row was a real problem found during development, fixed and verified with a test.

| Area | Before | After | How |
|---|---|---|---|
| **Valuation accuracy** | 30.3 bp (last trade carried forward) | **19.7 bp** | Kalman filter with sector, issuer and bond layers. Adding the issuer layer alone: 20.6 → 19.6 bp |
| **Range reliability** | 81% of trades inside a "90%" range | **90.0%** | Online conformal calibration per evidence group, adaptive after shocks |
| **Outlier detection** | 18% precision; flagged *genuine* crash trades as errors | **81% precision**, recall 19% → **45%** | Compare each trade with its own bond's and issuer's neighbours, not a broad rating bucket |
| **Pricing speed** | ~2,300 bonds/sec (one at a time) | **~64,000 bonds/sec** (28×) | Term sheets compiled once into arrays; every bond priced in one vectorised pass |
| **Pricing correctness** | — | **0 mismatches in 20,000** QuantLib comparisons | Randomised parity tests across every day count, stub and month-end case |
| **Stale results** | A run that skipped modelling left the *previous* run's valuations beside the new manifest | **Impossible** | Each run clears registered outputs, writes atomically (temp file + rename), records SHA-256 checksums |
| **Reproducibility** | Results differed in the 13th decimal between identical runs | **Byte-identical**, report included | Replaced thread-order-dependent parallel sums with sequential ones |
| **Docker build context** | 649 MB (virtualenv and outputs included) | **~400 KB** | Allowlist `.dockerignore` |
| **Container system setup** | 10 MB package index download (~21 s on a slow link) | **137 KB, ~2 s** | One pinned `.deb`, verified by SHA-256 against Debian's signed index |
| **Rebuild after a code edit** | Re-downloaded ~125 MB of libraries | **Seconds** | Dependency layer built from the lockfile only, before project files are copied |

How each was found, including the mistakes, is recorded in
[docs/AUDIT_LOG.md](docs/AUDIT_LOG.md).

---

## Built for Indian market rules

| Rule | Source | In CREDENCE |
|---|---|---|
| Corporate bond interest on Actual/Actual; a year containing 29 Feb counts as 366 days | SEBI circulars (2007, 2013; clarified 2016) | Default day count |
| Holiday coupons paid next working day; later coupon dates unchanged | SEBI | Schedules never shift, so accrued interest matches |
| G-sec yields are semiannual | Market convention | Converted before any spread is computed; skipping this adds a fake spread of a few bp |
| Ignore trades below the marketable lot | AMFI waterfall (circular 83/2019-20); CRISIL uses ₹5 cr | Flagged non-representative, down-weighted (configurable `--min-lot-cr`) |
| Valuation waterfall: own trades → issuer → sector → matrix | AMFI | Every estimate is labelled with the evidence it rests on |
| Wider outlier bands for illiquid trades | CRISIL valuation methodology | Bands 1.5× wider for sub-lot trades |
| Fair-value hierarchy and expert judgement where data is thin | RBI / Ind AS 113 (Level 1–3) | Bonds with little basis are flagged **REVIEW** for a valuation committee |

---

## Trust and safety by design

- **Never a fake number.** A bond without a fresh government curve gets no price, only a REVIEW
  row with the reason. Impossible inputs raise a clear error, never a silent default.
- **Knows its limits.** A bond unlike anything seen in training (rating or maturity outside the
  traded range, thin sector, no recent trades nearby) gets a wider range and a **REVIEW** flag.
- **Fallbacks at every layer.**

  | Layer | Fallback chain |
  |---|---|
  | Government curve | NSS → Nelson-Siegel → linear → previous day (≤ 5 days, never a later one) |
  | Yield solver | Newton's method → bisection |
  | Valuation | own trades → issuer → sector → matrix model |
  | ML correction | switched off unless it proves itself on held-out data |
  | Ranges | per-group calibration → pooled calibration → wide conservative range + REVIEW |
  | Too little data | model step skipped with a stated reason; data checks still complete |

- **Outputs you can audit.** `run_manifest.json` records code and library versions, config,
  timings, and the SHA-256 of every input and output file. `credence price` refuses result files
  whose checksum no longer matches.

---

## What you get

| File | For | Contents |
|---|---|---|
| `report.html` | Everyone | Self-contained report: accuracy, range honesty, behaviour through a shock, one bond up close, searchable valuation table |
| `valuations.csv` | Portfolio and risk teams | One row per bond: price, 80/90/95% ranges, yield, spread, evidence, status OK / REVIEW with reason |
| `evaluation.json` | Model validation | Accuracy, coverage, interval scores, calibration curve, monthly coverage, per-evidence results |
| `run_manifest.json` | Audit | Versions, config, stage timings, results, checksums of all inputs and outputs |
| `data_quality.json`, `rejected_rows.csv` | Data owners | Every rejected row with its reason |
| `predictions.parquet`, `range_backtest.parquet`, `valuations.parquet` | Analysts | Every causal forecast and range, with full model detail |

---

## Use your own data

No code changes needed. Synthetic and real data go through the **same loader**, so every test
run also exercises the real-data path. Run these from the project folder after `make run` (or
`make build`), which creates the `credence:latest` image:

```bash
mkdir -p mydata out      # create the folders first, so they stay owned by you

# 1. Blank templates and a column guide (DATA_GUIDE.md). Fill them in, or try step 1b instead.
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/mydata:/data" credence:latest template /data

# 1b. Optional: realistic sample files in the same format, to try the flow end to end
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/mydata:/data" credence:latest simulate /data

# 2. Check the files: every problem explained by file, row and reason (nothing is valued)
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/mydata:/data" -v "$PWD/out:/app/out" \
  credence:latest validate --data /data --out /app/out/validation

# 3. Value every bond and build the report in ./out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/mydata:/data" -v "$PWD/out:/app/out" \
  credence:latest run --data /data --out /app/out
```

With a local Python setup (`make setup`, needs [uv](https://docs.astral.sh/uv/)), the same steps are
`uv run credence template ./mydata`, `uv run credence validate --data ./mydata` and
`uv run credence run --data ./mydata`.

- **Three files**, CSV or Parquet: `bonds`, `trades`, `gsec_curve`.
- **Your own format.** An optional `mapping.json` handles other column names (e.g. `ISIN`), rates
  written in percent, and dates like `DD-MM-YYYY`.
- **Clear feedback**, by file, row and reason: `maturity_date: '31-02-2027' is not a valid date in format %d-%m-%Y`.
- **Tested on messy data:** 31 planted errors, all 31 caught and explained, with 6,550 good rows
  still processed.

---

## Quality and testing

| | |
|---|---|
| **Automated tests** | **182**: 159 unit · 6 property-based (Hypothesis, 500 examples each in CI, fixed seed so results repeat) · 2 QuantLib parity (1,000 random bonds each per run; 20,000 in a one-off sweep) · 15 end-to-end |
| **Coverage** | **96%** of lines and branches |
| **Static checks** | `mypy --strict` and `ruff`, zero warnings; pytest treats any warning as an error |
| **Statistical tests** | Ranges cover as promised on exchangeable data; recover after a simulated shock; each evidence group is calibrated; same-day trades cannot see each other (verified by deliberately breaking the rule) |
| **Safety tests** | No look-ahead; stale-output, crash-mid-write and tampered-file scenarios; tiny and degenerate datasets |
| **Reproducibility** | Python 3.12, every dependency pinned and hash-locked (`uv.lock`), digest-pinned Docker images. Same seed → byte-identical outputs |
| **CI** | Lint, types and tests on every push; container run must finish in < 3 minutes and produce the report |
| **Run time** | 12.5 s for the full pipeline (674 bonds, 6,575 trades, 2 years), of which 9 s is model tuning; `make run` ≈ 18 s |
| **Size** | ~5,300 lines of source, ~2,000 lines of tests |

### Realistic test market

`credence simulate` generates a seeded market of 250 issuers, ~670 bonds and 2 years of data.
Ratings are skewed to AAA/AA as in India, a bond trades a **median of 7 times in 2 years**,
ratings drift down in the background, and about 1.5% of trades are bad prints. Four scenarios:
`calm`, `rate_shock` (+200 bp), `credit_event` (NBFC/HFC +200 bp) and `liquidity_drought`. The
hidden true values are stored separately and used **only** for scoring.

---

## Project layout

```
src/credence/
├── contracts/      data schemas: invalid inputs and outputs cannot be constructed
├── pricing/        day counts, coupon schedules, price ↔ yield, duration, convexity
├── data/           file format, loader with quarantine, templates
├── curve/          daily G-sec curve with fallback chain
├── market_sim/     synthetic market and stress scenarios
├── observations.py trades → credit spreads, lot and outlier flags
├── models/         matrix model, Kalman filter, gated LightGBM, valuations
├── uncertainty/    online conformal ranges, out-of-distribution guard
├── evaluation.py   scoring vs baselines: MAE, interval score, WIS, calibration curve
├── report/         self-contained HTML report
├── artifacts.py    atomic, checksummed outputs
├── pipeline.py     timed end-to-end stages
└── cli.py          credence run | price | validate | template | simulate
tests/              unit · property-based · QuantLib parity · end-to-end
docs/               audit log, report images
```

**Stack:** Python 3.12 · NumPy · SciPy · Polars · LightGBM · Pydantic · Typer + Rich · Plotly ·
uv · Docker · pytest + Hypothesis · QuantLib (test oracle only).

---

## Limitations, stated plainly

- **Validated on simulated data.** Real Indian trade data is not public at this granularity. The
  simulator is built to be harsh (sparse trading, bad prints, rating drift, crises), and the
  real-data path is the same code; the true test is a company's own history.
- **Ranges describe where a marketable trade would print**, which is what can be checked on real
  data. They also contain the (unobservable) true value, more often than stated: 94% for the 90%
  range in simulation.
- **No holiday calendar or record dates.** Business days are Monday to Friday. This is standard
  for valuation work, but a production deployment would add the NSE/RBI calendar.

---

## Glossary

| Term | Meaning |
|---|---|
| **G-sec** | Government of India security: the risk-free benchmark |
| **Spread** | Extra yield a corporate bond pays over a G-sec of the same maturity; its "credit risk price" |
| **bp** | Basis point = 0.01%. A 100 bp spread means 1% a year above government yield |
| **Coverage** | Share of outcomes that land inside a stated range |
| **Out of sample** | Scored on data the model never learned from |
| **Kalman filter** | A method that updates an estimate as each new piece of evidence arrives, and tracks how uncertain it is |
| **Conformal prediction** | Sizes ranges from a model's own past errors, so their stated confidence holds without assuming errors are bell-shaped |
| **Matrix pricing** | Valuing a bond from bonds with similar rating, sector and maturity |

---

*Conventions: rates are decimals in data files (8.5% = `0.085`); prices are clean, per ₹100 face
value; spreads in basis points.*
