**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Pranav Kumar Thakur
**Institution & Roll Identifier:** VIT Chennai | 23BRS1136
**GitHub Repository Link:** https://github.com/pranav14-1/yubi-challenge-pranav
**Target Commit Hash:** `TO_BE_FILLED_AT_FREEZE`

## 1. Problem Definition
Indian corporate bonds trade rarely, yet funds mark them daily. Failures: stale last-trade prices that miss market moves, and "90%" ranges that contain far fewer trades, worst after a credit shock. CREDENCE gives every bond a causal fair price with 80/90/95% ranges that hold coverage out of sample, flagging valuations it cannot trust.

## 2. Solution Approach with Use Case
A fund's valuation analyst:
1. Runs `make run` (simulated market) or `run --data` on own CSVs (same loader; Docker commands in README).
2. Opens `out/report.html`: accuracy, range reliability, all prices.
3. Filters **REVIEW** rows: stale curve, rating/tenor outside traded range, matrix-only evidence.
4. Checks one bond: `make price BOND=<id>`.

Decisions:
- **Spread over G-sec, not price:** removes rates and tenor so evidence pools across bonds; costs a daily curve fit.
- **Kalman filter, not pure ML:** native variances, handles irregular trades. LightGBM is kept only if it cuts validation error ≥2% (on in 2 of 12 markets).
- **Conformal, not Gaussian ranges:** distribution-free coverage; needs ≥30 past errors, so cold start uses widened Gaussian + REVIEW.

## 3. User Interface Design
CLI prints stages and summaries. Offline HTML report: stat tiles, charts with "Show data" tables, searchable valuation table with REVIEW filter, SHA-256 reproducibility section. CSV/Parquet for downstream systems; `price` card (or `--json`) per bond.

## 4. System Architecture & Technical Approach
Pipeline: load/simulate → validate (rejections logged) → daily Nelson–Siegel–Svensson G-sec curve → spreads → models → calibration → evaluation/report.
- **Peer prior:** monotone rating steps (bounded least squares), shrunk issuer effects.
- **Per-sector Kalman filter:** sector factor + issuer level + bond offset, mean-reverting; size-dependent noise; |z|>4 gate with regime confirmation; maximum-likelihood tuning.
- **Ranges:** online split conformal per AMFI-style evidence group (traded/issuer/sector/matrix) with adaptive conformal inference for post-shock recovery.
- **Artifact store:** atomic writes, SHA-256 manifest, input fingerprints.

Splits are by date (last 30% = test).

## 5. Invariants, Concurrency & Edge Conditions
Tested invariants:
- **Causality:** predictions use only earlier days; flipping look-ahead flags changes nothing; deliberately breaking the rule fails the test.
- **Nesting:** 80% ⊂ 90% ⊂ 95%; price ranges match spread ranges.
- **Reproducibility:** same seed → byte-identical outputs across processes.
- **Bond math** matches QuantLib on 1,000 random bonds per run.

Concurrency: single writer; temp-file + atomic rename, so crashes never leave half-written files; each run clears its outputs; `price` refuses tampered files.
Edges: zero trades → cold start, all REVIEW; missing curve → REVIEW; unseen rating/tenor → range ×1.5 + REVIEW; malformed rows rejected, never silently fixed.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Intel i5-1240P (16 threads), 8 GB RAM, Ubuntu 22.04, Docker 29.1, Python 3.12. Data: seed 42, credit-event scenario (674 bonds, 6,575 trades, +200 bp NBFC/HFC shock). Baselines: last trade carried forward, rating×tenor matrix, Gaussian ranges.

| 1,063 unseen trades | CREDENCE | Best baseline |
|---|---|---|
| Mean absolute error | **19.7 bp** | 30.3 bp (last trade) |
| RMSE | **36.8 bp** | 51.0 bp |
| Error vs hidden true value | **16.2 bp** | 27.9 bp |
| Coverage 80/90/95% | **80.9/90.0/95.0%** | 72.9/81.2/86.8% (Gaussian) |
| Worst-month 90% coverage | **85.7%** | 73.5% |
| Weighted interval score | **10.49** | 10.98 |

Across 12 markets: 90% coverage 89.4–90.9%; error 32–52% below the best baseline.
Speed: pipeline ≈13 s; warm `make run` 10–20 s. Cold run from a fresh clone: 299 s on a ≈5 Mbit/s link, 212 s of it downloading 123 MB of pinned wheels. 182 tests, 96% coverage.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: the linear-Gaussian model is explainable and fast but ignores optionality and covenants; coverage holds per evidence group, not per bond.

At 10× (~7,000 bonds, ~65,000 trades):
- **Tuning** reruns each sector's filter ~15 times, single-threaded. Fix: parallel sectors, warm-start from last parameters, retune weekly.
- **Kalman covariance** grows O(n²) in bonds per sector. Fix: split by sub-sector or block-sparse updates.
- **Report** (~5 MB) grows with bonds. Fix: paginate.

## 8. AI Assistance Audit Log
Tool: Claude Code (Anthropic) for code, tests and docs; I reviewed and tested every change. Full log (10 entries): `docs/AUDIT_LOG.md`.

**Flaw 1: outlier filter hiding a crash.** AI compared trades with their rating-bucket median. Against hidden truth, precision was 18%: genuine post-shock NBFC trades were flagged, so models would discard the crash. Fix: compare with same-bond/issuer neighbours; precision 81%.

**Flaw 2: look-ahead in a quality flag.** AI proposed skipping flagged outliers in the models, but the flag's ±30-day window leaks future trades. Fix: flag is report-only; the filter gates outliers causally; a test flips every flag and asserts unchanged output.
