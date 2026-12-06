# Audit Log

## 1. Wrong unit assumption in a duration bound (Phase 1)
- **What the AI generated:** a property test asserting Macaulay duration ≤ *calendar* years to maturity (`days / 365`).
- **How it surfaced:** Hypothesis shrank a counter-example: a 30/360 bond from 1 Feb to 1 Mar 2000. 30/360 counts that month as 30/360 = 0.0833 years, but the calendar gives 29/365 = 0.0795.
- **Diagnosis:** duration is measured in the bond's *day-count* years, not calendar years. Under 30/360 (February counted as 30 days) and ACT/ACT-ICMA (every period exactly 1/f), the day-count time can exceed calendar time.
- **Fix:** bound by `max(remaining periods / f, (days + 3) / 360)`. The engine was right; the test's mental model was wrong.

## 2. Test oracle misconfigured: end-of-month flag (Phase 1)
- **What the AI generated:** a QuantLib parity test that built every reference schedule with `endOfMonth=True`.
- **How it surfaced:** the heavier CI Hypothesis profile found a monthly bond maturing on 29 Jul 2000 whose duration differed from QuantLib's by 0.005.
- **Diagnosis:** the schedules were identical, but the stub's *reference period* differed. With the flag forced on, QuantLib snapped the stub's reference start from 29 Jan to 31 Jan because the first coupon (29 Feb 2000) happens to be a month end. In our model end-of-month is a bond term, true only if maturity is a month end, so the engine was right and the oracle was misconfigured.
- **Fix:** pass `is_month_end(maturity)` to QuantLib. Lesson: an oracle is only as good as its configuration; a "pass" at default example counts had hidden this.

## 3. Outlier filter that would have hidden a credit crash (Phase 2)
- **What the AI generated:** an outlier flag comparing each trade's spread with the median of its peer bucket (rating × tenor band × month), the textbook matrix approach.
- **How it surfaced:** comparing the flags with the simulator's hidden truth gave 112 flagged trades but only 20 of 106 genuinely bad prints caught (18% precision). Most false flags were **real** NBFC/HFC trades after the +200 bp credit event.
- **Diagnosis:** a rating bucket mixes sectors. When one sector reprices, its genuine trades sit far from the bucket median and look "abnormal". Downstream models would have discarded exactly the evidence of the crash, a silent and dangerous failure in a stress regime.
- **Fix:** compare each trade with its own neighbours: same bond within ±30 days, else same issuer within ±14 days, with a MAD floor. Genuine repricing moves neighbours together, so only isolated prints stand out. Precision rose to 81% and recall from 19% to 45%. Trades with too few neighbours are marked `insufficient` instead of guessed at. A regression test now asserts that an issuer-wide repricing is **not** flagged.

## 4. Look-ahead hiding inside a data-quality flag (Phase 3)
- **What the AI generated:** the Phase 2 outlier flag (entry 3) was the natural input for the Phase 3 models: "skip trades flagged as outliers".
- **How it surfaced:** reviewing the flag's definition before wiring it in: the neighbour window is ±30 days, so a trade is judged partly by trades that happen **after** it.
- **Diagnosis:** using it in the models would leak the future. Backtest errors would look better than anything achievable live, exactly the kind of overfit that out-of-sample testing exists to catch.
- **Fix:** the flag is kept for reporting only. The models select only causal columns, and the Kalman filter does its own causal outlier gating (|z| > 4, accepted only once confirmed by a later same-direction trade). A test flips every outlier flag and asserts the model output is unchanged.

## 5. Non-deterministic issuer effects (Phase 3)
- **What the AI generated:** issuer effects computed with a Polars `group_by().mean()`.
- **How it surfaced:** the end-to-end reproducibility test (same seed → byte-identical outputs) failed: predictions differed by ~1e-13 bp between two runs. An in-process determinism test had passed, so it only showed up across processes.
- **Diagnosis:** the parallel group-by sums each group in a thread-dependent order, so the last bits of the mean vary. Each difference is tiny, but it breaks bit-for-bit reproducibility, an audit requirement for valuations.
- **Fix:** sequential sums with `np.bincount`. Verified identical hashes across 3 fresh processes, and outputs byte-identical again.

## 6. An evaluation that could not see the thing it was testing (Phase 4)
- **What the AI generated:** a first comparison of range methods scored on the fixed test window (the last 30% of dates).
- **How it surfaced:** the scenario's shock sits at 60% of the horizon, so the whole test window was *after* the shock. All methods looked similar, and "adapts after shocks" was not being tested at all.
- **Diagnosis:** a design flaw in the evaluation, not the method. A claim about shocks needs a scoring window that contains one.
- **Fix:** score the whole online period (every forecast is causal, so this is still out of sample) and add a "worst calendar month" coverage metric that needs no known shock date, so it also works on real data. Result: in the first 30 days after the shock the adaptive ranges held 89%, against 83% for a static calibration and 81% for normal-curve ranges.

## 7. Silent edge cases found by deliberately starving the pipeline (Phase 4)
- **What the AI generated:** an online conformal loop and a valuation table that worked on every normal market.
- **How it surfaced:** an edge-case run with no marketable trades at all (`--min-lot-cr 100000`) crashed with a length mismatch, and a review of the unpriced-bond path showed such a bond would have been labelled `OK`.
- **Diagnosis:** the empty case built one more "day end" than "day start". `zip(..., strict=True)` turned what would have been silent mispairing into a loud error. Separately, "no price" was not treated as a reason for review.
- **Fix:** explicit empty-input path (cold start → wide fallback ranges, every bond flagged REVIEW with the reason), and "no G-sec curve within staleness limit" added as a review reason. Regression tests cover both. A mutation check (deliberately breaking the same-day rule) confirmed the causality test fails when it should.

## 8. Results from two different runs side by side (pre-existing, fixed in Phase 5)
- **What the AI generated:** a pipeline that wrote each output file at the end of a run, straight into `out/`.
- **How it surfaced:** a deliberate check before adding more outputs: run a full synthetic market, then a tiny dataset into the same folder. The second run skipped the models (too few trades), so it never overwrote `valuations.csv`, `predictions.parquet` or `range_backtest.parquet`. Those files from the *first* run sat beside the second run's manifest.
- **Diagnosis:** outputs had no ownership. Any consumer (a reviewer, a downstream job, `credence price`) would read another dataset's valuations as current, a silent and serious failure for a valuation system.
- **Fix:** an artifact registry. Each run clears every registered output first, writes each file to a temp name and renames it into place atomically, and records size and SHA-256 in the manifest along with the input files' hashes. `credence price` refuses files whose checksum no longer matches. Regression tests cover the stale-file scenario, a crash mid-write and a tampered file.

## 9. Placeholder packages and a second non-determinism (Phase 5)
- **What surfaced:** (a) the new `evaluation.py` would not import: an empty Phase 0 placeholder package `evaluation/` shadowed it, and another (`calibration/`) duplicated the real `uncertainty/` package; (b) the byte-reproducibility test failed for `evaluation.json` in the 15th significant digit.
- **Diagnosis:** (a) scaffolding that outlived its purpose; (b) the same parallel-summation effect as entry 5, now in per-group averages for the report.
- **Fix:** removed the placeholders. Added one deterministic group-mean helper (sequential `np.bincount` sums), audited every `group_by` in the codebase (only float means were affected; counts and true/false shares are exact), and verified identical hashes for `evaluation.json` and `report.html` across three fresh runs.

## 10. An over-strict property, found only in the container (final pre-release check)
- **What the AI generated:** a property test asserting that a bond's price *strictly* falls whenever its yield rises.
- **How it surfaced:** the final `make docker-test` (500 random examples per property) produced a counter-example: a zero-coupon 30/360 bond maturing 31 Mar 2015, settled 30 Mar 2015. Its price was exactly 100 at every yield. Earlier runs had passed because each run drew different random cases.
- **Diagnosis:** 30/360 counts 30 Mar → 31 Mar as zero days, so the only remaining cash flow is due now and nothing is discounted. The engine was right (QuantLib agrees); the property was too strong. The second issue was process: a randomly seeded CI profile meant two people re-running the same commit could get different results.
- **Fix:** the property now asserts *strictly falls* when time remains to discount, and *unchanged* when it does not. The counter-example is a permanent unit test. The CI/container Hypothesis profile is now derandomized (same commit → same result); local runs stay random to keep exploring. Then 25 random seeds (15,000 cases) and 10,000 extra QuantLib parity bonds ran with zero failures.
