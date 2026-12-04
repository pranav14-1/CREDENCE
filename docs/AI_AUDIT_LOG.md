# AI Assistance Audit Log (working notes → condensed into SUBMISSION.md §8)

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
