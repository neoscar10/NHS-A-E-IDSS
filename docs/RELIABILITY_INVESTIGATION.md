# N24 · Exploratory interval reliability investigation (V1.4)

This investigation runs alongside the frozen N19 diagnostics and does not replace them. Code:
`src/models/reliability_investigation.py`; notebook `notebooks/24_reliability_investigation.ipynb`; results
`results/v14/n24_reliability/`; tests `tests/test_reliability_investigation.py`.

## Design

* **Forecasts:** E01, E01b, E01c (no fitted parameters; computable from committed data). E02/E03/E05 are added
  automatically when the archived N17/N18 predictions are restored; until then they are blocked.
* **Methods** (split-conformal, rank ⌈(n+1)·level⌉, same Jan–Nov 2025 pool as N19):
  fixed absolute (the N19 rule; verified identical to `forecast_reliability.calibrate`), relative to forecast,
  log-scale (asymmetric) and provider-size-binned (Mondrian, size terciles of the pool).
* **Provider size:** trailing 12-month mean Type 1 attendance at the origin (known at decision time); fifths fixed
  from the 2025 calibration pool (edges 7,131 / 9,028 / 11,617 / 13,689).
* **Selection protocol, declared before any 2026 interval was computed:** calibrate Jan–Jun 2025, evaluate
  Jul–Nov 2025; prefer the smallest worst-case |coverage − nominal| across size fifths and both levels; break ties
  on mean relative width at 80%. 2026 is then reported for every method; nothing is chosen on 2026.

Check: E01 fixed absolute reproduces N19 exactly (2026 80% coverage 85.45%, mean width 2,076).

## Results – 2026 retrospective, 1,086 provider-months

80% nominal coverage by size fifth (1 = smallest):

| Forecast | Method | Overall | Q1 | Q5 | Mean relative width |
| --- | --- | ---: | ---: | ---: | ---: |
| E01 | fixed absolute (N19) | 85.5% | 96.3% | 66.9% | 21.5% |
| E01 | relative | 85.5% | 77.8% | 87.6% | 20.2% |
| E01 | log | 85.0% | 77.8% | 86.5% | 20.0% |
| E01 | size-binned | 85.8% | 86.6% | 78.5% | 20.0% |
| E01c | fixed absolute | 83.0% | 94.0% | 58.6% | 16.1% |
| E01c | relative | 87.7% | 79.2% | 88.8% | 14.5% |
| E01c | log | 87.8% | 79.2% | 88.0% | 14.5% |
| E01c | size-binned | 86.4% | 88.9% | 80.1% | 14.5% |

Worst size-fifth coverage error across both levels (2026): fixed absolute 0.163 / 0.153 / 0.214 (E01 / E01b / E01c);
relative and log 0.087 / 0.137 / 0.116; size-binned 0.108 / 0.139 / 0.120.

**Development preference (2025 only):** size-binned for E01 and E01c, relative for E01b. On 2026 the preferred
method was within 0.02 of the best scale-aware method but was not always the best.

**Monthly calibration:** E01 80% coverage ranges 44–99% across months under every method (calendar effects);
E01c ranges 72–93%. Calendar adjustment of the point forecast improves month-level calibration more than any
change of interval method.

## Findings

1. **Confirmed:** provider size explains the fixed-interval undercoverage for all three parameter-free forecasts.
2. **Negative finding preserved:** no method is uniformly calibrated. Relative and log intervals fix the largest
   trusts but under-cover the smallest fifth (≈78–79% at 80%), whose relative errors are larger.
3. Every scale-aware method dominates the fixed absolute interval on worst-case size calibration, at similar or
   narrower average relative width. Differences among scale-aware methods are not decisive.
4. No replacement for N19 is selected or deployed in V1.4.

## Blocked (require archived evidence; see `v14_population.ARCHIVED_REQUIREMENTS`)

* Association between outside-envelope status and provider size (Mann–Whitney, AUC; implemented and tested).
* MAE, WAPE and coverage inside vs outside the envelope within size fifths (implemented and tested).
* All four methods for E02/E03/E05.

These need `outputs/models/retrospective_test/20261129T222530Z_8b61e0b1/predictions.csv` (with
`cluster_outside_envelope`) and the N17/N19 files listed there. They run automatically once restored.

## Limitations

Provider-months are dependent (121 providers × 9 months), so conformal guarantees are marginal and approximate;
size-fifth cells hold 163–265 rows (coverage SE ≈ 2.5–3 points). The 2026 period had been examined in earlier work.
