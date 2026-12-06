# V1.4 calendar-adjusted benchmarks (retrospectively introduced)

**Status: retrospectively introduced on 30 Nov 2026**, after the N17 (2025 validation) and N18 (2026 retrospective)
results were known, to test whether the supervised models beat a stronger statistical benchmark. The benchmarks were not used to select, tune or reject any
model and the locked N18 configurations are unchanged.

| ID | Definition (o = T − 2, the latest published month) | Fitted parameters |
| --- | --- | --- |
| E01 | y(o) – original benchmark | none |
| E01b | y(o) / days(o) × days(T) | none |
| E01c | mean over k = 0,1,2 of y(o − k) / days(o − k), × days(T) | none |

All inputs are published by the decision date. Same matched population, chronological splits and publication rule
as N17/N18: 1,452 provider-months (2025 validation) and 1,086 (2026 retrospective), 121 providers each. Population
identity is verified by reproducing the E01 validation MAE recorded in `docs/N18_FROZEN_SPEC.json`
(656.4428374655647) to 1e-9. Code: `src/models/calendar_benchmarks.py`, `src/models/v14_population.py`.

## Results (`results/v14/benchmarks/`)

| Forecast | 2025 MAE | 2025 WAPE | 2026 MAE | 2026 RMSE | 2026 WAPE | 2026 bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E01 | 656.4 | 5.74% | 589.3 | 891.3 | 4.99% | −69.1 |
| E01b | 559.1 | 4.89% | 488.9 | 764.3 | 4.14% | −66.9 |
| E01c | 511.7 | 4.48% | 477.3 | 760.6 | 4.04% | −123.5 |
| E05 (locked, validation-selected) | 530.4 | – | not recomputable | | | |
| E03 (locked) | 531.0 | – | not recomputable | | | |
| E02 (locked, retrospective default) | 538.1 | – | not recomputable | | | |

2025 ML MAEs are taken from the committed `docs/N18_FROZEN_SPEC.json`. Bias = prediction − actual.

**Paired provider-block bootstrap** (2,000 replicates, seed 20261130, 95% percentile interval; negative favours the first model):

| Comparison | 2025 MAE difference [95% CI] | 2026 MAE difference [95% CI] |
| --- | --- | --- |
| E01b − E01 | −97.3 [−109.6, −86.1] | −100.5 [−117.8, −84.2] |
| E01c − E01 | −144.7 [−170.8, −117.1] | −112.0 [−131.2, −93.3] |
| E01c − E01b | −47.4 [−68.0, −25.2] | −11.6 [−29.2, 7.2] (CI includes 0) |

**Sensitivity cohort** (`metrics_sensitivity_cohort.csv`): excluding the 12 scored providers with documented
material continuity concerns (`docs/provider_continuity_review.csv`; mergers and Type 1 reclassifications, including
RVJ→RA7 in July 2026), 2026 MAE is E01 565.3, E01b 470.8, E01c 451.6 (981 rows, 109 providers); 2025 MAE is
637.5 / 539.7 / 478.9 (1,308 rows). The ranking is unchanged. This uses retrospective knowledge for reporting only.

## Interpretation

* On 2025 validation, E01c had lower MAE than every locked ML configuration (511.7 vs 530.4–538.1). The
  declared validation-MAE criterion would therefore not have favoured ML over a calendar-aware rule.
* The 2026 ML results (E02 MAE 396.4 as shown in V1.3) cannot be recomputed or bootstrapped here because the
  N18 predictions are absent. The comparison is a **blocked experiment**, not a computed result.
* Most of E01's disadvantage is calendar effects (E01 → E01b removes ≈100 MAE in both years).

## Blocked analyses (require archived evidence)

Paired bootstraps of E02/E03/E05 against E01/E01b/E01c in both periods require
`outputs/models/hybrid_validation/20261129T215757Z_d1d81aec/predictions.csv` and
`outputs/models/retrospective_test/20261129T222530Z_8b61e0b1/predictions.csv` (+ metadata, cohort; full list in
`src/models/v14_population.py::ARCHIVED_REQUIREMENTS`). `scripts/run_v14.py` runs them automatically, after the
unchanged N19 pinned-hash audit, once those files are restored.
