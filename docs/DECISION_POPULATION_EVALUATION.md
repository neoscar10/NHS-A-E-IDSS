# N25 · Population-level decision evaluation (V1.4)

Executes the **unchanged** N21 knowledge base with the N22 engine on every scored 2026 retrospective provider-month
(1,086), to test how often each rule fires and how its outcomes relate to observed demand. No rule semantics were modified. Code:
`src/models/decision_population_evaluation.py`; notebook `notebooks/25_decision_population_evaluation.ipynb`; results
`results/v14/n25_decision_population/`; tests `tests/test_decision_population_evaluation.py`.

## Design and information separation

* **Engine inputs (decision time only):** point forecast; 80%/95% bounds from the N19 fixed-absolute rule; a
  historical reference = the same month last year (T − 12), published long before the decision date.
* **Hypothetical capacity:** `capacity = T−12 actual × (1 + g)`, g ∈ {−5%, 0, +2%, +5%, +10%}. This is a synthetic
  planning scenario. **No NHS capacity data are used and results against it are not NHS operational outcomes.**
* **Observed 2026 outcomes** are held in a separate table and joined only after inference. Records are asserted
  to contain no outcome field. Engine output equals the N23 `invoke` path exactly (tested).
* **Settings:** primary (g = +2%, demand tolerance 5%, width tolerance 10%), with one-at-a-time sweeps of width
  tolerance (5–30%), demand tolerance (0–15%) and g, at both levels: 26 unique settings, 139,008 executions.
* **Forecasts:** E01, E01b, E01c with N19 intervals, plus `E01c_relative_intervals` (exploratory input change, not a
  rule change). **E02 is blocked** until the archived N18–N20 evidence is restored.
* **Operational-profile facts are unknown** (archived N14/N15 clustering outputs absent): R04, R07 and R08 evaluate
  to unknown in 100% of executions and R15 can never fire; every result has status `review_incomplete`.

## Results (80% interval unless stated)

**Activation under the primary setting:**

| Forecast | R05 | R09 | R10 | R11 | R12 | R13 | R14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E01 | 91.9% | 42.8% | 13.2% | 15.7% | 42.8% | 34.2% | 7.4% |
| E01c | 82.0% | 37.0% | 8.8% | 16.8% | 41.2% | 34.2% | 7.9% |

At 95%, R05 fires on 99–100% of provider-months.

**R05 usefulness (width tolerance sweep):** with fixed-width intervals, R05 fires mainly for small trusts. At 10%,
E01 forecasts that R05 flagged missed their 80% interval 12.0% of the time; those it did not flag missed 43.2%.
The same inversion holds for E01b and E01c at every tolerance where both groups exist. Under relative intervals
every row has the same relative width, so R05 is all-or-nothing (100% below the threshold, 0% above). **R05 carries
no row-specific uncertainty information in either design.**

**R11–R14 against hypothetical capacity (g = +2%):** share of months where actual demand exceeded the assumed capacity.

| Forecast | R11 (cap < lower) | R12 | R13 | R14 (cap ≥ upper) |
| --- | ---: | ---: | ---: | ---: |
| E01 | 89.4% | 84.1% | 55.8% | **17.5%** |
| E01c | 95.1% | 84.6% | 56.1% | **5.8%** |

The exceedance rates fall in the expected order from R11 to R14. This shows the rules order cases sensibly against a capacity scenario built from the T − 12 actual. It does not show usefulness against real capacity. R14 false reassurance for E01 is
concentrated in the largest trusts (size fifth 5: 9 of 29 R14 cases exceeded, 31.0%), where fixed intervals are
too narrow. Small cells: R14 fires on 53–186 provider-months per setting; by-size cells hold 3–29 cases.

**Redundancy:** R09 accompanies R11 in 100% of R11 cases. This is an artefact of deriving both the reference and
the capacity scenario from the same T − 12 value, not an independent rule property. R05 co-fires with most other
rules (for example with R12 in 85% of R12 cases for E01c). On average 2.3–2.6 rules collapse into 2.0–2.2 actions;
31–40% of executions involve consolidation.

## Conclusions

1. Under the current interval design, R05 at typical tolerances behaves as a provider-size indicator and is
   inversely related to actual interval failure.
2. Against the hypothetical capacity scenario, R11–R14 order cases consistently with observed exceedance. R14 false
   reassurance occurs and is largest for the largest trusts under the fixed interval and the E01 forecast. Real
   capacity data would be needed to judge usefulness.
3. The evaluation covers E01, E01b and E01c only. E02, the application default, and the profile rules R04, R07 and
   R08 were not evaluated because their archived inputs were unavailable to this run.
4. Rule changes are **not** made in V1.4; this evidence is for review (see `docs/V14_CORRECTION_REPORT.md`).

## Limitations

Hypothetical capacity; reference and capacity share one source (T − 12); cluster rules unevaluated; one year of
retrospective data; provider-months are dependent; E02 (the app default) is not covered until its evidence is restored.
