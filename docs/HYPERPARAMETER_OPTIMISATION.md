# 32 | Publication-aware hyperparameter optimisation

## Why

Notebooks 09 to 18 used fixed, conventional settings for Ridge, Random Forest and HGB, so a natural question is whether tuning changes the conclusions. N32 searches each family under the same publication rules as the rest of the project. The fixed settings stay unchanged as controls, and the application default (E02) is not affected.

## Design

| Stage | Target months | Purpose | Status |
| --- | --- | --- | --- |
| A | 2024 (12 monthly folds) | Score every configuration and select one per family | Run on 5 December 2026 |
| B | 2025 (N17 cohort, 1,452 rows) | Compare frozen candidates with the fixed controls and E01c | Run on 5 December 2026 |
| C | January to September 2026 | Exploratory retrospective run only | Future work |

2024 is the supervised hyperparameter tuning period. These months were used earlier as training data (N08 and N09), and the unsupervised development fit ran to September 2024 (N10 to N15). Stage A uses no clustering output.

Rules applied in every fold:

- For target month T, training labels must have target months up to T - 2, which is the latest month published on the decision date.
- Only the 13 core features are used, with eligibility defined as evaluation-eligible rows with complete core features.
- No row with a target month in 2025 or later enters stage A.
- Ridge's scaler is fitted inside the pipeline on each fold's training rows.
- Every configuration is scored on the same rows, and the code stops if they differ.

**Two selections are made from the same results:**

- **Primary:** the January to November 2024 folds. The choice uses outcomes that would have been available by 31 December 2024, the decision date for a January 2025 forecast. This selection is carried to stage B.
- **Secondary:** all twelve 2024 folds. It would not have been available at that date, so any stage B assessment of it would start in February 2025.

**Selection rule (pre-declared):** take the lowest pooled MAE within the family, then choose the simplest configuration whose pooled MAE is within one standard error of that best value. The standard error is the standard deviation of the monthly MAEs divided by the square root of the number of folds. Monthly errors are temporally dependent, so this is a pragmatic simplicity heuristic rather than a statistical test.

## Search space

| Family | Configurations | Settings searched |
| --- | ---: | --- |
| Ridge | 42 | Alpha on 41 log-spaced values from 0.001 to 10,000, plus 10 exactly (the control) |
| Random Forest | 41 | 40 random draws plus the control. Trees 100, 200, 300 or 500; depth 8, 12, 16, 24 or unlimited; minimum leaf 1, 2, 5, 10 or 20; feature fraction 0.33 to 1; row sample 0.5, 0.7 or all |
| HGB | 61 | 60 random draws plus the control. Learning rate 0.01 to 0.2 (log scale); iterations 100 to 800; leaves 7 to 63; minimum leaf 5 to 100; L2 0 or 0.001 to 10; feature fraction 0.5 to 1; squared or absolute error loss |

HGB's built-in early stopping is switched off because it uses a random validation split. The number of iterations is searched instead. The sampler seed is 20261205.

## Stage A results

The search ran 1,728 fits in 5.1 minutes, using 4 workers on a 12-core machine. Run `outputs/models/hyperparameter_optimisation/20261205T015342Z_ef7052c9` holds every configuration, fold score, prediction, cost and fingerprint.

Pooled MAE on the primary folds (January to November 2024, 1,342 rows):

| Family | Fixed control | Best searched | Pre-declared selection |
| --- | ---: | ---: | ---: |
| Ridge | 541.12 (rank 31 of 42) | 524.82 (alpha 0.63) | 569.93 (alpha 596) |
| Random Forest | 506.08 (rank 4 of 41) | 505.14 | 524.39 |
| HGB | 527.91 (rank 29 of 61) | 481.91 | 503.35 |

For comparison, E01c scored 513.42 on the same rows.

What this shows:

- **HGB benefited from tuning on the 2024 folds.** The pre-declared selection is 24.6 lower than the control (4.7%), better in 6 of 11 months. The best configuration is 46.0 lower (8.7%), better in 10 of 11 months. Nine of the ten best HGB configurations use the absolute error loss. These configurations also differ in other settings, so this does not show that the loss alone caused the difference.
- **Random Forest gains nothing measurable.** The best configuration is 0.95 below the control, and the control already ranks fourth.
- **Ridge's best alpha (0.63) is 16.3 below the control,** but it is better in only 3 of 11 months.
- **The one-SE rule chose configurations worse than the control for Ridge (+28.8) and Random Forest (+18.3).** The monthly standard errors (23 to 54 MAE) mainly reflect seasonal swings that every configuration shares, so the rule admits many weaker settings. This is reported as a finding about the rule. The pre-declared selections are kept unchanged.
- **The "best searched" values are optimistic,** because each is the minimum of up to 61 configurations scored on the same folds.

The secondary full-year selection chose the same Random Forest setting and different Ridge and HGB settings. Both selections are in `selection.json`.

## Stage B: 2025 assessment

### Candidate register

The register was built from the stage A outputs, deduplicated and fingerprinted before N32 stage B candidate outcomes were examined. Its SHA-256 is `f2fb6c9765b19950077e04eaabeab574a3b455adbe32878b9965526dbf215df2`. It contains, for each family:

- the fixed control;
- the pre-declared one-SE selection;
- the paired-difference selection;
- the configuration with the lowest stage A MAE.

E01 and E01c are included as benchmarks. The paired-difference and lowest-MAE strategies were developed after examining stage A and are labelled post-hoc. The ad hoc review that produced them is kept in `outputs/models/hyperparameter_optimisation/stage_a_review/`.

Candidates selected on January to November 2024 are assessed on January to December 2025. Candidates selected on all of 2024 are assessed separately on February to December 2025.

### Reproduction gate

Before any candidate was fitted, the three fixed controls were refitted on the N17 cohort and compared with the archived N17 run:

- fold target months, training row counts, evaluation row counts and latest training months matched in all 12 folds;
- all 1,452 evaluation keys matched;
- raw and clipped predictions were identical bit for bit;
- the full-precision MAEs were identical (Ridge 571.9630040491855, Random Forest 543.3783034940408, HGB 538.0591684166609).

N17 archived training row counts but not the training keys, so individual training rows could not be compared.

The first stage B run stopped at this gate. Predictions differed by at most 7.3e-12 attendances because pandas' default float parser did not read the archived CSV exactly. Reading it with round-trip parsing removed every difference. The stopped run is kept with a note, and its register has the same SHA-256 as the accepted run.

### Results: January to December 2025 (primary)

Run `outputs/models/hyperparameter_optimisation/stage_b/20261205T160023Z_961f388c`, seed 42 unless stated. A negative difference means lower MAE than the reference.

The MAE difference is in attendances, with its 95% paired provider-block interval in brackets. The percentage change is a point estimate only; no interval was computed for it.

| Family | Candidate (role) | MAE | MAE difference from control (95% CI) | % change from control | Months better | MAE difference from E01c (95% CI) |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Ridge | Control | 571.96 | | | | 60.24 (46.85 to 72.80) |
| Ridge | `ridge_034` (pre-declared; also paired-difference) | 568.18 | −3.78 (−34.07 to 33.37) | −0.7% | 4 of 12 | 56.46 (27.94 to 90.27) |
| Ridge | `ridge_016` (lowest stage A MAE, post-hoc) | 594.19 | 22.23 (16.47 to 27.45) | +3.9% | 6 of 12 | 82.47 (65.09 to 98.19) |
| Random Forest | Control | 543.38 | | | | 31.66 (13.82 to 50.47) |
| Random Forest | `random_forest_014` (pre-declared) | 548.77 | 5.39 (−5.06 to 17.21) | +1.0% | 5 of 12 | 37.05 (19.48 to 55.87) |
| Random Forest | `random_forest_019` (lowest stage A MAE, post-hoc) | 535.97 | −7.41 (−11.82 to −2.13) | −1.4% | 9 of 12 | 24.25 (6.08 to 43.13) |
| HGB | Control | 538.06 | | | | 26.34 (4.97 to 49.13) |
| HGB | `hist_gradient_boosting_019` (pre-declared) | 551.88 | 13.82 (−7.27 to 35.73) | +2.6% | 3 of 12 | 40.16 (18.65 to 63.50) |
| HGB | `hist_gradient_boosting_050` (lowest stage A MAE, post-hoc) | 540.00 | 1.94 (−13.47 to 19.25) | +0.4% | 4 of 12 | 28.28 (8.71 to 49.62) |
| HGB | `hist_gradient_boosting_052` (paired-difference, post-hoc) | 533.98 | −4.08 (−20.20 to 13.20) | −0.8% | 6 of 12 | 22.26 (1.30 to 44.95) |

The Random Forest paired-difference selection is the control itself. E01c scored 511.72 and E01 656.44.

RMSE, WAPE, bias, monthly results and the February to December assessment are summarised in `results/n32_summary/`.

### Do the tuning gains generalise?

Mostly not.

| Candidate | % change from control in stage A (2024, point estimate) | % change from control in stage B (2025, point estimate) |
| --- | ---: | ---: |
| HGB pre-declared | −4.7% | +2.6% |
| HGB lowest stage A MAE | −8.7% | +0.4% |
| HGB paired-difference | −8.5% | −0.8% |
| Random Forest lowest stage A MAE | −0.2% | −1.4% |
| Ridge lowest stage A MAE | −3.0% | +3.9% |
| Ridge pre-declared | +5.3% | −0.7% |

- **HGB's large stage A gains largely disappeared in 2025.** The paired-difference candidate was better than the control at all five seeds (−1.9 to −9.5), but its interval includes zero.
- **The Random Forest lowest-MAE candidate gave a small, consistent improvement:** −7.41 attendances, better in 9 of 12 months and at all five seeds (−5.9 to −7.4). It is post-hoc, and its stage A advantage was only 0.95, so it should be treated as a hypothesis rather than a confirmed gain.
- **Ridge's lowest-error alpha in 2024 (0.63) was clearly worse in 2025.**
- **No pre-declared selection showed a reliable improvement over its control.** Ridge's pre-declared selection had a small observed improvement (3.78 attendances lower MAE), but its interval (−34.07 to 33.37) does not establish a benefit. The Random Forest and HGB pre-declared selections had higher observed MAE than their controls.
- **Every supervised candidate still had higher 2025 MAE than E01c,** with intervals above zero. Tuning did not change the 2025 conclusion that the calendar-adjusted benchmark is hard to beat.
- **February 2025 dominates the gap to E01c.** Every supervised candidate had a February MAE between 1,181 and 1,630, against 560 for E01c.

### Seed sensitivity

Random Forest and HGB were refitted with seeds 42 to 46. The HGB control is deterministic at these settings, so its five fits are identical. On January to December 2025, Random Forest MAE varied across seeds by at most 4.3 and HGB by at most 7.6. On February to December 2025 the figures are 4.9 and 10.1.

The team-facing seed, monthly and aggregate tables are in `results/n32_summary/`. They are recomputed from the archived stage B predictions, so each candidate appears only on its valid window. The frozen run's own `seed_summary.csv` and monthly figures cover January to December 2025 for every candidate. They are kept unchanged but should not be used for the four candidates selected with December 2024 outcomes (`ridge_033`, `random_forest_010`, `random_forest_028`, `hist_gradient_boosting_038`).

### Cost

Stage B made 648 candidate fits in 10.2 minutes of wall time with 4 workers, plus 36 fits for the reproduction gate. Total fit time was 2,392 seconds, and the largest share came from the 500-tree Random Forest candidates (`random_forest_019`, 15.7 seconds per fit). The full run, including the reproduction gate, took 12.9 minutes.

## Evaluation scope

- Inner training sets (1,103 to 2,323 rows) are smaller than the 2025 folds (2,567 to 3,899 rows), so size-sensitive settings may transfer imperfectly.
- Twelve monthly folds give limited evidence for ranking configurations that differ by a few attendances.
- Stage B results are out of sample for tuning but not independent validation, because 2025 informed earlier model and benchmark decisions.
- The paired provider-block intervals hold months fixed. They do not account for shocks shared by every provider in the same month, so they are likely too narrow.
- Several comparisons were made, so a single interval excluding zero is weak evidence on its own.
- Percentage changes are point estimates. The intervals apply to absolute MAE differences in attendances.
- A future prospective evaluation would record outcome publication dates and forecast freeze dates.

## Reproduce

```powershell
python -m pytest -q tests/test_hyperparameter_optimisation.py
python -m src.models.hyperparameter_optimisation --stage A --dry-run --workers 4
python -m src.models.hyperparameter_optimisation --stage A --workers 4
python -m pytest -q tests/test_hyperparameter_assessment.py
python -m src.models.hyperparameter_optimisation --stage B --workers 4
```

Stage A needs the accepted M06 dataset and feature artefacts listed in `docs/model_input_manifest.json`. Stage B also needs the archived N14, N15 and N17 runs. Notebook 32 reads the latest completed runs by default.

The stage A record also lists two incomplete plotting runs that were deleted before the accepted run; see `INCIDENTS_AND_REVIEW.md` in the review folder.
