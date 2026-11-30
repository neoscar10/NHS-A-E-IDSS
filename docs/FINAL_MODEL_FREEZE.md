# Proposed Final Model Freeze & 2026 Test Protocol (Phase B, Step 10A)

> **Freeze Status:** `pending_team_approval`  
> **Integration Status:** `blocked_pending_pr_merges_to_main` (see Section 8)  
> **Final Test Evaluated:** **`false`** (`2026-01` – `2026-09` test targets have **not** been evaluated)  
> **Proposal Date:** `2026-11-29`

---

## 1. Purpose

This document defines the proposed frozen specifications for all five NHS Type 1 A&E monthly attendance forecasting approaches prior to a single, independent expanding-window evaluation on the untouched **January–September 2026** final test set (`1,086` observed provider-month targets).

Once approved by the team and merged to `main`, **no model family, feature set, hyperparameter, preprocessing step, or clipping rule may be modified after inspecting 2026 final-test results**.

---

## 2. Provenance and Environment

- **Repository:** `https://github.com/neoscar10/NHS-A-E-IDSS`
- **Current `main` / `origin/main`:** `db2a925b1d0b4d4394d87644293821443cc6c830` (Phase A + Phase B Steps 7 & 8)
- **Ridge & HGB Step 9 source:** Local branch `adamu/ridge-hgb-validation` (currently uncommitted working tree based on `db2a925`; must be committed, pushed, and merged before Step 10B)
- **Random Forest validation source:** `origin/feature/random-forest-forecasting` at commit `15f13bcd6bfacf881bf258f64a9530b71196fd10` (must be merged to `main` via PR before Step 10B; zero file conflicts with Step 9)
- **Frozen M06 CSV:** `.work/rebuild/data/processed/m06/20261121T204848Z_03520dac/ae_provider_calendar_final.csv`  
  `sha256: 16500cdcd05cb1cd4cac4e8b6b973c5586770696c2cf115f5157b9051a146aef`
- **Step 5 Feature CSV:** `outputs/features/m06_historical_features.csv` (`5,599` rows)  
  `sha256: adfd18831c2d6e4151f9739fa387f0496f8438b3cbe0cbadba3314d7fe626d14`
- **Raw source register:** `57` files (`source_baseline_sha256: b24521ff058f2ae127585663bdfe1e0f8d1156424339c04a345dbf60f9bcb431`)
- **Verified `.venv` environment:** Python `3.12.10`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `joblib 1.6.0`, `numpy 2.5.5`, `pandas 2.3.3`, `pyarrow 24.0.0`, `pytest 9.2.0`

---

## 3. Verified Common 2025 Validation Scorecard (`1,452` Observations, `121` Providers)

All three supervised candidates and both deterministic baselines were independently verified on the **exact same `1,452` `(org_code, origin_period, decision_date, target_period, actual_type1_attendances)` keys** (`2025-01` – `2025-12`, excluding `2` absent `RAP` targets, `0` duplicate keys, `0` clipped negative predictions, `test_evaluated = False`):

| Rank (MAE) | Forecasting Approach | Configuration ID | Feature Set | Owner | MAE | RMSE | WAPE (%) | MAE vs Latest-Published (`T - 2`) |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | **Histogram Gradient Boosting (`HGB-B`)** | `hgb_b_smaller_trees__core_13` | `core_13` | Adamu | **520.81** | **795.18** | **4.55%** | **-135.64 (-20.66%)** |
| 2 | **Ridge Regression (`alpha=100.0`)** | `ridge_alpha_100__core_13` | `core_13` | Adamu | **538.27** | **813.05** | **4.71%** | **-118.17 (-18.00%)** |
| 3 | **Random Forest (Tuned: `depth=12, leaf=3`)** | `rf_tuned_depth12_leaf3__core_13` | `core_13` | RF Teammate | **541.06** | **821.81** | **4.73%** | **-115.38 (-17.58%)** |
| 4 | **Latest-published baseline (`T - 2`)** | `baseline_latest_published_t_minus_2` | Baseline | Shared | 656.44 | 914.66 | 5.74% | — |
| 5 | **Seasonal naive baseline (`T - 12`)** | `baseline_seasonal_naive_t_minus_12` | Baseline | Shared | 744.28 | 1,377.78 | 6.51% | +87.84 (+13.38%) |

*(Random Forest's 2025 validation metrics were independently reproduced in memory from `origin/feature/random-forest-forecasting` commit `15f13bc` on the verified M06/Step 5 feature dataset, matching the teammate's recorded `541.0604 / 821.8073 / 4.7316%` to all 4 decimal places.)*

---

## 4. Proposed Frozen Model Specifications & Feature Contract

### Canonical 13 Core Predictors (`CORE_FEATURE_COLUMNS`, Fixed Order for All Three Models)
1. `type1_origin` ($o = T - 2$)
2. `type1_origin_lag_1` ($o - 1$)
3. `type1_origin_lag_2` ($o - 2$)
4. `type1_origin_lag_3` ($o - 3$)
5. `type1_origin_lag_12` ($o - 12$)
6. `type1_target_lag_12` ($T - 12 = o - 10$)
7. `type1_origin_roll_mean_3` ($[o - 2, o]$)
8. `type1_origin_roll_mean_6` ($[o - 5, o]$)
9. `type1_origin_roll_mean_12` ($[o - 11, o]$)
10. `target_month` (`1`–`12`)
11. `target_days_in_month` (`28`–`31`)
12. `target_month_sin` ($\sin(2\pi \cdot \text{target\_month}/12)$)
13. `target_month_cos` ($\cos(2\pi \cdot \text{target\_month}/12)$)

- **Target:** `target_type1_attendances`.
- **Excluded predictors:** The 6 optional operational features (did not improve Ridge or HGB in Step 9 ablation; not used in RF), `org_code`, `target_year`, provenance/date fields, unpublished $T - 1$ / target $T$ measures, and retrospective continuity flags.

### Frozen Supervised Candidates
1. **Ridge Regression (`ridge_alpha_100__core_13`):**
   - Pipeline: `Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=100.0))])`
   - Preprocessing: `StandardScaler` fitted strictly inside each monthly historical training fold.
   - Seed: Deterministic closed-form/SVD solver.
2. **Histogram Gradient Boosting (`hgb_b_smaller_trees__core_13`):**
   - Pipeline: `Pipeline([("model", HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=42))])`
   - Preprocessing: None (unscaled).
   - Seed: `random_state=42`, `early_stopping=False`.
3. **Random Forest Regressor (`rf_tuned_depth12_leaf3__core_13`):**
   - Pipeline: `Pipeline([("model", RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, max_features=1.0, bootstrap=True, random_state=42, n_jobs=2))])`
   - Preprocessing: None (unscaled).
   - Seed: `random_state=42` *(Note: `n_jobs=2` matches the teammate's accepted specification; switching to `n_jobs=1` yields identical metrics to 4 decimals with max abs prediction diff `7.28e-12` — team may optionally confirm `n_jobs=2` vs `n_jobs=1` upon approval).*

### Frozen Deterministic Baselines
- **Latest-published (`latest_published_t_minus_2`):** $\hat{y}(T) = y(T - 2)$ via `predict_latest_published` (`type1_origin`).
- **Seasonal naive (`seasonal_naive_t_minus_12`):** $\hat{y}(T) = y(T - 12)$ via `predict_seasonal_naive` (`type1_target_lag_12`).

---

## 5. Frozen 2026 Historical Replay & Expanding-Window Protocol

- **Final test window:** `2026-01` through `2026-09` (`9` monthly folds).
- **Expected common test population:** **`1,086` observed provider-month targets** across **`121` distinct providers** (`1,088` eligible origins minus `2` absent targets for dissolved trust `RVJ` in `2026-07` and `2026-08` following its `2026-07-01` merger into `RA7`; never zero-imputed). All `1,086` test rows have `100%` complete `core_13` features.
- **Monthly refit contract:** For each target month $T \in \{\text{2026-01}, \dots, \text{2026-09}\}$:
  1. Compute $d_T = T - 1\text{ day}$ and latest published cutoff $o = T - 2\text{ months}$.
  2. Select historical training rows via `select_training_fold(split_df, T, complete_core_only=True)` (`evaluation_eligible == True` and `target_period <= T - 2`, excluding unpublished $T - 1$ and the `124` incomplete `2023-02` rows).
  3. Instantiate a **fresh** Pipeline for each of the 3 frozen models via `fit_model(model_name, train_df, feature_columns=CORE_FEATURE_COLUMNS, **frozen_params)` (never reusing January 2025 initial-fit `.joblib` artefacts).
  4. Predict on `eval_evaluable_df` via `predict_with_model(..., clip_non_negative=True, feature_columns=CORE_FEATURE_COLUMNS)`, preserving `raw_prediction`, `prediction`, and `was_clipped`.
  5. Score both frozen baselines on the exact same `1,086` keys.

| Target Month ($T$) | Decision Date ($d_T$) | Latest Published ($o = T - 2$) | Excluded Unpublished ($T - 1$) | Fitted Complete-Core Training Rows | Evaluable Test Rows | Excluded Absent Codes |
| --- | --- | --- | --- | ---: | ---: | --- |
| `2026-01` | `2025-12-31` | `2025-11` | `2025-12` | 4,020 | 121 | — |
| `2026-02` | `2026-01-31` | `2025-12` | `2026-01` | 4,141 | 121 | — |
| `2026-03` | `2026-02-28` | `2026-01` | `2026-02` | 4,262 | 121 | — |
| `2026-04` | `2026-03-31` | `2026-02` | `2026-03` | 4,383 | 121 | — |
| `2026-05` | `2026-04-30` | `2026-03` | `2026-04` | 4,504 | 121 | — |
| `2026-06` | `2026-05-31` | `2026-04` | `2026-05` | 4,625 | 121 | — |
| `2026-07` | `2026-06-30` | `2026-05` | `2026-06` | 4,746 | 120 | `RVJ` |
| `2026-08` | `2026-07-31` | `2026-06` | `2026-07` | 4,867 | 120 | `RVJ` |
| `2026-09` | `2026-08-31` | `2026-07` | `2026-08` | 4,987 | 120 | — |
| **Total** | — | — | — | — | **1,086** | **2 (`RVJ`)** |

---

## 6. Frozen Scoring & Descriptive Comparison Rules

- **Metrics (reusing `src.models.baselines.compute_regression_metrics`):** Overall **MAE**, **RMSE**, and pooled **WAPE (%)** ($100 \times \sum |y - \hat{y}| / \sum |y|$) across the identical `1,086` observations.
- **Required descriptive analyses (strictly descriptive — no post-test retuning):**
  1. Five-way overall scorecard (`HGB-B`, `Ridge-100`, `Tuned RF`, `Latest-published`, `Seasonal naive`).
  2. Monthly breakdown across `2026-01` – `2026-09` (including February 2026 calendar-length behaviour).
  3. Provider-level error distribution and volume-quartile breakdown.
  4. Known structural-change diagnostics — specifically the `2026-07-01` merger of `RVJ` into `RA7` (`+59.6%` jump in `2026-07`–`2026-09`) and post-hoc contrast on Step 3's `109`-provider sensitivity cohort.
  5. Computational runtime, artefact size, and interpretability trade-offs across Ridge, HGB, and Random Forest.

---

## 7. Proposed Step 10B Implementation Architecture (Not Yet Implemented)

Currently existing notebooks are `01`–`09` on `main`, `10_random_forest.ipynb` on `origin/feature/random-forest-forecasting`, and `11_ridge_hgb_validation.ipynb` on `adamu/ridge-hgb-validation`. Therefore, Step 10B should use number **12** (coordinating with Manel if unsupervised uses `13_...`):

- `src/models/final_test_evaluation.py` — loads and validates `docs/final_model_freeze.json` (requiring `freeze_status == "approved_for_final_test"` and verifying M06 & feature CSV SHA-256 hashes before executing), runs the 9-month expanding-window replay for all 5 approaches using shared `evaluation_splits.py`, `baselines.py`, and `supervised_models.py`, asserts exact `1,086`-row key parity across all 5 methods, and exports standardised evidence.
- `tests/test_final_test_evaluation.py` — tests freeze-approval gate enforcement (refuses to run while `pending_team_approval`), `T - 2` cutoff integrity, 5-way key parity, metric accuracy, and frozen-hash preservation.
- `notebooks/12_final_test_evaluation.ipynb` — presentation notebook loading Step 10B outputs, 5-way scorecard, monthly/provider/merger charts, and IDSS selection rationale.
- `docs/FINAL_TEST_RESULTS.md` — formal Step 10B final evaluation report.
- `outputs/final_test/` (Git-ignored) — `final_test_predictions.csv`, `final_test_scorecard.csv`, `final_test_monthly.csv`, `final_test_provider_diagnostics.csv`, `final_test_metadata.json`.

---

## 8. Limitations & Prerequisites Required Before Approval

### Methodological Limitations Carried Forward
1. **Retrospective 2025 validation selection:** All three models were selected by aggregating 2025 validation MAE; Step 10B on 2026 provides the first unbiased out-of-sample test.
2. **Post-revision NHS snapshot:** `43 / 57` raw monthly CSVs are semi-annually revised NHS England releases rather than original unrevised vintages ([docs/FORECAST_PROTOCOL.md](FORECAST_PROTOCOL.md)).
3. **2026 test-window merger (`RVJ -> RA7`, `2026-07-01`):** `RVJ` ceases reporting in `2026-07` (`2` absent targets excluded) while `RA7` experiences a `+59.6%` volume jump in `2026-07`–`2026-09`; primary metrics will include `RA7` honestly alongside a post-hoc sensitivity breakdown.
4. **Random Forest `n_jobs=2` floating-point rounding (`~7.3e-12`):** Parallel tree summation introduces sub-$10^{-11}$ floating-point variance with zero effect on 4-decimal metrics; team may keep `n_jobs=2` (exact match to teammate's doc) or lock `n_jobs=1` for bit-exact determinism upon approval.

### Remaining Integration Blockers (Must Complete Before Step 10B)
1. Commit, push, and merge `adamu/ridge-hgb-validation` (Step 9 + proposed freeze docs) into `main`.
2. Review and merge `origin/feature/random-forest-forecasting` (`15f13bc`) into `main`.
3. Explicitly approve the freeze (`freeze_status: approved_for_final_test`) before authorising Step 10B execution.
