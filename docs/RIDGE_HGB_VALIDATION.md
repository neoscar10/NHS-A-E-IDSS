# Ridge Regression and Histogram Gradient Boosting — Phase B Step 9 Validation Report

## 1. Study Objective and Scope

This document records **Phase B, Step 9** of the NHS Accident and Emergency Intelligent Decision Support System (IDSS) modelling roadmap: publication-aware expanding-window validation, conservative hyperparameter tuning, and 13-versus-19 feature ablation strictly for the two assigned supervised regression families:

1. **Ridge Regression** (`StandardScaler` + `Ridge` inside a scikit-learn `Pipeline`)
2. **Histogram Gradient Boosting** (`HistGradientBoostingRegressor` with `early_stopping=False`, `random_state=42`)

- **Implementation:** [src/models/validation_ridge_hgb.py](../src/models/validation_ridge_hgb.py)
- **Automated tests:** [tests/test_validation_ridge_hgb.py](../tests/test_validation_ridge_hgb.py)
- **Companion notebook:** [notebooks/11_ridge_hgb_validation.ipynb](../notebooks/11_ridge_hgb_validation.ipynb)
- **Git-ignored evidence outputs:** `outputs/validation/ridge_hgb/`
- **Scope boundary:** Random Forest is developed independently by another teammate (`feature/random-forest-forecasting`), and unsupervised clustering is developed independently by Manel. **Final test targets (`2026-01` – `2026-09`) were strictly untouched (`test_evaluated: false`).**

### Rationale for Selecting Ridge and Histogram Gradient Boosting

- **Ridge Regression** provides a transparent, computationally lightweight linear benchmark with L2 shrinkage designed to stabilise highly collinear attendance lags and rolling means (`type1_origin`, lags 1–3/12, 3/6/12-month rolling averages) while extrapolating linearly across scale shifts and large-volume trusts.
- **Histogram Gradient Boosting (`HistGradientBoostingRegressor`)** provides a fast, deterministic nonlinear tree ensemble capable of modelling multiplicative interactions (e.g., provider demand scale $\times$ month length and seasonality) without feature scaling. Disabling `early_stopping=False` guarantees that scikit-learn never performs an internal random validation split that would violate chronological evaluation discipline.

---

## 2. Forecasting Horizon, Publication-Awareness Rules, and Dataset Provenance

All feature definitions, chronological partitions, baseline scoring functions, and core estimator pipelines are reused directly without modifying [src/models/feature_engineering.py](../src/models/feature_engineering.py), [src/models/evaluation_splits.py](../src/models/evaluation_splits.py), [src/models/baselines.py](../src/models/baselines.py), or [src/models/supervised_models.py](../src/models/supervised_models.py).

- **Target variable:** `target_type1_attendances` (monthly provider-level Type 1 A&E attendances).
- **Forecast timing (`docs/FORECAST_PROTOCOL.md`):** Forecast issued on decision date $d_T = T - 1\text{ day}$ (final calendar day of month $T - 1$). Latest published NHS England report available on $d_T$ is **$o = T - 2$** (month $T - 1$ is unpublished until the 2nd/3rd Thursday of month $T$).
- **Publication-aware expanding-window rule (`docs/EVALUATION_PROTOCOL.md`):**
  - For each validation target month $T \in \{\text{2025-01}, \dots, \text{2025-12}\}$, training uses only observed targets with **`target_period <= T - 2`** and `evaluation_eligible == True`.
  - Earlier 2025 labels legitimately enter later 2025 training folds once they would have been published (e.g., `2025-01` enters the `2025-03` training fold; `2025-08` enters the `2025-10` training fold).
  - Unpublished $T - 1$ and target $T$ labels never enter training or preprocessing.
  - Every monthly fold fits a brand-new `Pipeline` instance (`StandardScaler` is refitted solely on that fold's `X_train` for Ridge; verified programmatically via `scaler.n_samples_seen_ == len(train_df)` and exact fold-mean checks).
- **Frozen dataset provenance:**
  - **M06 CSV:** `.work/rebuild/data/processed/m06/20261121T204848Z_03520dac/ae_provider_calendar_final.csv` (`sha256: 16500cdcd05cb1cd4cac4e8b6b973c5586770696c2cf115f5157b9051a146aef`)
  - **Step 5 Feature CSV:** `outputs/features/m06_historical_features.csv` (`5,599` rows, `sha256: adfd18831c2d6e4151f9739fa387f0496f8438b3cbe0cbadba3314d7fe626d14`)
- **Eligible 2025 validation population:** **`1,452` scored provider-months** across **`121` distinct providers** (`12` months $\times$ `121` providers; `2` absent target rows for dissolved trust `RAP` in `2025-01` and `2025-02` are excluded without zero-imputation). All `1,452` validation rows have 100% complete core and optional features.

### Twelve Monthly Expanding-Window Cutoffs (`2025-01` – `2025-12`)

Training rows missing any active predictor are excluded without imputation (`124` rows in `2023-02` missing `type1_origin_lag_12`). Training-row counts are **identical** between `core_13` and `full_19` on every fold:

| Target Month ($T$) | Decision Date ($d_T$) | Latest Published ($o = T - 2$) | Excluded Unpublished ($T - 1$) | Fitted Training Range | Fitted Training Rows (`core_13` & `full_19`) | Evaluable Validation Providers |
| --- | --- | --- | --- | --- | ---: | ---: |
| `2025-01` | `2024-12-31` | `2024-11` | `2024-12` (122 rows) | `2023-03` – `2024-11` | 2,567 | 121 *(excl. `RAP`)* |
| `2025-02` | `2025-01-31` | `2024-12` | `2025-01` (121 rows) | `2023-03` – `2024-12` | 2,689 | 121 *(excl. `RAP`)* |
| `2025-03` | `2025-02-28` | `2025-01` | `2025-02` (121 rows) | `2023-03` – `2025-01` | 2,810 | 121 |
| `2025-04` | `2025-03-31` | `2025-02` | `2025-03` (121 rows) | `2023-03` – `2025-02` | 2,931 | 121 |
| `2025-05` | `2025-04-30` | `2025-03` | `2025-04` (121 rows) | `2023-03` – `2025-03` | 3,052 | 121 |
| `2025-06` | `2025-05-31` | `2025-04` | `2025-05` (121 rows) | `2023-03` – `2025-04` | 3,173 | 121 |
| `2025-07` | `2025-06-30` | `2025-05` | `2025-06` (121 rows) | `2023-03` – `2025-05` | 3,294 | 121 |
| `2025-08` | `2025-07-31` | `2025-06` | `2025-07` (121 rows) | `2023-03` – `2025-06` | 3,415 | 121 |
| `2025-09` | `2025-08-31` | `2025-07` | `2025-08` (121 rows) | `2023-03` – `2025-07` | 3,536 | 121 |
| `2025-10` | `2025-09-30` | `2025-08` | `2025-09` (121 rows) | `2023-03` – `2025-08` | 3,657 | 121 |
| `2025-11` | `2025-10-31` | `2025-09` | `2025-10` (121 rows) | `2023-03` – `2025-09` | 3,778 | 121 |
| `2025-12` | `2025-11-30` | `2025-10` | `2025-11` (121 rows) | `2023-03` – `2025-10` | 3,899 | 121 |

---

## 3. Feature Sets, Prediction Policy, and Predefined Tuning Grid

- **Feature Set A (`core_13`, `CORE_FEATURE_COLUMNS`):** `type1_origin`, `type1_origin_lag_1`, `type1_origin_lag_2`, `type1_origin_lag_3`, `type1_origin_lag_12`, `type1_target_lag_12`, `type1_origin_roll_mean_3`, `type1_origin_roll_mean_6`, `type1_origin_roll_mean_12`, `target_month`, `target_days_in_month`, `target_month_sin`, `target_month_cos`.
- **Feature Set B (`full_19`, `ALL_FEATURE_COLUMNS`):** All 13 core predictors plus the 6 published operational indicators (`type1_emergency_admissions_origin`, `type1_emergency_admissions_roll_mean_3`, `type1_admission_rate_origin`, `type1_over_4hrs_origin`, `type1_within_4hrs_rate_origin`, `type1_within_4hrs_rate_roll_mean_3`).
- **Strictly excluded from predictors:** `org_code`, `target_year`, date/provenance metadata, unpublished $T - 1$ / contemporaneous $T$ measures, and retrospective continuity flags.
- **Prediction clipping policy:** Fixed domain rule `prediction = max(0.0, raw_prediction)` via `predict_with_model(..., clip_non_negative=True)`, preserving `raw_prediction` and `was_clipped`. Across all `17,424` validation predictions (`12` configurations $\times$ `1,452` rows), **`0` predictions required clipping** (min raw prediction `3,689.25`, max `36,709.99`).
- **Metrics (`compute_regression_metrics`):** Overall MAE, RMSE, and volume-weighted WAPE ($100 \times \sum |y - \hat{y}| / \sum |y|$) computed over the common `1,452` validation observations.
- **Predefined conservative hyperparameter grid:**
  - **Ridge:** `alpha` $\in \{1.0,\ 10.0\text{ (Step 8 default)},\ 100.0\}$
  - **HistGradientBoosting (`early_stopping=False`, `random_state=42`, `l2_regularization=1.0`):**
    - `HGB-A` (Step 8 default): `learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=20`
    - `HGB-B` (smaller trees): `learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=20`
    - `HGB-C` (faster learning rate / larger leaf): `learning_rate=0.10`, `max_iter=150`, `max_leaf_nodes=31`, `min_samples_leaf=30`
- **Predefined selection rule (established prior to inspecting results):** Lowest overall 2025 validation MAE on the common `1,452` observations, supported by RMSE and cross-month/provider consistency, with a `0.5%` relative MAE parsimony tie-breaker favouring simpler feature sets (`core_13` over `full_19`) and simpler model structures when scores are practically indistinguishable.

---

## 4. Stage 9A — Untuned Step 8 Default Results (`core_13`) vs Baselines

| Model / Baseline | Configuration ID | Feature Set | MAE | RMSE | WAPE (%) | MAE vs Latest-Published (`T - 2`) | RMSE vs Latest-Published (`T - 2`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Latest-published baseline (`T - 2`)** | `baseline_latest_published_t_minus_2` | Baseline | 656.44 | 914.66 | 5.74% | — | — |
| **Seasonal naive baseline (`T - 12`)** | `baseline_seasonal_naive_t_minus_12` | Baseline | 744.28 | 1,377.78 | 6.51% | +87.84 (+13.38%) | +463.12 (+50.63%) |
| **Ridge (Step 8 default, `alpha=10.0`)** | `ridge_alpha_10__core_13` | `core_13` | **571.96** | **839.04** | **5.00%** | **-84.48 (-12.87%)** | **-75.61 (-8.27%)** |
| **HGB-A (Step 8 default)** | `hgb_a_default__core_13` | `core_13` | **538.06** | **814.54** | **4.71%** | **-118.38 (-18.03%)** | **-100.12 (-10.95%)** |

Both untuned Step 8 models substantially outperform both deterministic baselines across MAE, RMSE, and WAPE on the exact same `1,452` observations. Combining recent attendance level with calendar length (`target_days_in_month`) and seasonal lags (`type1_target_lag_12`, cyclical month encoding) resolves the month-length penalty of `T - 2` while avoiding the severe structural-shift lag of `T - 12`.

---

## 5. Stage 9B — Complete Hyperparameter Tuning & 13-vs-19 Feature Ablation Results

All 12 evaluated configurations (`6` hyperparameter settings $\times$ `2` feature sets) are preserved below on the exact common `1,452`-row 2025 validation sample (`test_evaluated = False`):

| Model | Configuration ID | Feature Set | Stage | MAE | RMSE | WAPE (%) | MAE vs `T - 2` Baseline | RMSE vs `T - 2` Baseline | Mean Signed Error |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGradientBoosting** | **`hgb_b_smaller_trees__core_13`** *(Selected)* | `core_13` | Tuning | **520.81** | **795.18** | **4.55%** | **-135.64 (-20.66%)** | **-119.48 (-13.06%)** | +111.41 |
| HistGradientBoosting | `hgb_b_smaller_trees__full_19` | `full_19` | Ablation | 522.54 | 796.71 | 4.57% | -133.90 (-20.40%) | -117.95 (-12.90%) | +101.97 |
| HistGradientBoosting | `hgb_a_default__core_13` | `core_13` | Default | 538.06 | 814.54 | 4.71% | -118.38 (-18.03%) | -100.12 (-10.95%) | +119.12 |
| HistGradientBoosting | `hgb_a_default__full_19` | `full_19` | Ablation | 538.93 | 815.06 | 4.71% | -117.51 (-17.90%) | -99.60 (-10.89%) | +111.84 |
| HistGradientBoosting | `hgb_c_lr010_leaf30__full_19` | `full_19` | Ablation | 554.52 | 839.34 | 4.85% | -101.93 (-15.53%) | -75.32 (-8.23%) | +114.11 |
| HistGradientBoosting | `hgb_c_lr010_leaf30__core_13` | `core_13` | Tuning | 563.47 | 855.97 | 4.93% | -92.98 (-14.16%) | -58.69 (-6.42%) | +116.40 |
| **Ridge** | **`ridge_alpha_100__core_13`** *(Selected)* | `core_13` | Tuning | **538.27** | **813.05** | **4.71%** | **-118.17 (-18.00%)** | **-101.60 (-11.11%)** | +91.22 |
| Ridge | `ridge_alpha_100__full_19` | `full_19` | Ablation | 561.29 | 833.73 | 4.91% | -95.15 (-14.49%) | -80.93 (-8.85%) | +96.09 |
| Ridge | `ridge_alpha_10__core_13` | `core_13` | Default | 571.96 | 839.04 | 5.00% | -84.48 (-12.87%) | -75.61 (-8.27%) | +128.47 |
| Ridge | `ridge_alpha_10__full_19` | `full_19` | Ablation | 581.77 | 845.80 | 5.09% | -74.68 (-11.38%) | -68.86 (-7.53%) | +132.08 |
| Ridge | `ridge_alpha_1__core_13` | `core_13` | Tuning | 593.24 | 868.34 | 5.19% | -63.20 (-9.63%) | -46.32 (-5.06%) | +149.28 |
| Ridge | `ridge_alpha_1__full_19` | `full_19` | Ablation | 599.37 | 870.50 | 5.24% | -57.07 (-8.69%) | -44.16 (-4.83%) | +154.53 |

### Paired 13-vs-19 Feature Ablation Findings

Training-row counts were **100% identical** between `core_13` and `full_19` across all 12 monthly folds (`2,567` in `2025-01` to `3,899` in `2025-12`), eliminating any sample-size confound:

| Model | Hyperparameter Config | `core_13` MAE | `full_19` MAE | MAE Change (`full - core`) | `core_13` RMSE | `full_19` RMSE | Ablation Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Ridge | `ridge_alpha_100` | 538.27 | 561.29 | +23.02 (+4.28%) | 813.05 | 833.73 | **Worsened** |
| Ridge | `ridge_alpha_10` | 571.96 | 581.77 | +9.80 (+1.71%) | 839.04 | 845.80 | **Worsened** |
| Ridge | `ridge_alpha_1` | 593.24 | 599.37 | +6.13 (+1.03%) | 868.34 | 870.50 | **Worsened** |
| HGB | `hgb_b_smaller_trees` | 520.81 | 522.54 | +1.74 (+0.33%) | 795.18 | 796.71 | **Marginal (+worsened)** |
| HGB | `hgb_a_default` | 538.06 | 538.93 | +0.88 (+0.16%) | 814.54 | 815.06 | **Marginal (+worsened)** |
| HGB | `hgb_c_lr010_leaf30` | 563.47 | 554.52 | -8.95 (-1.59%) | 855.97 | 839.34 | Improved *(weakest HGB)* |

**Interpretation & NHS CRS Data Limitation:** Adding the 6 optional operational indicators (emergency admissions and 4-hour performance) **did not improve** either selected model: it consistently degraded Ridge (`+1.03%` to `+4.28%` MAE) and slightly degraded the top two HGB configurations (`+0.16%` to `+0.33%` MAE). Two structural factors explain this honestly without making causal claims:
1. Emergency admissions and over-4-hour counts are highly collinear with Type 1 attendance volume, adding estimator variance in Ridge rather than orthogonal demand signal.
2. As documented in [docs/FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md), **14 eligible trusts reported `type1_over_4hrs = 0` (`100%` within-4-hour compliance) through `2023-05`** (`84` training rows) under NHS England's Clinical Review of Standards (CRS) field-testing exemption rather than a genuine absence of waiting-time pressure. That non-stationary reporting regime introduces historical noise into 4-hour features trained on 2023 data.

---

## 6. Critical Diagnostics (Monthly, Provider, Structural Changes, Model Behaviour)

### A. Monthly 2025 Performance (`121` providers per month)

| Month | Latest-Pub (`T - 2`) MAE / WAPE | Seasonal (`T - 12`) MAE / WAPE | `Ridge-100 (core_13)` MAE / WAPE | `HGB-B (core_13)` MAE / WAPE |
| --- | ---: | ---: | ---: | ---: |
| `2025-01` | 798.4 / 7.28% | **786.5 / 7.17%** | 836.4 / 7.63% | 926.3 / 8.45% |
| `2025-02` | 1,448.3 / 14.11% | **836.7 / 8.15%** | 1,210.2 / 11.79% | 1,269.8 / 12.37% |
| `2025-03` | 803.4 / 6.85% | 745.2 / 6.36% | 410.2 / 3.50% | **379.7 / 3.24%** |
| `2025-04` | 1,014.3 / 9.06% | 757.9 / 6.77% | **430.7 / 3.85%** | 545.3 / 4.87% |
| `2025-05` | **284.9 / 2.43%** | 649.8 / 5.54% | 404.8 / 3.45% | 399.0 / 3.40% |
| `2025-06` | 377.9 / 3.28% | 673.0 / 5.84% | 398.7 / 3.46% | **349.4 / 3.03%** |
| `2025-07` | **299.8 / 2.53%** | 742.2 / 6.27% | 361.8 / 3.05% | 393.1 / 3.32% |
| `2025-08` | 485.7 / 4.35% | 806.3 / 7.22% | 520.9 / 4.66% | **377.2 / 3.38%** |
| `2025-09` | 481.9 / 4.21% | 796.8 / 6.96% | **263.4 / 2.30%** | 331.7 / 2.90% |
| `2025-10` | 920.4 / 7.68% | 806.0 / 6.73% | 565.6 / 4.72% | **439.7 / 3.67%** |
| `2025-11` | 484.8 / 4.13% | 670.6 / 5.71% | 488.1 / 4.16% | **384.3 / 3.28%** |
| `2025-12` | 477.4 / 4.10% | 660.4 / 5.68% | 568.4 / 4.89% | **454.1 / 3.90%** |

- **Where supervised models excel:** Months with strong calendar-length or seasonal shifts (`2025-03`, `2025-04`, `2025-09`, `2025-10`), where `Ridge-100` and `HGB-B` reduce MAE by `38%`–`58%` relative to `Latest-published (T - 2)`.
- **Where baselines remain competitive:** Early winter `2025-01` and `2025-02` (where `RAL` and `RWD` undergo unobservable `2025-01-01` step jumps and `2025-02` is a 28-day month; Seasonal Naive leads both months) and stable 31-day summer months `2025-05` and `2025-07` (where `T - 2` carries minimal calendar distortion and achieves `2.43%`–`2.53%` WAPE). Notice also that both models exhibit mild positive overall bias (`+91` to `+111` attendances/month), driven partly by post-2023 upward attendance drift in the training window relative to early-2025 winter dips.

### B. Provider-Level Error Distribution and Volume Quartiles

- **Error dispersion (`121` providers):** Median provider MAE drops from `590.8` (`Latest-published`) to **`435.3`** (`Ridge-100`) and **`430.2`** (`HGB-B`); 90th-percentile provider MAE drops from `1,036.5` to `932.5` (`Ridge-100`) and `873.1` (`HGB-B`).
- **Volume-quartile pattern:** Both selected models outperform `Latest-published (T - 2)` across **every** volume quartile:
  - `Q1_lowest` (mean `6,177`/mo): `Latest-Pub` MAE `422.8` (`7.01%` WAPE) → `HGB-B` `336.3` (`5.50%`), `Ridge-100` `354.8` (`5.83%`).
  - `Q2_lower_mid` (mean `9,057`/mo): `Latest-Pub` `517.7` (`5.71%`) → `HGB-B` `378.7` (`4.17%`), `Ridge-100` `385.6` (`4.25%`).
  - `Q3_upper_mid` (mean `11,778`/mo): `Latest-Pub` `661.1` (`5.62%`) → `HGB-B` `516.2` (`4.37%`), `Ridge-100` `553.3` (`4.69%`).
  - `Q4_highest` (mean `18,905`/mo): `Latest-Pub` `1,032.0` (`5.41%`) → `HGB-B` `858.2` (`4.46%`, RMSE `1,101.2`), `Ridge-100` `865.5` (`4.47%`, **RMSE `1,075.4`**).
  - Absolute error rises with provider volume while relative WAPE is highest in `Q1_lowest` due to smaller denominators and higher relative monthly variance.

### C. Structural Changes & Linear Extrapolation vs Tree Boundaries

Post-hoc cohort sensitivity (comparing the primary `121`-provider cohort against Step 3's `109`-provider sensitivity cohort without the `12` continuity-flagged trusts) reveals an important mechanistic contrast:

| Configuration | Primary Cohort (`121` trusts, `1,452` rows) MAE / RMSE / WAPE | Sensitivity Subset (`109` trusts, `1,308` rows) MAE / RMSE / WAPE | Continuity-Flagged Subset (`12` trusts, `144` rows) MAE / RMSE / WAPE |
| --- | ---: | ---: | ---: |
| `Latest-published (T - 2)` | 656.44 / 914.66 / 5.74% | 637.47 / 862.82 / 5.67% | 828.78 / 1,293.65 / 6.28% |
| `Seasonal naive (T - 12)` | 744.28 / 1,377.78 / 6.51% | 611.73 / 951.60 / 5.44% | 1,948.29 / 3,303.87 / 14.77% |
| `Ridge-100 (core_13)` | 538.27 / 813.05 / 4.71% | 497.10 / **703.54** / 4.42% | 912.28 / 1,472.98 / 6.92% |
| `HGB-B (core_13)` | **520.81 / 795.18 / 4.55%** | **493.16** / 724.27 / **4.39%** | **771.90 / 1,269.24 / 5.85%** |

- **Post-merger / step-change trusts (`RAL`, `RWD`, `RTK`):**
  - **`RAL`** (Royal Free London absorbed `RAP` on `2025-01-01`; 2025 mean `25,715`/mo): Both models miss `2025-01` (`24,850` actual vs `17,668` Ridge / `18,030` HGB) and `2025-02` because the merger occurred after the `2024-11`/`2024-12` origin dates. Notably, across 2025 **`HGB-B` adapts faster (`MAE 2,195.4`, bias `-2,100`) than `Ridge-100` (`MAE 2,964.2`, bias `-2,908`)**, and the same pattern appears for **`RWD`** (`2025-01` documented Type 1 step-up: `HGB-B` MAE `1,487.6` vs `Ridge-100` `2,047.9`). Because `RAL`'s post-merger volume (`~25.7k`) still lies below the largest NHS trust (`RRK`, `~34.6k`), HGB did not hit its upper tree ceiling on `RAL`; instead, strong L2 regularisation (`alpha=100`) caused Ridge to retain substantial weight on longer pre-merger lags and 12-month rolling averages, slowing post-break adjustment. On **`RTK`** (documented `2025-04` Type 1 step-down), both models show nearly identical MAE (`1,095.5` Ridge vs `1,096.2` HGB) and both temporarily lag `Latest-published (T - 2)` (`923.1`).
- **Top-of-distribution extrapolation (`RRK`, University Hospitals Birmingham, mean `34,556`/mo):**
  - Here the classic linear-vs-tree trade-off is clearly observed: **`Ridge-100` extrapolates nearly unbiasedly** (`mean_signed_error = +139.0`, MAE `1,330.3`), whereas **`HGB-B` exhibits systematic downward boundary compression** (`mean_signed_error = -886.8`, MAE `1,373.7`) because histogram leaf values average over top-bin observations and cannot extrapolate above historical maxima.
  - On the clean `109`-provider sensitivity cohort, `Ridge-100` and `HGB-B` achieve nearly identical MAE (`497.10` vs `493.16`), and `Ridge-100` achieves lower RMSE (`703.54` vs `724.27`).
- **Non-flagged high-error providers (`RAJ`, `RYR`, `RX1`, `RWF`, `RTG`):** High absolute error alone does not prove a structural merger; high-volume trusts (`RAJ` `~29.4k`/mo, `RYR` `~26.4k`/mo) naturally have larger attendance counts while keeping moderate relative WAPE (`4.89%`–`5.89%`).
- **Operational trade-offs:** `Ridge-100` fits in milliseconds, is fully transparent via 13 standardised coefficients, and extrapolates linearly at the upper tail (`RRK`); `HGB-B` achieves the lowest overall MAE (`520.81`, `-3.24%` below `Ridge-100`) and adapts faster after mid-range structural breaks (`RAL`, `RWD`), at the cost of higher training compute and leaf-boundary compression on extreme-volume trusts.

---

## 7. Selected Configurations and Methodological Limitations

Applying the predefined selection rule to the 2025 validation set selects:

1. **Selected Ridge configuration:** **`ridge_alpha_100__core_13`** (`StandardScaler` + `Ridge(alpha=100.0)`, 13 core features) — **MAE 538.27, RMSE 813.05, WAPE 4.71%** (`-18.00%` MAE vs Latest-published baseline; `-5.89%` MAE improvement over Step 8 `alpha=10.0`).
2. **Selected Histogram Gradient Boosting configuration:** **`hgb_b_smaller_trees__core_13`** (`learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42`, 13 core features) — **MAE 520.81, RMSE 795.18, WAPE 4.55%** (`-20.66%` MAE vs Latest-published baseline; `-3.21%` MAE improvement over Step 8 `HGB-A`).

### Limitations & Risks to Carry Forward
1. **Retrospective 2025 model-selection bias:** While every monthly fit strictly respected `target_period <= T - 2`, choosing `alpha=100.0`, `max_leaf_nodes=15`, and `core_13` by aggregating all 12 months of 2025 performance is retrospective model development — these hyperparameters would not have been known in January 2025. Independent unbiased evaluation therefore depends on the untouched 2026 test set.
2. **Edge of Ridge `alpha` grid:** Because MAE improved monotonically from `alpha=1.0` (`593.24`) $\to$ `10.0` (`571.96`) $\to$ `100.0` (`538.27`), the conservative grid ends at `100.0`. We intentionally stop at the predefined grid rather than expanding the search iteratively on 2025 validation (which would increase validation overfitting risk).
3. **Post-revision snapshot:** As disclosed in [docs/FORECAST_PROTOCOL.md](FORECAST_PROTOCOL.md), `43 / 57` raw NHS England CSVs are revised releases rather than unrevised historical point-in-time vintages.
4. **No final production model declared yet:** Final model comparison requires aligning these outputs with the teammate's independent Random Forest validation (`feature/random-forest-forecasting`) before locking specifications for a single final-test run on `2026-01` – `2026-09`.

---

## 8. Reproducibility & Integration with Random Forest Outputs

- **Reproduce all Step 9 outputs:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.models.validation_ridge_hgb
  ```
- **Run automated Step 9 + full regression tests:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Cross-model comparison schema:** `outputs/validation/ridge_hgb/validation_predictions.csv` uses the exact shared schema `org_code, origin_period, decision_date, target_period, actual_type1_attendances, model_name, feature_set, configuration_id, raw_prediction, prediction, was_clipped, error, abs_error`, and `configuration_scores.csv` records `model_name, feature_set, configuration_id, partition, n_observations, n_providers, mae, rmse, wape_pct, test_evaluated`. Random Forest predictions scored on the identical `1,452` validation keys can be concatenated directly for unified model selection prior to the 2026 final test.
- **Final test status:** **Explicitly confirmed NOT evaluated (`test_evaluated: false`).**
