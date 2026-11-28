# Random Forest Forecasting — NHS A&E IDSS

## 1. Introduction

This experiment investigates the effectiveness of Random Forest regression for forecasting monthly Type 1 Accident and Emergency attendance across NHS providers.

The objective is to improve attendance forecasting performance compared with existing latest-published and seasonal naive baseline methods while maintaining the project's publication-aware evaluation methodology.

## 2. Objectives

- Implement Random Forest regression using the approved historical features.
- Prevent temporal data leakage.
- Evaluate forecasting performance using expanding-window validation.
- Investigate suitable hyperparameter configurations.
- Compare forecasting performance against existing baselines.
- Identify monthly and provider-level forecasting limitations.
- Maintain compatibility with the existing NHS A&E IDSS architecture.

## 3. Dataset and provenance

The experiment uses the verified M06 historical dataset and the existing shared feature engineering pipeline.

| Attribute | Value |
|---|---|
| Raw monthly CSV files | 57 |
| Historical coverage | January 2022 – September 2026 |
| M06 dataset rows | 12,263 |
| M06 dataset columns | 35 |
| Historical feature rows | 5,599 |
| Historical feature columns | 32 |
| Approved predictor features | 13 |
| Validation observations | 1,452 |
| Validation providers | 121 |

Approved M06 run ID:

`20261121T204848Z_03520dac`

M06 CSV SHA256:

`16500cdcd05cb1cd4cac4e8b6b973c5586770696c2cf115f5157b9051a146aef`

Historical feature CSV SHA256:

`adfd18831c2d6e4151f9739fa387f0496f8438b3cbe0cbadba3314d7fe626d14`

The shared manifest and feature metadata are used to verify dataset integrity before model training.

## 4. Target variable

The regression target is:

`target_type1_attendances`

This represents the observed monthly Type 1 A&E attendance for an eligible NHS provider during the forecast target month.

## 5. Predictor features

The experiment uses the following 13 approved features:

| Feature | Description |
|---|---|
| type1_origin | Latest published attendance |
| type1_origin_lag_1 | One-month lag relative to origin |
| type1_origin_lag_2 | Two-month lag relative to origin |
| type1_origin_lag_3 | Three-month lag relative to origin |
| type1_origin_lag_12 | Twelve-month lag relative to origin |
| type1_target_lag_12 | Attendance for the same target month in the previous year |
| type1_origin_roll_mean_3 | Three-month rolling attendance mean |
| type1_origin_roll_mean_6 | Six-month rolling attendance mean |
| type1_origin_roll_mean_12 | Twelve-month rolling attendance mean |
| target_month | Target calendar month |
| target_days_in_month | Number of days in the target month |
| target_month_sin | Cyclical sine encoding of month |
| target_month_cos | Cyclical cosine encoding of month |

No additional predictor features were introduced, and the shared feature engineering implementation was not modified.

## 6. Random Forest methodology

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

Each tree is trained using a bootstrap sample of the training observations. The final regression prediction is obtained by averaging the predictions of the individual trees.

Random Forest was selected because it can model nonlinear relationships and interactions between historical attendance, seasonal patterns and calendar characteristics.

## 7. Publication-aware validation

The experiment uses chronological expanding-window validation rather than randomly shuffled cross-validation.

For a forecast target month T, the latest available attendance information corresponds to T−2.

For example, when forecasting January 2025, the latest permitted training target month is November 2024.

The January 2025 training fold contains 2,567 complete-core observations. Training data expands as additional historical observations become available.

Twelve independent models are trained for the January–December 2025 validation period, generating 121 predictions per month and 1,452 predictions overall.

Only complete-core, evaluable observations are used for validation.

The January–September 2026 test partition remains locked and is not evaluated.

## 8. Initial hyperparameter configuration

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 12 |
| min_samples_leaf | 5 |
| max_features | 1.0 |
| bootstrap | True |
| random_state | 42 |
| n_jobs | 2 |

The initial January 2025 training experiment produced the following in-sample diagnostics:

- MAE: 291.1923
- RMSE: 500.3846
- WAPE: 2.6195%

These training diagnostics are not directly comparable with out-of-sample validation performance.

## 9. Hyperparameter tuning

A controlled parameter search was conducted using the same publication-aware expanding-window validation strategy.

The investigated parameters were:

- Maximum tree depth: 8 and 12.
- Minimum samples per leaf: 3 and 5.

All other parameters remained fixed.

Four configurations were evaluated, requiring 48 monthly model fits.

| Rank | Max depth | Min samples leaf | MAE | RMSE | WAPE (%) |
|---|---:|---:|---:|---:|---:|
| 1 | 12 | 3 | 541.06 | 821.81 | 4.7316 |
| 2 | 12 | 5 | 543.38 | 823.17 | 4.7518 |
| 3 | 8 | 3 | 547.48 | 826.35 | 4.7877 |
| 4 | 8 | 5 | 547.75 | 825.43 | 4.7901 |

Overall validation MAE was used as the primary selection criterion, with RMSE and WAPE as secondary ranking criteria.

## 10. Selected hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 12 |
| min_samples_leaf | 3 |
| max_features | 1.0 |
| bootstrap | True |
| random_state | 42 |
| n_jobs | 2 |

The selected configuration reduced validation MAE by approximately 0.43% compared with the original Random Forest configuration.

## 11. Evaluation metrics

Three regression evaluation metrics were used.

### Mean Absolute Error (MAE)

The average absolute difference between actual and predicted attendance.

### Root Mean Squared Error (RMSE)

The square root of the average squared forecasting error. This metric penalises larger errors more heavily.

### Weighted Absolute Percentage Error (WAPE)

The sum of absolute forecasting errors divided by the sum of absolute actual attendance, multiplied by 100.

Lower values indicate better forecasting performance for all three metrics.

WAPE is a forecasting error metric and should not be interpreted as classification accuracy.

## 12. Validation results

| Model | MAE | RMSE | WAPE (%) |
|---|---:|---:|---:|
| Tuned Random Forest | 541.0604 | 821.8073 | 4.7316 |
| Original Random Forest | 543.3783 | 823.1723 | 4.7518 |
| Latest published (T−2) | 656.4428 | 914.6576 | 5.7406 |
| Seasonal naive (T−12) | 744.2810 | 1377.7764 | 6.5087 |

Compared with the strongest baseline, the tuned Random Forest achieved approximately:

- 17.58% lower MAE.
- 10.15% lower RMSE.
- 17.58% lower WAPE.

These results indicate improved aggregate forecasting performance on the 2025 validation dataset.

The improvement from hyperparameter tuning was modest, and statistical significance has not been established.

## 13. February 2025 error analysis

February was identified as a particularly challenging validation month.

| Attribute | Result |
|---|---:|
| Evaluated providers | 121 |
| Actual attendance | 1,241,931 |
| Predicted attendance | 1,391,542.73 |
| Mean signed error | +1,236.46 |
| Overpredicted providers | 118 |
| Underpredicted providers | 3 |
| Exact predictions | 0 |
| Top ten providers' share of absolute error | 18.69% |

Approximately 97.52% of evaluated providers were overpredicted.

The aggregate forecast exceeded observed attendance by approximately 12.05%.

The distribution of errors suggests widespread overprediction rather than errors being concentrated exclusively among a small number of providers.

Potential contributing factors include calendar month length, leap-year differences, seasonal demand changes and limited historical training examples. These explanations remain hypotheses requiring further investigation.

Prediction-level verification confirmed that Random Forest and both baseline methods were evaluated using identical provider-month observations, forecast decision dates and actual attendance values.

During February 2025, Random Forest achieved a WAPE of 13.6089%, compared with 14.1104% for the latest-published baseline and 8.1523% for the seasonal naive baseline.

Although Random Forest achieved the lowest aggregate forecasting error across the complete 2025 validation period, the seasonal naive method performed better during February. This finding highlights the potential value of investigating seasonal and hybrid forecasting approaches in future research.

## 14. Visualisations

The Random Forest notebook generates seven figures:

- Model comparison using MAE.
- Model comparison using RMSE.
- Model comparison using WAPE.
- Actual versus predicted attendance.
- Monthly aggregate actual versus predicted attendance.
- Monthly forecasting MAE.
- February residual distribution.

Aggregate attendance visualisations represent the evaluated providers rather than necessarily representing national NHS attendance totals.

## 15. Testing and verification

Thirteen dedicated Random Forest tests were implemented.

The tests cover:

- Correct metric calculations.
- Empty and non-finite prediction handling.
- Genuine zero attendance preservation.
- Undefined WAPE handling.
- Approved feature count.
- Validation period restrictions.
- Publication-aware training cutoffs.
- Prediction coverage and validity.
- Model reproducibility.

All 13 dedicated tests passed.

The complete local project test suite also passed, with 144 successful tests and zero failures.

## 16. Reproducibility

The experiment was developed using Python 3.12.10 within the project's virtual environment.

The original experiment can be reproduced using:

`python -m src.models.random_forest_experiment --mode initial`

The original validation experiment can be reproduced using:

`python -m src.models.random_forest_experiment --mode validation`

Hyperparameter tuning can be reproduced using:

`python -m src.models.random_forest_experiment --mode tuning`

After generating the original validation and tuning artefacts, execute:

`notebooks/10_random_forest.ipynb`

The notebook reproduces the selected configuration and generates the final tuned validation outputs and visualisations.

Run the dedicated tests using:

`python -m pytest tests/test_random_forest_experiment.py -v`

Run the complete test suite using:

`python -m pytest -q`

The approved M06 dataset and verified historical feature artefacts must be available before executing the experiment and its data-dependent tests.

## 17. Experimental output integrity

The following SHA256 hashes identify the locally generated tuned experimental artefacts.

| File | SHA256 |
|---|---|
| experiment_metadata.json | 150EB1DFC5B2A028CDCE976E180E1140D7456632B89E9AF529743E6CBDDAAA59 |
| february_error_analysis.csv | 02FBACC1D85CCA8AFF8D675D8D95E7AB71E4FA282045B41B29EF064C5B8C88C2 |
| model_comparison.csv | C6E500F08EA70968F92BB88A94AF6FB8744D05A3C5F222A65F8EC1BDA83E127F |
| monthly_metrics.csv | 715320324DBB94FA672F3D8FFB5F010A24152722C71919851A07B9336B30EA94 |
| provider_errors.csv | 78D86904BEEB9A31E6C61320FA7C25341B23CDD3E68CE2B824279048A709FF46 |
| validation_predictions.csv | 40528163B4633FEAA28AB679A33A4777242BB2B84BE48E2A4CA584AFFAF51D3C |

These hashes describe the recorded local run. Exact output hashes may differ across environments or serialization settings.

### Numerical reproducibility verification

The Random Forest notebook was independently re-executed using the same verified dataset, feature artefacts and selected hyperparameters.

All 1,452 provider-month predictions were compared against the original experimental outputs. Of these, 1,257 predictions were exactly identical, while 195 exhibited negligible floating-point differences.

The maximum absolute prediction difference was 1.091393642128 × 10⁻¹¹, and the mean absolute difference was 3.432528213303 × 10⁻¹³.

All prediction values matched within an absolute numerical tolerance of 1 × 10⁻⁸. Provider identifiers, forecast dates, actual attendance values and training cutoffs remained identical.

Although the generated CSV files had different SHA256 hashes, numerical reproducibility was successfully verified. The recorded hashes identify the original experimental run rather than requiring byte-for-byte equality across repeated executions.

## 18. Limitations

- The 2025 validation dataset was also used for hyperparameter selection.
- Independent performance on the locked 2026 test dataset remains unknown.
- Historical revisions may affect the reconstruction of information available at earlier forecast decision dates.
- Random Forest showed substantial systematic overprediction during February 2025.
- External factors such as weather, public holidays, disease outbreaks and operational changes were not explicitly investigated.
- Only four hyperparameter configurations were evaluated.
- Statistical significance of the observed improvements has not been established.
- Forecasting uncertainty and prediction intervals were not evaluated.

## 19. Future improvements

Potential future investigations include:

- Forecasting average daily attendance before converting predictions to monthly totals.
- Investigating leap-year and calendar-length effects.
- Evaluating seasonal forecasting bias.
- Investigating provider-specific forecasting behaviour.
- Assessing permutation feature importance.
- Developing prediction intervals.
- Comparing Random Forest with additional supervised regression methods.
- Conducting independent evaluation on the locked test partition after team approval.

## 20. Repository integration

All implementation work was conducted on the feature branch:

`feature/random-forest-forecasting`

The planned contribution consists of four files:

- `src/models/random_forest_experiment.py`
- `notebooks/10_random_forest.ipynb`
- `tests/test_random_forest_experiment.py`
- `docs/RANDOM_FOREST_METHODS.md`

Generated datasets, experimental outputs and virtual environment files are excluded from the contribution.

Integration into the main branch is subject to team review through a GitHub pull request.

## 21. Conclusion

The Random Forest experiment demonstrates improved aggregate validation forecasting performance compared with the existing latest-published and seasonal naive baseline methods.

The selected model achieved an MAE of 541.0604, an RMSE of 821.8073 and a WAPE of 4.7316%