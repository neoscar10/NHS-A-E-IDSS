# 10 | Unsupervised data exploration

## Research purpose

Investigate whether provider-level demand magnitude, variability, recent change, admission burden and valid reported waiting-time pressure offer distinguishable dimensions for later unsupervised profiling. This stage evaluates candidate features, not cluster quality or forecasting accuracy. The unit is an NHS reporting organisation at an eligible monthly origin, not an individual hospital site or patient.

## Inputs and scope

- Accepted M06 provider calendar, loaded through `load_accepted_m06` and verified against `docs/model_input_manifest.json`.
- Shared timing in [FORECAST_PROTOCOL.md](FORECAST_PROTOCOL.md): origin = target minus two calendar months. Development exploration is conservatively restricted to origins through September 2024 (associated target through November 2024). The January 2025 forecast decision is 31 December 2024; the latest published report is November 2024. This exploration deliberately ends earlier than that information cutoff.
- Recompute eligibility using twelve consecutive observed calendar months and at least one positive Type 1 count. Preserve explicitly absent records and valid zeros. Do not filter by subsequent target availability.
- No validation or test rows enter exploratory tables, transformations or charts. The frozen extract contains revised historical reports, not archived as-of vintages. Earlier independently evaluated 2026 forecasts are not a pristine unseen test set for all contributors.

## Candidate descriptors

| Field | Definition / units |
| --- | --- |
| mean_daily_attendance_12m | Arithmetic mean of 12 monthly counts divided by days in the respective month; attendances/day |
| attendance_cv_12m | Population SD of monthly daily attendance divided by its mean |
| recent_demand_ratio | Mean daily attendance in latest three months divided by 12-month mean |
| demand_trend_12m | OLS slope of monthly daily attendance on month index, divided by 12-month mean; relative change per month |
| admission_rate_12m | Sum of Type 1 emergency admissions / sum of Type 1 attendances, requiring 12 valid monthly denominators and numerators |
| breach_rate_12m | Sum of Type 1 over-four-hour attendances / sum of corresponding attendance, requiring 12 valid months |
| breach_rate_change | Latest three-month weighted breach rate minus weighted 12-month rate; proportion difference |
| breach_rate_variability | Population SD of 12 valid monthly breach proportions |

Rates are proportions (0–1), not percentage points unless multiplied by 100. Zero attendance makes a monthly rate undefined; numerator > denominator is flagged invalid, not clipped. These strict complete-window requirements are proposed choices, not observed eligibility findings. The development report will quantify the exclusions. No imputation, scaling or feature selection is fitted in notebook 10.

Fourteen CRS field-test codes and the inclusive May 2023 endpoint follow the group's [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md). Mask all exempt observed months regardless of the recorded breach count; do not change M06. Exempt months affect rolling pressure coverage until they leave the trailing window. Treat this as a documented reporting mask; independently check NHS publication notes before external reporting. DTA measures are excluded because their service scope and denominators are not established here.

## Comparison design for notebook 11

FS01 = scale only; FS02 = behaviour + admissions; FS03 = scale + behaviour + admissions; FS04 = FS03 + valid pressure. Assess missingness, distributions, Pearson/Spearman correlations with pairwise denominators and monthly coverage. Compare feature sets on common eligible rows as well as separately reporting coverage. Use development evidence only to decide transformations; freeze the protocol before 2025 validation and do not tune on 2026. Provider-months overlap in their histories; correlations are descriptive, not independent inferential observations. Later stability analysis should resample providers or time blocks.

## Run

Use the existing local registered M06 manifest and the project Python environment. From repository root:

```powershell
python -m pytest -q tests/test_unsupervised_exploration.py -rs
```

Open `notebooks/10_unsupervised_data_exploration.ipynb`, select the project kernel and Run All. Alternatively execute a local copy with nbconvert if installed. The notebook writes optional versioned CSV tables and metadata under the ignored `outputs/unsupervised/exploration/` directory. The tracked notebook has empty outputs until executed. The executed results are in the archived exploration run under `outputs/unsupervised/exploration/`.

Source: [NHS England A&E attendances and emergency admissions](https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/); [DATA_DICTIONARY.md](DATA_DICTIONARY.md); [COHORT_METHODOLOGY.md](COHORT_METHODOLOGY.md).
