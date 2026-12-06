# 11 | Operational feature engineering and preprocessing

## Evidence and decisions
Notebook 10 recorded 2,695 development origins across 124 provider codes. Five demand/admission descriptors were complete; three pressure descriptors were complete for 2,457 origins, with 238 missing due to CRS-exempt months in trailing windows. The recorded Spearman correlation between recent demand ratio and normalised trend was 0.875474 (n=2,695). Recorded skewness was 1.5657 for daily attendance and 3.6770 for CV. These are notebook 10 observations, not new notebook 11 results.

Retain all eight descriptors and original FS01–FS04. FS02-R removes trend from FS02; FS03-R removes trend from FS03 (primary candidate); FS04-R removes trend from FS04. See [UNSUPERVISED_EXPLORATION.md](UNSUPERVISED_EXPLORATION.md) for exact formulae. No identifiers, timestamps, future target labels or continuity classifications are predictor inputs. Four-hour mask and valid monthly denominators are inherited unchanged. No imputation, winsorisation or automatic outlier removal.

## Preprocessing comparison
P01: StandardScaler. P02: deterministic natural log1p of daily attendance and log1p of CV expressed in percent (100 × fractional CV), then StandardScaler; other descriptors remain unchanged, including signed trend and breach changes. CV percentage units are deliberate so the transform is not nearly linear at small fractional values. P03: RobustScaler using median and IQR (25th–75th percentile). All fitted parameters are learned separately for each feature set and population using only development data. P02 is identical to P01 for feature sets containing neither transformed feature; all present sets contain at least one. No scaler is selected by skewness alone.

Native populations report each feature set's complete cases. Common populations use completeness across all eight original features, even for reduced sets; refit each scaler on the same common development rows. Compare clustering configurations on identical rows where relevant. Coverage loss is reported separately. Seven feature sets × two populations × three transforms = 42 registered configurations; duplicate populations/configurations are retained for an explicit comparison grid, not treated as independent evidence.

## Temporal protection
Fit cutoff is September 2024 origin (associated November 2024 target), matching notebook 10. The shared reporting protocol uses origin = target minus two months. October 2024 origin is outside this conservative development fit; validation target year 2025 corresponds to November 2024–October 2025 origins and test target year 2026 (through September) to November 2025–July 2026 origins. August–September 2026 origins have future targets. Notebook 11 does not transform or display validation/test records. Later stages explicitly request the relevant as-of history and use the frozen development transform; do not refit on held-out observations. Fold-specific supervised training must separately respect publication-aware cutoffs. Revised historical inputs remain an approximation of as-of availability and earlier forecasting experiments have used 2026 data.

The N10 module now exposes a generic cutoff-bound history function while retaining its development-only wrapper and default guard. N11 calls the same validated formulas, not a duplicate implementation. New tests verify historical invariance and parity. Raw M06 is not edited.

## Run and handoff
From the project root, with the accepted local M06 manifest and existing environment:
```powershell
python -m pytest -q tests/test_unsupervised_exploration.py tests/test_unsupervised_features.py -rs
python -m pytest -q -rs
```
Open notebook 11 and Run All or run `python -m src.data.unsupervised_features` for the export-only workflow. Unique ignored outputs under `outputs/unsupervised/features/` contain raw development profiles, configuration summary, keyed matrices, all-row eligibility ledgers, fitted preprocessors and a JSON contract with hashes, parameters and environment. Joblib files must only be loaded from trusted local runs; do not load arbitrary pickle files. Before notebook 12, review actual output, choose a specific verified run ID and preserve evidence. No cluster quality, selected k or forecasting performance is claimed here.
