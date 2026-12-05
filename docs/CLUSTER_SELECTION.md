# 15 | Final cluster selection and operational interpretation

Use N14 run `20261129T174106Z_3877866b`, pinned to its exact metadata SHA-256 and ten registered files. This stage does not refit preprocessing or centroids, tune thresholds or access 2026 data.

## Decision
Retain the predeclared P03 K-Means k=2 lead only if all N14 gates pass and its development-defined relative variability ordering persists in 2025. The alternative P02 K-Means k=2 is retained for comparison if eligible. Do not maximise silhouette across different feature geometries. Reconstruct balance, stability, coverage and distance-envelope share from saved tables; development proxy agreement is taken from the verified summary. This selection analysis uses verified saved evidence; an independent rerun is separate.

Raw profile medians and interquartile ranges are in original units; variability and admission rates are proportions. Assign descriptive labels from development CV medians, retain original numeric IDs and check ordering on 2025 validation. The smaller group is not a high-risk or high-volume category. Provider-month counts are not unique providers; providers can appear in both clusters. Historical revisions and changing provider codes constrain interpretation. Distance and margin are descriptive, not calibrated probabilities. No staffing or clinical recommendation follows directly from the clusters. N16 studies transitions and N17 tests incremental forecasting value.

## Execution
Restore the exact N14 folder under outputs/unsupervised/evaluation (including all ten hashed artefacts and metadata). Do not edit hashes to bypass verification. Run `python -m pytest -q tests/test_cluster_selection.py -rs`, then notebook 15 using the repository environment. Set CONFIRM_SELECTION to True only after reviewing the evidence and accepting the research selection. Default export status is owner_review_pending; the handover is not an approved operational release. N16 must verify the selection manifest and require confirmed selection before using the model. No existing output is overwritten. Outputs are versioned under outputs/unsupervised/selection.

Synthetic tests do not validate the actual NHS run; the audited-input test skips when its source is absent. The confirmed selection (K-Means, k = 2) is recorded in the archived N15 run and summarised in [cluster transitions](CLUSTER_TRANSITIONS.md) and the [project guide](TEAM_GUIDE.md).
