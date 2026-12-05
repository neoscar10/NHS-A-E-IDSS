# N27 - Residual neural forecasting

## Hypothesis
A neural correction to a strong calendar-adjusted statistical forecast may learn residual variation more effectively than direct count prediction.

For each historical example calculate E01c using only the last three published months' daily rates multiplied by target-month days. Train on actual minus E01c. The final forecast is max(0, E01c + predicted correction). The target residual may be negative; clip only the final attendance forecast. Reuse N26 architectures and training settings exactly, with train-fold-only scaling. Compare direct and residual versions on identical provider-months, with the same seeds and epochs. E01c remains a standalone comparator. No actual evaluation outcome is passed into inference.

## Execution
Install requirements-n26.txt (now PyTorch 2.9.1). Open notebook 27 and run all or from repository root:

    python -m pytest -q tests/test_neural_forecasting.py tests/test_residual_neural_forecasting.py
    python -m src.models.residual_neural_forecasting --primary-only

The notebook defaults to seed 42 for the primary 2025 comparison; set SEEDS_TO_RUN=(42,43,44) for sensitivity. CLI without --primary-only runs all three seeds. Each seed needs 72 model fits over 12 months, so the full run is more computationally expensive. The `--retrospective` option scores 2026 with fixed settings. N27 builds on N26 validation results, so both periods inform exploratory research.

Outputs are versioned under outputs/models/residual_neural_forecasting. Export per-row predictions, baseline and correction, pooled/monthly metrics, seed-level scores, learning curves, fold cutoffs, metadata and file hashes. Provider-block paired bootstrap intervals report differences in MAE for residual vs direct and baseline. Negative difference favours the candidate; an interval crossing zero is inconclusive. Resampling providers does not capture all common temporal shocks and multiple comparisons are exploratory.

Run the notebook with verified local artefacts to reproduce the NHS results. Existing N26 output directories and Streamlit are unchanged. If residual learning does not help, retain that negative finding.
