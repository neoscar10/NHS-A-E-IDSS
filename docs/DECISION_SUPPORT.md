# 20 | Decision-support engine

N20 integrates the verified N15, N17, N18 and N19 evidence into a reusable Python API. This research prototype has two clearly separated modes: retrospective demonstrations (January–September 2026, matched scored provider-months) and newly generated forecasts for October/November 2026, unlabelled in the frozen M06 snapshot. These months are historical at the time of development; neither mode claims a live or prospective evaluation. No new dataset is downloaded. The module verifies all registered N19 hashes and reconciles intervals, reliability and SHAP summaries against prior evidence. It verifies the frozen N15 model as well.

## Default and comparison
E02 HGB is the proposed default for the prototype, based on N18 retrospective performance; E05 is the unchanged validation-selected hybrid research model. This post-retrospective design choice is not an independently validated winner. E01 and E03 remain available. No feature/parameter/threshold tuning. Each record contains explicit provider code, origin, target, decision date, prediction, both nominal intervals, frozen cluster label, distance, margin, envelope flag, retrospective group reliability context, SHAP or baseline formula, source fingerprints and limitations. Actual outcomes are excluded by default and only available as a separate opt-in retrospective field. Snapshot mode computes elapsed state duration and previous state from trailing history only. Unavailable rows return a null forecast and reason; no invented zero or fallback.

## Snapshot inference
Use exact accepted M06/feature hashes. Build frozen profiles through September 2026; each profile uses only its own trailing origin history. For target T, train on observed targets through T-2 and require the same complete E06 predictor intersection for all four configurations. Use eval_all_df (not eval_evaluable_df) for genuinely unlabelled snapshot forecasts. Never use target values as predictors. Refit original HGB parameters per month/experiment; cache the resulting batch in the engine instance. TreeSHAP explains the raw output and checks additivity; clipping is explicit. No live NHS or actual October/November evaluation, no claims about original data vintages. Calibration remains fixed on Jan–Nov 2025, including for snapshot forecasts. The interval method is not an individual coverage guarantee. The historical reliability context uses N18 retrospectively evaluated groups and is labelled as such, not a predicted risk score. Distance outside the frozen development envelope prompts human review only; no clinical alert, staffing prescription or automatic decision.

## API
Run from repository root with the original local evidence folders and modelling environment:
```python
from src.models.decision_support import DecisionSupportEngine
engine = DecisionSupportEngine(".")
cases = engine.available_cases("retrospective")
record = engine.get_retrospective("R0A", "2026-01-01", "E02", include_observed=True)
snapshot_cases = engine.available_cases("snapshot")
# Choose an eligible code from snapshot_cases, then:
forecast = engine.get_snapshot_forecast("R0A", "2026-10-01", "E02")
```
The engine returns JSON-compatible records. The CLI is an alternative: python -m src.models.decision_support_cli --repo . --mode retrospective --provider R0A --target 2026-01-01 --experiment E02 --include-observed. N20 itself adds no interface; the Streamlit application uses this engine for pages 01 to 07. Tests and N20 notebook demonstrate the integration; real-data execution requires the local source and evidence. No clinical effectiveness established.
