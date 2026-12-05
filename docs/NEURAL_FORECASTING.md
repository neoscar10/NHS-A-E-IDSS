# N26 - Neural network demand forecasting (exploratory)

## Question
Do neural architectures improve publication-aware monthly Type 1 A&E attendance forecasting over simple calendar-aware benchmarks and previously studied tree/linear models?

| Candidate | Inputs | Architecture |
|---|---|---|
| MLP | 13 approved core features | 32 hidden units |
| Deep MLP (DNN) | Same 13 features | 64 → 32 → 16 hidden units |
| LSTM | Same 13 features + exact trailing 12 monthly counts | 16 LSTM units + 16-unit head |

All use ReLU in dense hidden layers, a linear scalar output, AdamW, 60 fixed epochs, scaled MAE, CPU, seed 42, batch size 128 and non-negative clipping. Inputs and target are standardised separately within each training fold. LSTM history runs oldest to newest through the origin T−2; it adds a sequence representation, so its comparison is not architecture-only. No random temporal validation split or imputation. These are modest fixed exploratory architectures, not optimised winners.

## Run
From the repository root with the original verified M06 and feature artefacts:

```bash
python -m pip install -r requirements-n26.txt
python -m pytest -q tests/test_neural_forecasting.py
python -m src.models.neural_forecasting
```

Or run notebooks/26_neural_forecasting.ipynb. The default scores Jan–Dec 2025 only. Every training label must be published by T−2. The same eligible provider-month population is used for every candidate. E01 and E01c are rescored on those same rows. Compare against archived E02/E03/E05 and RF/Ridge results only after reconciling keys, targets, input provenance and cutoffs; the runner does not silently replace or retrain those models.

A separate explicit command `python -m src.models.neural_forecasting --retrospective` scores Jan–Sep 2026. The 2026 comparison uses frozen architectures and repeated seeds (e.g. --seed 43) to assess sensitivity.

The run creates a fresh versioned folder under outputs/models/neural_forecasting with predictions, pooled and monthly metrics, training loss curves, fold timings and parameter counts and provenance/hashes. Evaluation uses MAE, RMSE, WAPE and signed bias. Existing notebooks and Streamlit default remain unchanged. See the [project guide](TEAM_GUIDE.md) for recorded neural results and the subsequent reliability and application stages.

## Limitations
Only 57 source months; overlapping histories and repeated providers; revised data vintages; potential structural changes; small neural architecture search. Training loss is not validation accuracy. Synthetic tests verify mechanics only. Real evaluation requires original artefacts. Record environment and repeat seeds before interpreting small differences.
