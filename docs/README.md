# Documentation index

Start with the first group. The method notes explain individual notebooks in more detail. The reproducibility records document the evidence behind the results.

## Read first

| Document | What it covers |
| --- | --- |
| [Project guide](TEAM_GUIDE.md) | Aims, data preparation, model choices, main results and the presentation plan |
| [Application guide](STREAMLIT_APP.md) | Running the Streamlit application and the evidence each page needs |
| [Research methodology](METHODOLOGY.md) | Data preparation stages M01 to M06 and their checks |
| [Results summary](../results/research_summary/) | Fingerprinted copies of the main archived results |

## Method notes by notebook

| Notebooks | Documents |
| --- | --- |
| 01 to 05: data | [Data dictionary](DATA_DICTIONARY.md), [cohort methodology](COHORT_METHODOLOGY.md), [data quality report](m03_quality_report.md), [provider continuity review](provider_continuity_review.md) |
| 06 to 07: features and splits | [Feature engineering](FEATURE_ENGINEERING.md), [forecast protocol](FORECAST_PROTOCOL.md), [evaluation protocol](EVALUATION_PROTOCOL.md) |
| 08 to 09: baselines and supervised models | [Baselines](BASELINE_METHODS.md), [supervised models](SUPERVISED_MODEL_METHODS.md) |
| 10 to 16: unsupervised learning | [Exploration](UNSUPERVISED_EXPLORATION.md), [feature engineering](UNSUPERVISED_FEATURE_ENGINEERING.md), [K-Means](KMEANS_EXPERIMENTS.md), [hierarchical](HIERARCHICAL_EXPERIMENTS.md), [evaluation](CLUSTER_EVALUATION.md), [selection](CLUSTER_SELECTION.md), [transitions](CLUSTER_TRANSITIONS.md) |
| 17 to 19: hybrid forecasting and reliability | [Hybrid forecasting](HYBRID_FORECASTING.md), [retrospective evaluation](RETROSPECTIVE_EVALUATION.md), [forecast reliability](FORECAST_RELIABILITY.md) |
| 20 to 23: decision support | [Decision support](DECISION_SUPPORT.md), [knowledge base](KNOWLEDGE_BASE.md), [inference engine](INFERENCE_ENGINE.md), [decision evaluation](DECISION_EVALUATION.md), [human evaluation protocol](HUMAN_EVALUATION.md) |
| 24 to 25: further reliability and decision analysis | [Reliability investigation](RELIABILITY_INVESTIGATION.md), [decision population evaluation](DECISION_POPULATION_EVALUATION.md), [calendar benchmarks](CALENDAR_BENCHMARKS.md) |
| 26 to 29: neural forecasting | [Neural forecasting](NEURAL_FORECASTING.md), [residual neural forecasting](RESIDUAL_NEURAL_FORECASTING.md), [retrospective comparison](NEURAL_RETROSPECTIVE_EVALUATION.md), [reliability and explanation](NEURAL_RELIABILITY.md) |
| 30 to 31: expected utility and probability | [Expected utility](EXPECTED_UTILITY.md), [probability evaluation](DECISION_PROBABILITY.md) |
| 32: hyperparameter optimisation | [Hyperparameter optimisation](HYPERPARAMETER_OPTIMISATION.md), [results summary](../results/n32_summary/) |

Earlier method notes describe the scope at the time of each experiment. The project guide holds the current results.

## Reproducibility records

| Document | Purpose |
| --- | --- |
| [V1.4 correction report](V14_CORRECTION_REPORT.md) | Corrective analyses added after the first review |
| [V1.4 reproducibility](V14_REPRODUCIBILITY.md) | How the M06 dataset was rebuilt and compared |
| `model_input_manifest.json` | The accepted M06 dataset path, run and fingerprint |
| `N18_FROZEN_SPEC.json`, `N19_DIAGNOSTIC_SPEC.json` | Locked specifications for the retrospective and reliability runs |
| `source_baseline.json`, `source_manifest.csv`, `github_source_index_snapshot.csv` | Fingerprints of the raw NHS files |
| `m01_coverage.json`, `m03_*`, `publication_availability.csv`, `provider_continuity_review.csv` | Supporting tables for the data stages |
| `evidence/` | Versioned evidence snapshots for M01 to M06 |
