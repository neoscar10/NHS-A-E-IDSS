# Project guide and presentation preparation

## Project team

- Manel Bouchekoua
- Adamu Haladu
- Rishyender Modem
- Henry Nwaeze

## 1. What are we trying to achieve?

We want to help an operational planning team anticipate monthly Type 1 A&E demand, understand how reliable a forecast is and decide whether further review is appropriate.

The system has three parts: demand forecasting, operational profiling and decision reasoning. The Streamlit application brings these together with explanations and evidence.

## 2. How we prepared the data

Firstly, we used monthly NHS England provider-level data from January 2022 to September 2026. We removed the national total from provider modelling, checked the original figures against the cleaned data and built a monthly calendar for each provider.

The calendar has 12,263 rows, including 11,392 observed rows and 871 absent observations. Reported zeros were preserved because a reported zero and a missing report have different meanings.

Secondly, we used a trailing 12-month reporting history to establish eligibility. Forecasting features include previous attendance counts, rolling means, month length and seasonal sine and cosine terms.

Thirdly, we accounted for publication delays. When predicting January 2026 on 31 December 2025, the latest available reporting month is November 2025. Each training fold uses labels available through T-2. This avoids using December or January information prematurely.

See [features](FEATURE_ENGINEERING.md) and [evaluation protocol](EVALUATION_PROTOCOL.md).

## 3. Why we compared these models

| Approach | Reason for using it |
| --- | --- |
| E01 and E01c baselines | Establish whether complex ML improves on recent demand and a calendar-adjusted average of the last three published monthly daily rates. |
| Ridge regression | Test a regularised linear relationship between correlated historical features and future attendance. |
| Random Forest | Capture nonlinear relationships and interactions by averaging decision trees. |
| Histogram Gradient Boosting (HGB) | Learn nonlinear tabular relationships through sequential boosting while controlling model complexity. |
| K-Means and hierarchical clustering | Explore recurring operational profiles based on historical demand and variability. |
| Hybrid models | Test whether cluster-derived information improves forecasts beyond the same raw features. |
| MLP, DNN and LSTM | Compare dense neural networks of different depths with a recurrent network that also processes a 12-month sequence. |
| Residual neural models | Predict the correction to E01c rather than the entire attendance count, using a strong statistical starting point. |

The hybrid comparison deliberately includes E03, which uses the raw operational features without cluster-derived features. E05 adds cluster membership and distance information. Comparing these configurations helps isolate the additional predictive contribution of clustering.

The clustering separates a large, relatively stable group from a small higher-variability group of about 5% of development rows. The profiles help explain operational context and flag cases for review. They showed no demonstrated consistent incremental forecasting benefit under the tested configurations.

See [supervised methods](SUPERVISED_MODEL_METHODS.md), [cluster selection](CLUSTER_SELECTION.md), [hybrid methods](HYBRID_FORECASTING.md) and [neural methods](RESIDUAL_NEURAL_FORECASTING.md).

## 4. Main results

Mean absolute error (MAE) is measured in attendances, and lower is better. Every model in a column is scored on the same provider-months: 1,452 in the 2025 validation year and 1,086 from January to September 2026. The figures are copied from the archived runs into `results/research_summary/headline_mae.csv`, with fingerprints in its `metadata.json`.

| Model | 2025 validation MAE | 2026 MAE (exploratory, post-selection) |
| --- | ---: | ---: |
| E01 latest published attendance | 656.44 | 589.33 |
| E01c calendar benchmark | 511.72 | 477.30 |
| E02 core HGB | 538.06 | 396.35 |
| E03 raw-feature HGB | 530.96 | 408.70 |
| E05 hybrid HGB | 530.42 | 409.03 |
| Residual LSTM | 494.87 (464.12 to 494.87) | 377.51 (370.07 to 377.51) |
| Residual MLP | 496.85 (479.09 to 496.85) | 363.21 (363.21 to 370.97) |
| Residual deep MLP | 513.89 (484.37 to 513.89) | 358.55 (358.55 to 385.15) |
| Direct LSTM | 525.48 (467.71 to 525.48) | 365.80 (365.80 to 384.84) |

Neural figures are for seed 42, with the range across seeds 42 to 44 in brackets.

How to read the table:

- **2025 validation is the main comparison.** E01c was added later as a corrective benchmark. It had a lower validation MAE than every Ridge, Random Forest and HGB configuration (530.42 to 574.65). In 2025, the supervised models did not beat a strong calendar-adjusted average.
- **2026 is exploratory retrospective evidence.** The 2026 results had already been examined before E01c was added, before E02 became the prototype default and before the residual neural design was chosen. So 2026 is not an independent test. In 2026 the supervised and neural models had lower MAE than E01c, so the ranking changes between the two years.
- **Neural results depend on the random seed.** The range across seeds is often wider than the gap between architectures. In 2025, seed 42 was the weakest of the three seeds for every residual model. Only the residual LSTM beat E01c in 2025 with a 95% paired provider-block interval below zero (−16.85, from −32.62 to −1.11). In 2026 the residual MLP improved on E02 by 33.14 attendances (−54.39 to −11.40). The residual LSTM's interval against E02 included zero (−18.85, from −41.18 to 4.85).
- **Clustering.** E05 was selected because it beat the raw-feature control E03 by 0.54 MAE in 2025 validation. In 2026 it was 0.34 worse. Clustering therefore showed no demonstrated consistent incremental forecasting benefit under the tested configurations.

The intervals resample whole providers with the months held fixed. They do not fully account for shocks that affect every provider in the same month, so they are likely to be too narrow.

E05 was selected from the 2025 hybrid validation. E02 became the rule-based prototype default after the 2026 comparison. The supervised models in notebooks 09 to 18 used fixed hyperparameters. Notebook 32 compares 144 hyperparameter configurations on 2024 data and assesses the frozen selections on 1,452 provider-months in 2025.

### Hyperparameter optimisation

The best HGB setting reduced MAE by 8.7% during tuning, but its 2025 MAE was 540.00 compared with 538.06 for the original configuration. The best assessed HGB setting in 2025 scored 533.98. Random Forest improved from 543.38 to 535.97 with a post-hoc selection strategy. E01c remained the strongest benchmark for the classical models at 511.72. The results show that tuning gains can vary across time. See [Notebook 32 results](HYPERPARAMETER_OPTIMISATION.md).

## 5. How the system supports decisions

Firstly, SHAP explains the HGB prediction and Integrated Gradients explains the neural correction relative to its training-mean reference. These describe model behaviour and have limitations when features are correlated.

Secondly, prediction intervals express forecast uncertainty. For the residual LSTM, the retrospective 80% nominal interval covered 88.67% of observations using fixed absolute residuals and 91.80% using demand-scaled residuals. Coverage and interval width both matter. Overall coverage was above the nominal level, but some months and the largest providers were under-covered. For example, the E01 80% fixed-width interval covered 57.9% of observations in February 2026.

Thirdly, 15 explicit rules interpret forecast evidence and user-supplied planning assumptions. The engine records facts, triggered rules, reasoning and human review. N23 recorded 47/47 scenario matches, 58/58 sensitivity checks and 5/5 real-data integration smoke tests. These tests measure software conformance against the rule specification.

Finally, the expected utility component compares routine planning with contingency review under hypothetical preferences. With a 40% probability of demand exceeding the chosen threshold, routine planning has expected utility -40 and contingency review has -28. The crossover is 25%.

N31 evaluates probability estimates on the 2026 retrospective population at thresholds of 95%, 100% and 105% of E01c. At the primary threshold, demand exceeded the threshold in 60.0% of cases. The Brier scores were:

- 0.2416 for the historical event frequency;
- 0.1994 for the residual LSTM (Brier skill score 0.175);
- 0.1939 for the residual MLP (Brier skill score 0.197).

The neural models underestimated the event frequency: their mean probabilities were 0.458 and 0.448. At the 95% threshold, both Brier skill scores were slightly negative. E01c scores exactly zero by construction, because its probability reduces to the historical event rate.

Under the hypothetical utilities, the residual MLP policy scored −30.70 per case against −32.01 for always choosing contingency review. These figures are in `results/research_summary/`.

## 6. What we should prepare for Monday

Suggested allocation for the group to agree together:

| Section | Preparation |
| --- | --- |
| Problem and data | Explain the target, missing records, provider eligibility and publication cutoff. |
| Forecasting methods | Explain why each model was compared and present the matched MAE table. |
| Clustering and explainability | Explain the profiles, the hybrid experiment and the negative incremental finding. |
| Decision support and demonstration | Show forecast uncertainty, rule reasoning, expected utility and probability calibration. |
| Evaluation and limitations | Explain the retrospective design, calibration bias, hypothetical assumptions and human review. |

Before presenting, everyone should read sections 1 to 5, agree on their speaking part and check that the figures in the slides match the recorded results. Keep the detailed notebooks available for questions.

## 7. Suggested demonstration

Use a machine with the original verified evidence installed.

1. Page 01: introduce the dataset and main forecasting results.
2. Page 07: select R0A, January 2026 and E02 with the 80% interval. Submit the scenario. The forecast is 27,556 and rule R04 requests a reliability review.
3. Pages 09 to 11: explain the neural comparison, feature attribution and uncertainty.
4. Page 12: use the 40% illustrative probability and compare expected utilities. Show the 25% crossover.
5. Page 13: show the Brier score comparison and calibration diagram.

For the live walkthrough, focus on the main research question and a single provider scenario. The other pages are available for questions.

## 8. Evaluation scope

The 2026 comparison is retrospective and informed earlier model choices. The 2025 N32 assessment is separate from its tuning period, although earlier research used 2025 data. Revised historical data, changing provider codes, shared monthly shocks and imperfect calibration affect interpretation. Capacity and utility inputs are hypothetical. Human evaluation and measurement of operational intervention effects remain future work.
