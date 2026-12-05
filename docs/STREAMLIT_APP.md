# Application guide

## Setup

Follow the [README](../README.md) using the verified Python environment described there. The application reads frozen research evidence and verifies recorded file fingerprints before displaying numerical results.

## Evidence required

A fresh clone includes the raw NHS CSVs and the committed corrective results in `results/v14/`. The original model outputs are generated locally and excluded from Git.

| Pages | Required evidence |
| --- | --- |
| 01 | Committed fingerprinted aggregate summaries and benchmark metrics; optional N23 conformance archive |
| 02 to 07 (classical route) | Accepted M06 and feature artefacts, original N14, N15, N17, N18 and N19 outputs; N23 for conformance metrics |
| 08 | Committed `results/v14/` |
| 02 and 07 (neural / calendar route) | N29 and its linked N27 validation and retrospective evidence |
| 09 | N26 and N27 forecasts; N28 comparison for the paired HGB evaluation |
| 10 to 11 | N29 and linked N27/N28 runs |
| 12 | Illustrative mode works independently; archived mode requires N29 and linked forecasts |
| 13 | N31 and linked N29/N27/N28 forecasts |

Preserve the original run directories, metadata and fingerprints. The accepted M06 CSV must be restored to the exact repository-relative path recorded in `docs/model_input_manifest.json`, which is the M06 run `20261126T004321Z_3ca144b3` used to build the features. Its SHA-256 must match the recorded value. A normal rebuild creates a different run directory and should be treated as independent reproduction.

The evidence package must be prepared on the machine holding the original outputs. Use `python scripts/package_evidence.py --label idss-evidence-v1.6.1 --out ../idss-evidence` to inventory and package the supported roots. The accepted M06 at the manifest path under `.work/` requires a separate verified transfer. Review the inventory and share only the necessary approved aggregate research artefacts through an agreed team location. The package has not been published. Restore the archive using `python scripts/fetch_evidence.py --archive <archive-file> --sha256 <verified-archive-hash>`. Keep any pickled model files from trusted sources only.

If page 08 reports a Windows line-ending fingerprint mismatch, run `python scripts/repair_v14_evidence.py` for a diagnostic. Use `--apply` only when the script identifies an exact verified line-ending repair. Keep the original fingerprints unchanged.

## Application pages

| Page | Purpose |
| --- | --- |
| 01 | Executive overview |
| 02 | Provider demand forecasts |
| 03 | Operational profiles |
| 04 | SHAP explanations |
| 05 | Reliability and evaluation |
| 06 | Methodology and governance |
| 07 | Decision rules and review |
| 08 | Additional benchmark and reliability results |
| 09 | Neural forecasting |
| 10 | Integrated Gradients explanations |
| 11 | Neural prediction intervals |
| 12 | Expected utility |
| 13 | Probability evaluation |

The executive overview compares statistical, classical, hybrid and neural results on matched populations. Pages 02 and 07 offer a neural/calendar route (initial route when N29 evidence is present) and the original classical forecasting/rule route. The neural route selects an archived provider-month and model, with corresponding N29 intervals, Integrated Gradients and N30 residual-probability/utility calculations. It does not generate new future neural forecasts or apply HGB-specific rules to neural predictions. E02 remains the default within the original classical route only. No overall winner is fixed; research remains open. Decisions require human review and no actions are executed. The V1.7 changes require local regression and archive verification.

For the Monday demonstration, use the sequence in the [project guide](TEAM_GUIDE.md). Browser PDF layout has known whitespace and table clipping issues, so use selected charts for the presentation.
