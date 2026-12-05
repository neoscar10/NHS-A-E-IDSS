# NHS A&E Intelligent Decision Support System

MSc ICA2 group project | V1.6.1

Our aim is to forecast monthly Type 1 A&E attendances for NHS England providers and support operational planning through forecasts, uncertainty estimates and transparent decision recommendations.

## Project team

- Manel Bouchekoua
- Adamu Haladu
- Rishyender Modem
- Henry Nwaeze

## Start here

Firstly, read the [project guide](docs/TEAM_GUIDE.md). It explains the research decisions, the main results and the proposed presentation structure for Monday 7 December.

Secondly, set up the application and explore the main pages. The code, notebooks, original source data and technical evidence are available in this repository for anyone who wants to examine the methods in more detail.

## Run the application

The research and application were tested using Python 3.14.6. Use a dedicated virtual environment; see [environment details](environment/ENVIRONMENT.md). Python 3.12 has not been verified for the latest run. Open the repository root in VS Code and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal.

A fresh clone supports page 08 (corrective research evidence) and the illustrative probability mode on page 12. Pages 01 to 07 and the archived research on pages 09 to 13 require the original generated evidence. The results are stored outside Git in `outputs/` and the accepted M06 dataset path in `docs/model_input_manifest.json`. Arrange the verified evidence transfer before the demonstration. See the [application guide](docs/STREAMLIT_APP.md).

For the automated checks:

```powershell
python -m pytest -q tests/test_streamlit_app.py tests/test_v14_app.py tests/test_v15_app.py tests/test_v16_app.py -rs
```

On 5 December 2026, with all archived evidence restored, this command gave 28 passes. The full suite (`python -m pytest -q`) gave 379 passes and 2 skips. The two skipped tests need a fresh M06 rebuild. `test_n23_verified_archive_and_render` has a 30-second Streamlit time limit and failed intermittently in other full-suite runs, although it passes on its own. Local evidence checks are required for the full demonstration.

## Where to find the work

| Area | Location |
| --- | --- |
| Data and preprocessing | `data/raw/`, notebooks 01 to 05, [data dictionary](docs/DATA_DICTIONARY.md) |
| Features and temporal evaluation | Notebooks 06 to 07 |
| Baselines and supervised learning | Notebooks 08 to 09 |
| Unsupervised learning and profiles | Notebooks 10 to 16 |
| Hybrid forecasting and evaluation | Notebooks 17 to 19 |
| Decision support and rules | Notebooks 20 to 23, `knowledge_base/` |
| Further reliability analysis | Notebooks 24 to 25, `results/v14/` |
| Neural forecasting and explanation | Notebooks 26 to 29 |
| Expected utility and probability evaluation | Notebooks 30 to 31 |
| Hyperparameter optimisation | Notebook 32, [method](docs/HYPERPARAMETER_OPTIMISATION.md), `results/n32_summary/` |
| Summary of archived results | `results/research_summary/` |
| Application | `app/` |
| Python implementations and tests | `src/`, `tests/` |

For notebooks 01 to 05, use `explore` to inspect saved evidence, `rebuild` to generate an isolated local dataset or `snapshot` to create a new versioned research run. Keep the existing accepted evidence intact. Each notebook has a corresponding research method in `docs/`, listed in the [documentation index](docs/README.md). Earlier method notes describe the scope and status at the time of that experiment. Use the project guide for the current results.

## Data and scope

The dataset contains 57 monthly NHS England files from January 2022 to September 2026, 223 provider codes and 12,263 aligned provider-month rows. The primary 2026 model comparison uses 1,086 matched observations.

Source: [NHS England A&E Attendances and Emergency Admissions](https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/).

This academic prototype supports operational planning through aggregate attendance forecasts and hypothetical capacity scenarios. See the project guide for the scope of the evaluation.
