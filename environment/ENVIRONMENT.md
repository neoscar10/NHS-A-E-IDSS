# Recorded environments

Only what committed evidence actually records is listed. Nothing here is reconstructed.

| Stage(s) | Recorded where | Platform | Python | Key packages |
| --- | --- | --- | --- | --- |
| M01–M06 original runs (17–18 Nov 2026) | `docs/evidence/M0*/…/evidence_manifest.json` | not recorded | 3.14.6 | pandas 2.3.3, pyarrow 23.0.1, matplotlib 3.11.0, pytest 9.0.3 |
| M06 isolated rebuild that matched the archive (21 Nov 2026) | `docs/model_input_manifest.json` | **Windows** (`.\.venv\Scripts\python.exe`) | 3.12.10 | pandas 2.3.3, pyarrow 24.0.0, matplotlib 3.11.2, pytest 9.2.0 |
| N09 supervised models | `docs/SUPERVISED_MODEL_METHODS.md` line 75 | not recorded | 3.12.10 | scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3 |
| N10–N23 | inside `outputs/**/…metadata.json` (absent from the repository) | unknown | unknown | unknown – **capture with `scripts/record_environment.py` on the original machine** |
| V1.4 corrective runs (30 Nov 2026) | `environment/v14-audit-linux-py313.json`, `-freeze.txt` | Linux x86_64 | 3.13.18 | pandas 2.3.3, numpy 2.5.3, scikit-learn 1.9.1, scipy 1.18.1, shap 0.54.1, streamlit 1.67.0 |

The V1.4 environment is **not** the original research environment. It reproduces M01–M06 content exactly
(see `docs/V14_REPRODUCIBILITY.md`) and E01 metrics exactly; it has not been used to replay any trained model.

`requirements*.txt` specify compatible ranges, not a lock. Do not change them without re-running the
N19 replay audit, which refuses to proceed if a refit does not reproduce archived predictions.
