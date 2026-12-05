# V1.4 reproducibility: M06 investigation, verification modes and evidence distribution

## 1. Result: the M06 SHA-256 discrepancy is serialisation, not data

A clean M01–M06 rebuild on Linux (Python 3.13, pandas 2.3.3) produced
`eeed2395…` (3,921,984 bytes); the manifest records `16500cdc…` (3,934,248 bytes).

| Check | Result |
| --- | --- |
| Size difference | 12,264 bytes = number of lines (12,263 rows + header): one extra byte per line |
| Rows / columns / providers | 12,263 / 35 / 223 in both |
| Column-by-column comparison (33 non-key columns) | 32 identical; 1 differs: `source_sha256` (11,392 observed rows) |
| Analytical columns differing | none |
| Canonical content fingerprint (LF, key-sorted, excluding `source_sha256`) | identical |
| Rebuild + Windows effects re-applied | **SHA-256 `16500cdc…` reproduced byte for byte** |

The archived file was produced on Windows (`.\.venv\Scripts\python.exe`, recorded in
`docs/model_input_manifest.json`). Two Windows effects explain every differing byte:

1. `DataFrame.to_csv` writes `os.linesep` (CRLF on Windows) as the line terminator.
2. Git checked out the raw CSVs with CRLF conversion (permitted by `docs/source_baseline.json`:
   "Git LF/CRLF conversion permitted"), so `source_sha256` – the SHA-256 of each raw file as read
   during ingestion – differs from the LF hash. It is a provenance column, not a predictor.

Evidence: `results/v14/reproducibility/m06_reproduction.json` and `m06_column_comparison.csv`, produced by
`scripts/check_m06_reproduction.py`. Because the original archived CSV is not in the repository, the
"archived" side of the comparison is the byte-exact reconstruction, accepted only because its SHA-256
equals the manifest. If the original file is supplied (`--archived PATH`) it is used instead, after the
same hash check. Tests: `tests/test_reproducibility.py`.

No writer was changed. Forcing LF output would make future Windows rebuilds disagree with the archived
hash; the difference is documented and handled by the verification modes below instead.

## 2. Two verification modes, kept separate

| Mode | Question | Rule | Code |
| --- | --- | --- | --- |
| Archived verification | Is this the exact file the research used? | byte-identical SHA-256, no tolerance | `verify_archived_file`; the unchanged N07–N23 loaders |
| Independent reproduction | Does a rebuild from committed raw data give the same content? | counts match **and** (byte-identical **or** identical after the two documented Windows effects) | `verify_m06_reproduction`, `load_verified_m06_frame` |

The original pinned-hash loaders (N07–N23) are unchanged and still require the archived bytes.
V1.4 analyses use the reproduction mode only and state that they do.

## 3. Rebuilding

```
python scripts/rebuild_m06.py                 # isolated copy under .work/v14_rebuild (≈20 s), tests enabled
python scripts/check_m06_reproduction.py --rebuilt .work/v14_rebuild/data/processed/m06/<run>/ae_provider_calendar_final.csv
python scripts/run_v14.py                     # benchmarks, N24, N25 -> results/v14/
```

The rebuild never touches the tracked `docs/evidence/` tree. `results/v14/` outputs are deterministic:
two consecutive runs produced identical SHA-256 for every CSV.

## 4. Evidence distribution (prepared, not published)

The archived N07–N23 outputs live only on the original machine. To make them verifiable:

1. On that machine: `python scripts/package_evidence.py --label idss-evidence-v1.3 --out ../idss-evidence`.
   This writes a `.tar.gz`, `EVIDENCE_INVENTORY.json` (every file with size and SHA-256, review warnings,
   checklist) and `SHA256SUMS`. It sets `approved_for_publication: false` and uploads nothing.
2. Review the inventory against its checklist (aggregate public statistics only; no credentials or local
   paths in JSON; pickled model files carry a code-execution warning; OGL v3.0 attribution).
3. Only after approval: publish (e.g. GitHub Release asset or DOI deposit) and record the archive hash in
   `evidence/EVIDENCE_RELEASE.json`.
4. Anyone can then run `python scripts/fetch_evidence.py --archive <file>`; it checks the archive hash,
   refuses unsafe or unexpected members, verifies every member hash and never overwrites differing files.
   The pinned N17–N20 audits then run as before.

Tests: `tests/test_evidence_distribution.py`. Nothing has been published.

## 5. Environments

See `environment/ENVIRONMENT.md`. The original N17–N23 environment is recorded only inside the absent
`outputs/` metadata; run `python scripts/record_environment.py --label original-<machine>` in that environment
to capture it.

## Remaining limitations

* The N07–N23 outputs (models, predictions, intervals, SHAP values, cluster assignments) cannot be
  reproduced or verified without either the archived files or retraining, which V1.4 does not do.
* The byte-exact reconstruction proves equivalence of M06 only; it says nothing about later stages.
