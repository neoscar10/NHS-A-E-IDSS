# Benchmark, reliability and reproducibility findings

The additional research in V1.4 investigates reproducibility, stronger statistical benchmarks, interval reliability and population-level rule behaviour. The original model comparisons and rule definitions are preserved.

| Investigation | Finding |
| --- | --- |
| M06 reproduction | 12,263 rows match in analytical content. Windows line endings and raw-source provenance explain the byte-level difference. Reapplying those effects reproduces the recorded SHA-256. |
| Calendar benchmark | E01c reduced 2025 MAE to 511.72 and 2026 MAE to 477.30. It was introduced after the original supervised comparisons. |
| N24 interval investigation | Scale-aware approaches improve coverage for larger providers but may under-cover smaller providers. No single approach is uniformly calibrated. |
| N25 decision evaluation | Fixed absolute intervals can trigger width-based reviews disproportionately for smaller providers. Capacity scenarios use explicit hypothetical thresholds. |

See [reproducibility](V14_REPRODUCIBILITY.md), [calendar benchmarks](CALENDAR_BENCHMARKS.md), [interval reliability](RELIABILITY_INVESTIGATION.md) and [decision population evaluation](DECISION_POPULATION_EVALUATION.md).

The original committed tables and their metadata are in `results/v14/`. Their historical missing-evidence records describe availability at the time of those analyses. Recheck current local files before interpreting any gap as current.
