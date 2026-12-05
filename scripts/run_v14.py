"""V1.4 corrective analyses: calendar benchmarks, N24 reliability, N25 decision population.

    python scripts/rebuild_m06.py            # isolated M01-M06 rebuild (about 20 s)
    python scripts/run_v14.py                # all analyses -> results/v14/

Inputs: the rebuilt M06 (accepted only after the reproduction check against the committed
manifest) and the committed knowledge base. Archived N17/N18/N19 outputs are used if, and
only if, they are present and pass the unchanged pinned-hash audit; otherwise every
dependent analysis is recorded as blocked with the exact files required. No model is
trained or retrained here: E01, E01b and E01c have no fitted parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import calendar_benchmarks as cb  # noqa: E402
from src.models import decision_population_evaluation as dp  # noqa: E402
from src.models import knowledge_base as kb  # noqa: E402
from src.models import reliability_investigation as ri  # noqa: E402
from src.models import v14_population as vp  # noqa: E402
from src.utils import reproducibility as rp  # noqa: E402

CODE_FILES = ("src/utils/reproducibility.py", "src/models/v14_population.py", "src/models/calendar_benchmarks.py",
              "src/models/reliability_investigation.py", "src/models/decision_population_evaluation.py",
              "scripts/run_v14.py", "knowledge_base/operational_rules.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(folder: Path, name: str, frame: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / name, index=False, lineterminator="\n", float_format="%.6f")


def _finish(folder: Path, meta: dict) -> None:
    meta["sha256"] = {p.name: _sha(p) for p in sorted(folder.glob("*.csv"))}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def locate_m06(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    for pattern in (".work/v14_rebuild/data/processed/m06/*/ae_provider_calendar_final.csv",
                    "data/processed/m06/*/ae_provider_calendar_final.csv"):
        found = sorted(ROOT.glob(pattern))
        if found:
            return found[-1]
    raise SystemExit("No rebuilt M06 found; run python scripts/rebuild_m06.py first")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m06", default=None)
    parser.add_argument("--out", default="results/v14")
    args = parser.parse_args(argv)
    started = time.time()
    out = ROOT / args.out
    common = {"stage": None, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_commit_at_run": _git_commit(),
              "code_sha256": {f: _sha(ROOT / f) for f in CODE_FILES},
              "retrospectively_introduced": True,
              "introduced_reason": "V1.3 audit findings C1, H1-H3, H6 (30 Nov 2026)"}

    # 1. Content-verified input and matched population --------------------------------------
    calendar, m06_status = rp.load_verified_m06_frame(ROOT, locate_m06(args.m06))
    population = vp.build_matched_population(calendar)
    val, test = vp.scored(population, "validation"), vp.scored(population, "test")
    identity = vp.check_e01_against_frozen_spec(ROOT, val)
    common["m06_reproduction"] = m06_status
    common["population_identity"] = identity
    archived, archive_status = vp.load_archived_predictions(ROOT)
    common["archived_ml_evidence"] = archive_status
    print("M06:", m06_status["status"], "| identity:", identity["population_identity"],
          "| archived ML evidence:", archive_status["status"])

    # 2. Calendar-adjusted benchmarks -------------------------------------------------------
    preds = cb.benchmark_predictions(pd.concat([val, test], ignore_index=True))
    if archived is not None:
        a_val, a_test, _ = archived
        ml = pd.concat([a_val.assign(split="validation"), a_test.assign(split="test")])
        ml = ml.loc[ml.experiment.isin(["E02", "E03", "E05"])].rename(columns={"type1_attendances": "actual"})
        keys = set(map(tuple, preds.loc[preds.split.eq("test"), ["org_code", "target_period"]].drop_duplicates().to_numpy()))
        if set(map(tuple, ml.loc[ml.split.eq("test"), ["org_code", "target_period"]].drop_duplicates().to_numpy())) != keys:
            raise ValueError("Archived N18 population differs from the reconstructed population")
        ml = ml.merge(preds[["org_code", "target_period", "type1_origin_roll_mean_12"]].drop_duplicates(),
                      on=["org_code", "target_period"])
        preds = pd.concat([preds, ml.assign(retrospectively_introduced=False)], ignore_index=True)
    bench_dir = out / "benchmarks"
    _write(bench_dir, "predictions.csv", preds.drop(columns=["type1_origin_roll_mean_12"]))
    metrics = cb.metric_table(preds)
    metrics["retrospectively_introduced"] = metrics.experiment.map(cb.RETROSPECTIVE).fillna(False)
    _write(bench_dir, "metrics.csv", metrics)
    preds["target_month"] = pd.to_datetime(preds.target_period).dt.strftime("%Y-%m")
    _write(bench_dir, "monthly_metrics.csv", cb.metric_table(preds, ("split", "experiment", "target_month")))
    fifths = ri.size_edges(val.loc[val.target_period.between(ri.CAL_START, ri.CAL_END), vp.SIZE_COLUMN], 5)
    preds["size_fifth"] = ri.assign_band(preds.type1_origin_roll_mean_12, fifths) + 1
    _write(bench_dir, "size_fifth_metrics.csv", cb.metric_table(preds, ("split", "experiment", "size_fifth")))
    # Sensitivity cohort (audit M1): exclude providers with documented material continuity concerns.
    # Uses retrospective knowledge for reporting only; never a predictor or eligibility input.
    review = pd.read_csv(ROOT / "docs/provider_continuity_review.csv", dtype={"org_code": str})
    flagged = set(review.loc[review.material_continuity_concern.astype(str).eq("True"), "org_code"])
    sens = preds.loc[~preds.org_code.isin(flagged)]
    sens_metrics = cb.metric_table(sens)
    sens_metrics["excluded_flagged_providers"] = int(preds.loc[preds.org_code.isin(flagged), "org_code"].nunique())
    _write(bench_dir, "metrics_sensitivity_cohort.csv", sens_metrics)
    spec = json.loads((ROOT / "docs/N18_FROZEN_SPEC.json").read_text(encoding="utf-8"))
    recorded = pd.DataFrame([{"experiment": c["experiment"], "model": c["model"], "role": c["role"],
                              "validation_mae_recorded_n18_frozen_spec": c["validation_mae"]} for c in spec["configurations"]])
    _write(bench_dir, "recorded_validation_mae.csv", recorded)
    pairs = [("E01b", "E01"), ("E01c", "E01"), ("E01c", "E01b")]
    if archived is not None:
        pairs += [(m, b) for m in ("E02", "E03", "E05") for b in ("E01", "E01b", "E01c")] + [("E02", "E05"), ("E03", "E05"), ("E02", "E03")]
    boots = []
    for split in ("validation", "test"):
        frame = preds.loc[preds.split.eq(split)]
        for a, b in pairs:
            boots.append({"split": split, **cb.paired_provider_bootstrap(frame, a, b)})
    _write(bench_dir, "paired_provider_bootstrap.csv", pd.DataFrame(boots))
    _finish(bench_dir, {**common, "stage": "V1.4 calendar benchmarks",
                        "benchmarks": cb.BENCHMARKS, "bootstrap": {"replicates": cb.BOOTSTRAP_REPLICATES, "seed": cb.BOOTSTRAP_SEED,
                                                                   "block": "provider", "interval": "percentile 95%"},
                        "ml_comparison": ("row-level paired bootstrap included" if archived is not None else
                                          "BLOCKED for 2026 and for paired 2025 comparisons: archived N17/N18 predictions absent; "
                                          "2025 ML point MAEs reported from committed docs/N18_FROZEN_SPEC.json only")})
    print(metrics.round(2).to_string(index=False))

    # 3. N24 reliability investigation -------------------------------------------------------
    rel_dir = out / "n24_reliability"
    pool = preds.loc[preds.split.eq("validation") & pd.to_datetime(preds.target_period).between(ri.CAL_START, ri.CAL_END)].copy()
    evaluation = preds.loc[preds.split.eq("test")].copy()
    for frame in (pool, evaluation):
        frame["target_period"] = pd.to_datetime(frame.target_period)
    intervals = ri.build_intervals(pool, evaluation, fifths)
    intervals["target_month"] = intervals.target_period.dt.strftime("%Y-%m")
    _write(rel_dir, "coverage_overall.csv", ri.summarise(intervals))
    _write(rel_dir, "coverage_by_size_fifth.csv", ri.summarise(intervals, ("size_fifth",)))
    _write(rel_dir, "coverage_by_month.csv", ri.summarise(intervals, ("target_month",)))
    validation_preds = preds.loc[preds.split.eq("validation")].copy()
    validation_preds["target_period"] = pd.to_datetime(validation_preds.target_period)
    selection, dev_by_size = ri.development_selection(validation_preds)
    _write(rel_dir, "development_selection_2025.csv", selection)
    _write(rel_dir, "development_coverage_by_size_fifth_2025.csv", dev_by_size)
    band_edges = pd.DataFrame({"size_fifth": range(1, 6), "lower_edge": fifths[:-1], "upper_edge": fifths[1:]})
    _write(rel_dir, "size_fifth_edges.csv", band_edges)
    envelope_status = {"status": "blocked_missing_evidence", "required_files": vp.ARCHIVED_REQUIREMENTS,
                       "analyses_blocked": ["outside-envelope vs provider size association",
                                            "MAE/WAPE/coverage inside vs outside envelope within size fifths",
                                            "E02/E03/E05 interval methods"]}
    if archived is not None and "cluster_outside_envelope" in archived[1].columns:
        geo = archived[1][["org_code", "target_period", "cluster_outside_envelope"]].drop_duplicates()
        geo["target_period"] = pd.to_datetime(geo.target_period)
        merged = intervals.merge(geo, on=["org_code", "target_period"], how="left")
        envelope_status = {"status": "computed", **ri.envelope_size_association(merged)}
        _write(rel_dir, "size_matched_envelope_comparison.csv", ri.size_matched_comparison(merged))
    _finish(rel_dir, {**common, "stage": "N24 exploratory reliability investigation",
                      "calibration_window": [str(ri.CAL_START.date()), str(ri.CAL_END.date())],
                      "development_protocol": {"calibration": [str(d.date()) for d in ri.DEV_CAL],
                                               "evaluation": [str(d.date()) for d in ri.DEV_EVAL],
                                               "criterion": ri.SELECTION_CRITERION},
                      "no_2026_based_selection": True, "envelope_analysis": envelope_status,
                      "size_definition": f"{vp.SIZE_COLUMN} at forecast origin; fifths fixed from the Jan-Nov 2025 calibration pool"})
    print(selection.round(3).to_string(index=False))

    # 4. N25 population-level decision evaluation -------------------------------------------
    dec_dir = out / "n25_decision_population"
    knowledge = kb.load_knowledge_base(ROOT)
    ref = population[["org_code", "target_period", "type1_target_lag_12"]].rename(columns={"type1_target_lag_12": "reference_t12"})
    ref["target_period"] = pd.to_datetime(ref.target_period)
    chosen = intervals.loc[intervals.method.eq("fixed_absolute")].merge(ref, on=["org_code", "target_period"], validate="many_to_one")
    exploratory = intervals.loc[intervals.method.eq("relative") & intervals.experiment.eq("E01c")].merge(
        ref, on=["org_code", "target_period"], validate="many_to_one").assign(experiment="E01c_relative_intervals")
    records = dp.decision_records(pd.concat([chosen, exploratory], ignore_index=True))
    outcomes = test[["org_code", "target_period", "actual"]].copy()   # observed 2026 outcomes, joined after inference only
    outcomes["target_period"] = pd.to_datetime(outcomes.target_period)
    runs = dp.expand(dp.run_engine(knowledge, records, dp.settings_grid()))
    _write(dec_dir, "rule_activation.csv", dp.activation(runs))
    _write(dec_dir, "rule_activation_by_size_fifth.csv", dp.activation(runs.loc[runs.scenario.eq("primary")], ("size_fifth",)))
    _write(dec_dir, "r05_usefulness_by_tolerance.csv", dp.r05_usefulness(runs, outcomes))
    _write(dec_dir, "capacity_rule_outcomes_hypothetical.csv", dp.capacity_outcomes(runs, outcomes))
    _write(dec_dir, "r14_false_reassurance_by_size_hypothetical.csv", dp.false_reassurance_by_size(runs, outcomes))
    _write(dec_dir, "rule_co_activation.csv", dp.redundancy(runs))
    _write(dec_dir, "action_consolidation.csv", dp.action_summary(runs))
    _finish(dec_dir, {**common, "stage": "N25 population-level decision evaluation",
                      "rule_semantics_modified": False, "knowledge_sha256": knowledge["sha256"],
                      "population": "1,086 scored 2026 retrospective provider-months x experiments x settings",
                      "experiments": sorted(records.experiment.unique()),
                      "interval_method_used_by_rules": "fixed_absolute (current N19 semantics); E01c_relative_intervals is exploratory",
                      "decision_time_inputs": ["point forecast", "80%/95% bounds", "reference = same month last year (T-12), published before decision"],
                      "hypothetical_capacity": "capacity = T-12 actual x (1 + g); synthetic planning scenario, not NHS capacity data",
                      "outcome_separation": "observed 2026 actuals joined only after inference",
                      "settings": dp.settings_grid(), "primary": dp.PRIMARY,
                      "operational_profile_facts": "unknown (archived N14/N15 clustering outputs absent): R04, R07, R08 evaluate to unknown; R15 cannot fire",
                      "e02_population_evaluation": ("computed" if archived is not None else
                                                    {"status": "blocked_missing_evidence", "required_files": vp.ARCHIVED_REQUIREMENTS})})
    print(f"N25 executions: {len(runs)}  | elapsed {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
