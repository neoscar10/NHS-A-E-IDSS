"""Export a concise, fingerprinted summary of N32 stages A and B into results/n32_summary/.

The script reads the frozen N32 runs (read-only) and checks their fingerprints. Paired comparisons and the
generalisation table are copied from the stage B run. Metrics, monthly MAE and seed sensitivity are
recomputed from the archived stage B predictions so that every candidate is summarised only on its valid
assessment window: January to December 2025 for selections made on January to November 2024, and
February to December 2025 for selections that used December 2024 outcomes.

Usage:
    python scripts/export_n32_summary.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/models/hyperparameter_optimisation"
STAGE_A = "20261205T015342Z_ef7052c9"
STAGE_A_METADATA_SHA = "3822d640b0fd95779e8d61557824ec0212b63f2f2b1d0ad574812ab9821d0859"
STAGE_B = "20261205T160023Z_961f388c"
STAGE_B_METADATA_SHA = "b88d1b3a7d2a10404d37b1d8069cec40589a16a82130068ac6cd3f094d7d3786"
STOPPED_B = "20261205T154856Z_3d17d8d4"
REVIEW = f"stage_a_review/{STAGE_A}_review"
DEST = ROOT / "results" / "n32_summary"
KEY = ["org_code", "target_period"]

STRATEGY_LABELS = {
    "fixed control": "Original fixed configuration from notebooks 09 to 18.",
    "pre-declared one-SE selection": "Pre-declared before stage A: simplest configuration within one unpaired standard error of the best.",
    "paired-difference selection": "Post-hoc, developed after examining stage A: simplest configuration within one standard error of paired monthly differences from the best.",
    "lowest stage A MAE": "Post-hoc, developed after examining stage A: lowest pooled stage A MAE.",
    "statistical benchmark": "Parameter-free reference (E01 latest published month, E01c calendar-adjusted three-month mean).",
}
LIMITATIONS = [
    "2024 tuning folds were used earlier as training data, and the unsupervised development fit ran to September 2024.",
    "Stage B is out of sample for tuning but not independent validation: 2025 informed earlier model and benchmark decisions.",
    "Percentage changes are point estimates. Confidence intervals are for absolute MAE differences in attendances.",
    "Intervals come from a provider-block bootstrap with months held fixed. They ignore shocks shared by all providers in a month and are likely too narrow.",
    "Many comparisons were made, so a single interval excluding zero is weak evidence on its own.",
    "Post-hoc strategies were chosen after seeing stage A and are hypotheses for future testing.",
    "The frozen stage B seed_summary.csv and monthly figures cover January to December 2025 for every candidate. They are not used here for the four candidates selected with December 2024 outcomes.",
    "Inner training sets in 2024 (1,103 to 2,323 rows) are smaller than the 2025 folds (2,567 to 3,899 rows).",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(run_dir: Path, expected: str) -> dict:
    meta_path = run_dir / "metadata.json"
    if sha256(meta_path) != expected:
        raise ValueError(f"Metadata fingerprint mismatch in {run_dir.name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for name, digest in meta["sha256"].items():
        if sha256(run_dir / name) != digest:
            raise ValueError(f"{run_dir.name}: {name} changed")
    return meta


def metrics(frame: pd.DataFrame) -> dict:
    e = frame.prediction.to_numpy(float) - frame.actual.to_numpy(float)
    return {"rows": int(len(frame)), "providers": int(frame.org_code.nunique()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())), "wape_pct": float(100 * np.abs(e).sum() / np.abs(frame.actual).sum()),
            "bias": float(e.mean())}


def main() -> None:
    a_dir, b_dir = BASE / STAGE_A, BASE / "stage_b" / STAGE_B
    a_meta, b_meta = verify(a_dir, STAGE_A_METADATA_SHA), verify(b_dir, STAGE_B_METADATA_SHA)
    register = json.loads((b_dir / "candidate_register.json").read_text(encoding="utf-8"))
    if sha256(b_dir / "candidate_register.json") != b_meta["candidate_register_sha256"]:
        raise ValueError("Candidate register does not match the stage B metadata")
    windows = {"primary": register["windows"]["primary"], "secondary": register["windows"]["secondary"]}
    start = {name: months[0][:7] for name, months in windows.items()}

    # Valid (candidate, window) pairs from the frozen register.
    valid, roles = set(), {}
    for c in register["candidates"]:
        for r in c["roles"]:
            for name, s in start.items():
                if r["assessment_window"].startswith(s):
                    valid.add((c["candidate_id"], name))
                    roles.setdefault((c["candidate_id"], name), []).append(f"{r['role']} ({r['label']})")
    family = {c["candidate_id"]: c["family"] for c in register["candidates"]}

    # Stage A selections.
    selection = json.loads((a_dir / "selection.json").read_text(encoding="utf-8"))
    summaries = {"primary": pd.read_csv(a_dir / "config_summary_primary.csv").set_index("config_id"),
                 "secondary": pd.read_csv(a_dir / "config_summary_full_year.csv").set_index("config_id")}
    configs = pd.read_csv(a_dir / "configurations.csv").set_index("config_id")
    rows = []
    for basis, folds in (("primary", "2024-01 to 2024-11"), ("secondary", "2024-01 to 2024-12")):
        s = summaries[basis]
        for fam, chosen in selection[basis]["families"].items():
            picks = {"fixed control": f"{fam}_control", "pre-declared one-SE selection": chosen["selected_config_id"],
                     "paired-difference selection": register["paired_difference_choices"][f"{basis}/{fam}"]["selected_config_id"],
                     "lowest stage A MAE": chosen["best_config_id"]}
            control = float(s.loc[f"{fam}_control", "pooled_mae"])
            for strategy, cid in picks.items():
                mae = float(s.loc[cid, "pooled_mae"])
                rows.append({"selection_folds": folds, "family": fam, "strategy": strategy,
                             "strategy_label": STRATEGY_LABELS[strategy], "config_id": cid,
                             "params": configs.loc[cid, "params"], "stage_a_pooled_mae": mae,
                             "stage_a_monthly_mae_sd": float(s.loc[cid, "monthly_mae_sd"]),
                             "stage_a_rank_in_family": int(s.loc[cid, "rank_in_family"]),
                             "stage_a_minus_control": mae - control, "stage_a_change_pct": 100 * (mae - control) / control})
    stage_a = pd.DataFrame(rows)

    # Stage B summaries recomputed from archived predictions, valid windows only.
    pred = pd.read_csv(b_dir / "predictions.csv.gz", dtype={"org_code": str})
    overall, monthly, seeds = [], [], []
    for name, months in windows.items():
        part = pred.loc[pred.target_period.isin(months)]
        for (cid, seed), g in part.groupby(["candidate_id", "seed"]):
            if (cid, name) not in valid:
                continue
            label = "; ".join(roles[(cid, name)])
            if seed in (42, -1):
                overall.append({"window": name, "candidate_id": cid, "family": family[cid], "roles": label, **metrics(g)})
                for month, gm in g.groupby("target_period"):
                    monthly.append({"window": name, "candidate_id": cid, "target_period": month, "mae": metrics(gm)["mae"]})
            if seed >= 0:
                seeds.append({"window": name, "candidate_id": cid, "family": family[cid], "seed": int(seed), "mae": metrics(g)["mae"]})
    overall, monthly, seeds = pd.DataFrame(overall), pd.DataFrame(monthly), pd.DataFrame(seeds)

    # Consistency with the frozen stage B tables for the same rows.
    frozen = pd.read_csv(b_dir / "overall_metrics.csv").set_index(["window", "candidate_id"])
    for _, r in overall.iterrows():
        if not np.isclose(r.mae, frozen.loc[(r.window, r.candidate_id), "mae"], rtol=0, atol=1e-9):
            raise ValueError(f"Recomputed MAE differs from the frozen run for {r.candidate_id}")

    control = seeds.loc[seeds.candidate_id.str.endswith("_control")].set_index(["window", "family", "seed"]).mae
    seeds["minus_control_same_seed"] = [m - control.get((w, f, s), np.nan) for w, f, s, m in
                                        zip(seeds.window, seeds.family, seeds.seed, seeds.mae)]
    seed_summary = seeds.groupby(["window", "family", "candidate_id"]).agg(
        seeds=("seed", "size"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"), mae_min=("mae", "min"),
        mae_max=("mae", "max"), minus_control_min=("minus_control_same_seed", "min"),
        minus_control_max=("minus_control_same_seed", "max"),
        seeds_better_than_control=("minus_control_same_seed", lambda s: int((s < 0).sum()))).reset_index()
    seed_summary["mae_spread"] = seed_summary.mae_max - seed_summary.mae_min

    comparisons = pd.read_csv(b_dir / "comparisons.csv").rename(columns={
        "mae_difference": "mae_difference_attendances", "mae_diff_ci_low": "mae_difference_ci95_low_attendances",
        "mae_diff_ci_high": "mae_difference_ci95_high_attendances", "mae_change_pct": "mae_change_pct_point_estimate"})
    keep = ["window", "family", "candidate", "reference", "roles", "rows", "mae_candidate", "mae_reference",
            "mae_difference_attendances", "mae_difference_ci95_low_attendances", "mae_difference_ci95_high_attendances",
            "mae_change_pct_point_estimate", "months_better", "months", "providers_better", "providers",
            "rmse_diff", "rmse_diff_ci_low", "rmse_diff_ci_high", "wape_pct_diff", "wape_pct_diff_ci_low",
            "wape_pct_diff_ci_high", "bias_diff", "bias_diff_ci_low", "bias_diff_ci_high", "replicates", "seed"]
    comparisons = comparisons[keep]
    generalisation = pd.read_csv(b_dir / "generalisation.csv").rename(columns={
        "stage_a_change_pct": "stage_a_change_pct_point_estimate", "stage_b_change_pct": "stage_b_change_pct_point_estimate",
        "stage_b_ci_low": "stage_b_mae_difference_ci95_low", "stage_b_ci_high": "stage_b_mae_difference_ci95_high"})

    DEST.mkdir(parents=True, exist_ok=True)
    tables = {"stage_a_selections.csv": stage_a, "stage_b_metrics.csv": overall,
              "stage_b_paired_comparisons.csv": comparisons, "stage_b_generalisation.csv": generalisation,
              "stage_b_seed_sensitivity.csv": seed_summary, "stage_b_monthly_mae.csv": monthly}
    for name, frame in tables.items():
        frame.to_csv(DEST / name, index=False, lineterminator="\n")

    review = BASE / REVIEW
    stopped = BASE / "stage_b" / STOPPED_B
    metadata = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": "N32 publication-aware hyperparameter optimisation (Ridge, Random Forest, HGB)",
        "label": "Stage A: 2024 tuning folds. Stage B: 2025 assessment, out of sample for tuning, not independent validation.",
        "sources": {
            "stage_a_run": {"folder": f"outputs/models/hyperparameter_optimisation/{STAGE_A}",
                            "metadata_sha256": STAGE_A_METADATA_SHA, "fits": a_meta["fits"]},
            "stage_a_review": {"folder": f"outputs/models/hyperparameter_optimisation/{REVIEW}",
                               "files": {p.name: sha256(p) for p in sorted(review.glob("*")) if p.is_file()}},
            "stage_b_run": {"folder": f"outputs/models/hyperparameter_optimisation/stage_b/{STAGE_B}",
                            "metadata_sha256": STAGE_B_METADATA_SHA,
                            "candidate_register_sha256": b_meta["candidate_register_sha256"],
                            "reproduction_gate_sha256": sha256(b_dir / "reproduction_gate.json"),
                            "reproduction_gate_passed": b_meta["reproduction_gate_passed"], "fits": b_meta["fits"]},
            "stopped_stage_b_run": {"folder": f"outputs/models/hyperparameter_optimisation/stage_b/{STOPPED_B}",
                                    "reason": "N17 reproduction gate failed on last-digit CSV parsing differences; no candidate was fitted.",
                                    "files": {p.name: sha256(p) for p in sorted(stopped.glob("*")) if p.is_file()}},
        },
        "assessment_windows": {"primary": f"{windows['primary'][0][:7]} to {windows['primary'][-1][:7]} (selections on 2024-01 to 2024-11)",
                               "secondary": f"{windows['secondary'][0][:7]} to {windows['secondary'][-1][:7]} (selections that used December 2024)"},
        "strategy_labels": STRATEGY_LABELS,
        "limitations": LIMITATIONS,
        "files": {name: {"sha256": sha256(DEST / name)} for name in tables},
    }
    (DEST / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(tables)} tables to {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
