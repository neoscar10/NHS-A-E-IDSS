"""Export a small, fingerprinted summary of archived research results into results/research_summary/.

The script reads archived run folders (read-only), checks every source file against the SHA-256
recorded in its run metadata, copies the selected tables byte for byte and derives one headline
MAE table from those copies. Nothing is retrained or recomputed from predictions.

Usage:
    python scripts/export_research_summary.py --source-root <folder holding outputs/models>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results" / "research_summary"

RUNS = {
    "N17": ("outputs/models/hybrid_validation/20261129T215757Z_d1d81aec", "hybrid_metadata.json"),
    "N27_validation": ("outputs/models/residual_neural_forecasting/20261203T224418Z_00e0017e", "metadata.json"),
    "N27_retrospective": ("outputs/models/residual_neural_forecasting/20261203T235252Z_a7867899", "metadata.json"),
    "N28": ("outputs/models/neural_retrospective_comparison/20261203T235252Z_a7867899", "metadata.json"),
    "N30": ("outputs/models/expected_utility/20261204T005509Z_b1bd1919", "metadata.json"),
    "N31": ("outputs/models/decision_probability/20261204T005412Z_7f522914", "metadata.json"),
}

# (run, source file, exported name, evidence label)
COPIES = (
    ("N17", "metrics.csv", "validation_2025_supervised_metrics.csv", "2025 validation"),
    ("N27_validation", "seed_metrics.csv", "validation_2025_neural_seed_metrics.csv", "2025 validation"),
    ("N27_validation", "paired_provider_bootstrap.csv", "validation_2025_neural_paired_ci.csv", "2025 validation"),
    ("N27_retrospective", "seed_metrics.csv", "retrospective_2026_neural_seed_metrics.csv",
     "exploratory retrospective, post-selection"),
    ("N28", "matched_metrics.csv", "retrospective_2026_matched_metrics.csv",
     "exploratory retrospective, post-selection"),
    ("N28", "paired_comparisons.csv", "retrospective_2026_paired_ci.csv",
     "exploratory retrospective, post-selection"),
    ("N31", "probability_metrics.csv", "decision_probability_2026.csv",
     "exploratory retrospective; hypothetical event thresholds"),
    ("N31", "hypothetical_policy_metrics.csv", "expected_utility_policy_2026.csv",
     "exploratory retrospective; hypothetical utilities"),
    ("N30", "utility_matrix.csv", "hypothetical_utility_matrix.csv", "hypothetical utilities"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_run(source_root: Path, run: str) -> tuple[Path, dict, str]:
    folder, meta_name = RUNS[run]
    path = source_root / folder
    meta_path = path / meta_name
    if not meta_path.is_file():
        raise FileNotFoundError(f"{run}: metadata missing at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    recorded = meta.get("sha256")
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError(f"{run}: metadata has no file fingerprints")
    for name, expected in recorded.items():
        if sha256(path / name) != expected:
            raise ValueError(f"{run}: fingerprint mismatch for {name}")
    return path, meta, sha256(meta_path)


def seed_summary(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    neural = seed_metrics.loc[seed_metrics["seed"].ge(0)]
    summary = neural.groupby("model")["mae"].agg(mean="mean", min="min", max="max")
    primary = neural.loc[neural["seed"].eq(42)].set_index("model")["mae"]
    if set(primary.index) != set(summary.index):
        raise ValueError("Seed 42 missing for some neural models")
    return summary.assign(seed_42=primary)


def headline(dest: Path) -> pd.DataFrame:
    """Derive the headline table from the exported copies only."""
    val = pd.read_csv(dest / "validation_2025_supervised_metrics.csv")
    v14 = pd.read_csv(ROOT / "results/v14/benchmarks/metrics.csv")
    test = pd.read_csv(dest / "retrospective_2026_matched_metrics.csv").set_index("model")["mae"]
    nv = seed_summary(pd.read_csv(dest / "validation_2025_neural_seed_metrics.csv"))
    nt = seed_summary(pd.read_csv(dest / "retrospective_2026_neural_seed_metrics.csv"))
    rows = []
    for exp in ("E01", "E01c"):
        v = v14.loc[v14.split.eq("validation") & v14.experiment.eq(exp), "mae"].iloc[0]
        rows.append({"model": exp, "family": "statistical benchmark", "validation_2025_mae": v,
                     "retrospective_2026_mae": test[exp]})
    for exp, label in (("E02", "core features"), ("E03", "raw-feature control"), ("E05", "selected hybrid")):
        for model in ("ridge", "random_forest", "hist_gradient_boosting"):
            v = val.loc[val.experiment.eq(exp) & val.model.eq(model), "mae"].iloc[0]
            t = test.get(exp) if model == "hist_gradient_boosting" else None
            rows.append({"model": f"{exp} {model}", "family": f"supervised, {label}",
                         "validation_2025_mae": v, "retrospective_2026_mae": t})
    for model in nv.index:
        rows.append({"model": model, "family": "neural (seed 42; seed range across 42 to 44)",
                     "validation_2025_mae": nv.loc[model, "seed_42"],
                     "validation_2025_seed_min": nv.loc[model, "min"], "validation_2025_seed_max": nv.loc[model, "max"],
                     "validation_2025_seed_mean": nv.loc[model, "mean"],
                     "retrospective_2026_mae": nt.loc[model, "seed_42"],
                     "retrospective_2026_seed_min": nt.loc[model, "min"], "retrospective_2026_seed_max": nt.loc[model, "max"],
                     "retrospective_2026_seed_mean": nt.loc[model, "mean"]})
    out = pd.DataFrame(rows)
    out["validation_rows"] = 1452
    out["retrospective_rows"] = 1086
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.source_root.resolve()

    runs = {run: verified_run(source_root, run) for run in RUNS}
    DEST.mkdir(parents=True, exist_ok=True)
    exported = {}
    for run, name, target, label in COPIES:
        src = runs[run][0] / name
        shutil.copyfile(src, DEST / target)
        if sha256(DEST / target) != sha256(src):
            raise ValueError(f"Copy changed {target}")
        exported[target] = {"source_run": run, "source_file": f"{RUNS[run][0]}/{name}",
                            "sha256": sha256(DEST / target), "label": label}

    table = headline(DEST)
    table.to_csv(DEST / "headline_mae.csv", index=False, lineterminator="\n")
    exported["headline_mae.csv"] = {"source_run": "derived from the exported copies and results/v14",
                                    "sha256": sha256(DEST / "headline_mae.csv"),
                                    "label": "2025 validation and exploratory 2026 retrospective, post-selection"}

    metadata = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Aggregate copies of archived results so the team guide figures can be checked without the full archive.",
        "method": "Byte-for-byte copies of fingerprint-verified archive tables; headline_mae.csv is a selection of those values.",
        "labels": {
            "2025 validation": "Used for model selection in N17 and design decisions in N27.",
            "exploratory retrospective, post-selection": "2026 informed earlier decisions (E01c, the E02 default and the residual design). Not an independent test.",
            "hypothetical utilities": "Illustrative preferences, not measured costs or effects.",
        },
        "sources": {run: {"folder": RUNS[run][0], "metadata_file": RUNS[run][1], "metadata_sha256": meta_sha}
                    for run, (_, _, meta_sha) in runs.items()},
        "files": exported,
    }
    (DEST / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(exported)} files to {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
