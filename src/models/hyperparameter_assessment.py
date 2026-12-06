"""N32 stage B: 2025 assessment of frozen stage A candidates against the fixed controls.

Order of work:
1. Verify the stage A run and the post-hoc review record.
2. Build the candidate register, deduplicate identical configurations, then write and fingerprint it
   before any 2025 outcome is examined.
3. Reproduce the archived N17 fixed controls at full precision on the N17 cohort. Stop on any mismatch.
4. Fit every registered configuration on the twelve 2025 monthly folds (training labels <= T - 2).
5. Report metrics, paired provider-block intervals, monthly consistency, seed sensitivity and costs.

Candidates selected on January to November 2024 are assessed on January to December 2025. Candidates
selected on all of 2024 are assessed separately from February 2025, because December 2024 outcomes were
not published by the January 2025 decision date. No 2026 outcome is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from src.models import calendar_benchmarks as cb
from src.models import hybrid_forecasting as hf
from src.models import hyperparameter_optimisation as ho
from src.models import retrospective_evaluation as re
from src.models import supervised_models as sm
from src.models.evaluation_splits import assign_chronological_splits, load_verified_features
from src.models.feature_engineering import TARGET_COLUMN

STAGE_A_RUN = "20261205T015342Z_ef7052c9"
STAGE_A_METADATA_SHA = "3822d640b0fd95779e8d61557824ec0212b63f2f2b1d0ad574812ab9821d0859"
REVIEW_DIR = Path("outputs/models/hyperparameter_optimisation/stage_a_review") / f"{STAGE_A_RUN}_review"
PRIMARY_WINDOW = tuple(pd.date_range("2025-01-01", "2025-12-01", freq="MS"))
SECONDARY_WINDOW = tuple(pd.date_range("2025-02-01", "2025-12-01", freq="MS"))
SEEDS = (42, 43, 44, 45, 46)
PRIMARY_SEED = 42
BENCHMARKS = ("E01", "E01c")
KEY = ["org_code", "target_period"]

LABEL = ("Out of sample with respect to N32 tuning. Not independent validation: 2025 informed earlier model and "
         "benchmark decisions (N17 selection, E01c, the residual neural design).")
BOOTSTRAP_NOTE = ("Provider-block bootstrap with months held fixed. It keeps each provider's months together but does "
                  "not account for shocks shared by all providers in the same month, so intervals are likely too narrow.")


# ---------------------------------------------------------------- helpers

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=ho._json_default) + "\n", encoding="utf-8")


def window_labels(window) -> list[str]:
    return [pd.Timestamp(m).strftime("%Y-%m-%d") for m in window]


# ---------------------------------------------------------------- stage A inputs

def verify_stage_a(repo: Path, run: str = STAGE_A_RUN, expected_sha: str = STAGE_A_METADATA_SHA) -> tuple[Path, dict]:
    root = Path(repo) / ho.OUTPUT_PARENT / run
    meta_path = root / "metadata.json"
    if sha256(meta_path) != expected_sha:
        raise ValueError("Stage A metadata fingerprint mismatch")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for name, digest in meta["sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Stage A artefact changed: {name}")
    if meta["dry_run"] or meta["fits"] != 1728:
        raise ValueError("Unexpected stage A run")
    return root, meta


def stage_a_errors(repo: Path, root: Path) -> pd.DataFrame:
    """Row-level absolute errors of every stage A configuration on its 2024 inner rows."""
    features, _ = load_verified_features(Path(repo))
    frame = ho.stage_a_frame(assign_chronological_splits(features))
    rows = pd.concat([t for _, t, _ in ho.inner_folds(frame)], ignore_index=True)
    actual = rows.assign(target_period=rows.target_period.dt.strftime("%Y-%m-%d"))[KEY + [TARGET_COLUMN]]
    pred = pd.read_csv(root / "inner_predictions.csv.gz", dtype={"org_code": str})
    merged = pred.merge(actual, on=KEY, how="left", validate="many_to_one")
    if merged[TARGET_COLUMN].isna().any():
        raise ValueError("Stage A predictions do not match the inner rows")
    merged["abs_error"] = (merged["prediction"] - merged[TARGET_COLUMN].astype(float)).abs()
    return merged


def paired_difference_selection(errors: pd.DataFrame, configs: list[dict], family: str, months) -> dict:
    """Post-hoc rule developed after stage A: one standard error of paired monthly differences from the best."""
    labels = window_labels(months)
    ids = [c["config_id"] for c in configs if c["family"] == family]
    part = errors.loc[errors.config_id.isin(ids) & errors.target_period.isin(labels)]
    wide = part.pivot_table(index=KEY, columns="config_id", values="abs_error")
    if wide.isna().any().any():
        raise ValueError("Configurations were scored on different rows")
    pooled = wide.mean().sort_index()
    best = sorted(pooled.index, key=lambda c: (pooled[c], c))[0]
    eligible = []
    for cid in wide.columns:
        diff = wide[cid] - wide[best]
        monthly = diff.groupby(level="target_period").mean()
        se = monthly.std(ddof=1) / np.sqrt(len(monthly))
        if cid == best or diff.mean() <= se:
            eligible.append(cid)
    by_id = {c["config_id"]: c for c in configs}
    chosen = sorted(eligible, key=lambda c: (ho._simplicity_key(family, by_id[c]["params"]), c))[0]
    return {"selected_config_id": chosen, "best_config_id": best, "within_paired_se": len(eligible),
            "selected_pooled_mae": float(pooled[chosen])}


# ---------------------------------------------------------------- candidate register

def _role(role: str, label: str, basis: str, window) -> dict:
    return {"role": role, "label": label, "selection_folds": basis,
            "assessment_window": f"{pd.Timestamp(window[0]):%Y-%m} to {pd.Timestamp(window[-1]):%Y-%m}"}


def build_register(repo: Path, root: Path) -> dict:
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    configs = [c for f in ho.FAMILIES for c in ho.sample_configurations(f)]
    recorded = pd.read_csv(root / "configurations.csv")
    if sorted(recorded.config_id) != sorted(c["config_id"] for c in configs):
        raise ValueError("Stage A configurations cannot be regenerated exactly")
    for c in configs:
        row = recorded.loc[recorded.config_id.eq(c["config_id"])].iloc[0]
        if json.loads(row.params) != json.loads(ho._canonical(c["params"])):
            raise ValueError(f"Parameter mismatch for {c['config_id']}")
    by_id = {c["config_id"]: c for c in configs}
    errors = stage_a_errors(repo, root)

    plans = {"primary": (ho.PRIMARY_MONTHS, PRIMARY_WINDOW, "2024-01 to 2024-11"),
             "secondary": (ho.STAGE_A_MONTHS, SECONDARY_WINDOW, "2024-01 to 2024-12")}
    entries: dict[tuple, dict] = {}
    paired_choices = {}

    def add(config_id: str, role: dict) -> None:
        c = by_id[config_id]
        effective = ho.effective_params(c["family"], c["params"])
        key = (c["family"], json.dumps(effective, sort_keys=True, default=str))
        if key not in entries:
            stochastic = "random_state" in c["params"]
            entries[key] = {"candidate_id": config_id, "kind": "model", "family": c["family"],
                            "config_id": config_id, "params": c["params"], "effective_params": effective,
                            "seeds": list(SEEDS) if stochastic else [PRIMARY_SEED], "roles": []}
        elif entries[key]["config_id"] != config_id:
            entries[key].setdefault("duplicate_config_ids", []).append(config_id)
        if role not in entries[key]["roles"]:
            entries[key]["roles"].append(role)

    for basis, (months, window, folds_label) in plans.items():
        chosen = selection[basis]["families"]
        for family in ho.FAMILIES:
            add(f"{family}_control", _role("fixed control", "original fixed configuration", folds_label, window))
            add(chosen[family]["selected_config_id"],
                _role("pre-declared one-SE selection", "pre-declared", folds_label, window))
            paired = paired_difference_selection(errors, configs, family, months)
            paired_choices[f"{basis}/{family}"] = paired
            add(paired["selected_config_id"],
                _role("paired-difference selection", "post-hoc: strategy developed after examining stage A",
                      folds_label, window))
            add(chosen[family]["best_config_id"],
                _role("lowest stage A MAE", "post-hoc: strategy developed after examining stage A", folds_label, window))

    models = sorted(entries.values(), key=lambda e: (ho.FAMILIES.index(e["family"]), e["candidate_id"]))
    benchmarks = [{"candidate_id": b, "kind": "benchmark", "family": "statistical benchmark", "seeds": [],
                   "roles": [_role("statistical benchmark", "parameter-free reference", "none", w)
                             for w in (PRIMARY_WINDOW, SECONDARY_WINDOW)]} for b in BENCHMARKS]
    review = Path(repo) / REVIEW_DIR
    return {"stage": "N32", "part": "B", "stage_a_run": STAGE_A_RUN, "stage_a_metadata_sha256": STAGE_A_METADATA_SHA,
            "review_record": {p.name: sha256(p) for p in sorted(review.glob("*")) if p.is_file()},
            "windows": {"primary": window_labels(PRIMARY_WINDOW), "secondary": window_labels(SECONDARY_WINDOW)},
            "primary_seed": PRIMARY_SEED, "seeds": list(SEEDS), "cohort": "N17 common cohort (1,452 scored 2025 rows)",
            "features": list(ho.CORE), "paired_difference_choices": paired_choices,
            "candidates": models + benchmarks,
            "statement": "Frozen before any 2025 outcome was examined. 2025 results are not used to change these entries."}


def freeze_register(register: dict, dest: Path) -> str:
    path = dest / "candidate_register.json"
    _write_json(path, register)
    digest = sha256(path)
    _write_json(dest / "register_freeze.json", {"candidate_register_sha256": digest,
                                                "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                "note": register["statement"]})
    return digest


def check_register(dest: Path, digest: str) -> dict:
    path = dest / "candidate_register.json"
    if sha256(path) != digest:
        raise ValueError("Candidate register changed after it was frozen")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- N17 reproduction gate

def compare_with_archive(new: pd.DataFrame, archived: pd.DataFrame) -> dict:
    """Exact, key-matched comparison of new and archived predictions."""
    a = archived.set_index(KEY).sort_index()
    n = new.set_index(KEY).sort_index()
    if a.index.duplicated().any() or n.index.duplicated().any():
        raise ValueError("Duplicate prediction keys")
    keys_match = a.index.equals(n.index)
    out = {"rows_new": int(len(n)), "rows_archived": int(len(a)), "keys_match": bool(keys_match)}
    if keys_match:
        for col in ("raw_prediction", "prediction"):
            diff = (n[col].to_numpy(float) - a[col].to_numpy(float))
            out[f"{col}_max_abs_diff"] = float(np.abs(diff).max())
            out[f"{col}_identical"] = bool(np.array_equal(n[col].to_numpy(float), a[col].to_numpy(float)))
    return out


def reproduction_gate(repo: Path, folds: list, workers: int) -> dict:
    lock, info = re.verify_n17(repo)
    root = Path(repo) / "outputs/models/hybrid_validation" / re.N17_RUN
    if tuple(hf.FEATURE_SETS["E02"]) != ho.CORE:
        raise ValueError("E02 feature set differs from the N32 core features")
    archived_folds = pd.read_csv(root / "folds.csv")
    # round_trip parsing is required: pandas' default fast parser can differ from the written value in the
    # last binary digit, which made the first gate run fail on otherwise identical predictions.
    archived_pred = pd.read_csv(root / "predictions.csv", dtype={"org_code": str}, float_precision="round_trip")
    archived_metrics = pd.read_csv(root / "metrics.csv", float_precision="round_trip")
    meta = json.loads((root / "hybrid_metadata.json").read_text(encoding="utf-8"))

    report = {"n17": info, "training_keys_archived": False,
              "training_keys_note": "N17 archived per-fold training row counts but not the training keys. Counts and "
                                    "the latest training month are compared; individual training rows cannot be.",
              "folds": [], "families": {}}
    for (train, test, record), (_, arch) in zip(folds, archived_folds.iterrows()):
        report["folds"].append({"target_period": f"{record['target_period']:%Y-%m-%d}",
                                "archived_target_period": str(arch.target_period)[:10],
                                "training_rows": int(len(train)), "archived_training_rows": int(arch.common_training_rows),
                                "evaluation_rows": int(len(test)), "archived_evaluation_rows": int(arch.common_evaluation_rows),
                                "training_max_target": f"{record['training_max_target']:%Y-%m-%d}",
                                "archived_training_max_target": str(arch.training_max_target)})
    fold_ok = len(report["folds"]) == len(archived_folds) == 12 and all(
                  f["target_period"] == f["archived_target_period"]
                  and f["training_rows"] == f["archived_training_rows"] and f["evaluation_rows"] == f["archived_evaluation_rows"]
                  and f["training_max_target"] == f["archived_training_max_target"][:10] for f in report["folds"])

    controls = [{"candidate_id": f"{f}_control", "family": f, "params": ho.control_params(f)} for f in ho.FAMILIES]
    for c in controls:
        if meta["model_params"][c["family"]] != c["params"]:
            raise ValueError(f"Archived N17 parameters differ for {c['family']}")
    results = Parallel(n_jobs=workers, backend="loky")(delayed(fit_candidate)(c, PRIMARY_SEED, folds) for c in controls)
    all_ok = fold_ok
    for c, (pred, _) in zip(controls, results):
        arch = archived_pred.loc[archived_pred.experiment.eq("E02") & archived_pred.model.eq(c["family"])].copy()
        arch["target_period"] = pd.to_datetime(arch.target_period).dt.strftime("%Y-%m-%d")
        cmp = compare_with_archive(pred[KEY + ["raw_prediction", "prediction"]], arch[KEY + ["raw_prediction", "prediction"]])
        recorded = float(archived_metrics.loc[archived_metrics.experiment.eq("E02")
                                              & archived_metrics.model.eq(c["family"]), "mae"].iloc[0])
        actual = arch.set_index(KEY)[TARGET_COLUMN].astype(float)
        new_mae = float((pred.set_index(KEY).prediction - actual.reindex(pred.set_index(KEY).index)).abs().mean())
        arch_mae = float((arch.set_index(KEY).prediction - actual).abs().mean())
        cmp.update({"recorded_mae": recorded, "mae_from_archived_predictions": arch_mae, "reproduced_mae": new_mae,
                    "reproduced_minus_recorded": new_mae - recorded, "mae_identical": new_mae == arch_mae})
        ok = cmp["keys_match"] and cmp["raw_prediction_identical"] and cmp["prediction_identical"] and cmp["mae_identical"]
        cmp["passed"] = bool(ok)
        report["families"][c["family"]] = cmp
        all_ok = all_ok and ok
    report["folds_match"] = bool(fold_ok)
    report["passed"] = bool(all_ok)
    report["environment"] = {"archived": meta["environment"], "current": {"python": platform.python_version(),
                             "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    return report


# ---------------------------------------------------------------- fitting

def fit_candidate(candidate: dict, seed: int, folds: list) -> tuple[pd.DataFrame, list[dict]]:
    params = dict(candidate["params"])
    if "random_state" in params:
        params["random_state"] = seed
    rows, costs = [], []
    with threadpool_limits(limits=1):
        for train, test, record in folds:
            wall, cpu = time.perf_counter(), time.process_time()
            pipe = sm.fit_model(candidate["family"], train, feature_columns=list(ho.CORE), **params)
            fit_wall, fit_cpu = time.perf_counter() - wall, time.process_time() - cpu
            pred = sm.predict_with_model(pipe, test, feature_columns=list(ho.CORE))
            rows.append(pd.DataFrame({"candidate_id": candidate["candidate_id"], "seed": seed,
                                      "org_code": test.org_code.astype(str).to_numpy(),
                                      "target_period": f"{record['target_period']:%Y-%m-%d}",
                                      "actual": test[TARGET_COLUMN].astype(float).to_numpy(),
                                      "raw_prediction": pred.raw_prediction.to_numpy(),
                                      "prediction": pred.prediction.to_numpy()}))
            costs.append({"candidate_id": candidate["candidate_id"], "seed": seed,
                          "target_period": f"{record['target_period']:%Y-%m-%d}", "training_rows": len(train),
                          "fit_seconds": fit_wall, "fit_cpu_seconds": fit_cpu})
    return pd.concat(rows, ignore_index=True), costs


def benchmark_predictions(folds: list) -> pd.DataFrame:
    rows = []
    for _, test, record in folds:
        for name in BENCHMARKS:
            p = cb.predict(test, name).to_numpy(float)
            rows.append(pd.DataFrame({"candidate_id": name, "seed": -1, "org_code": test.org_code.astype(str).to_numpy(),
                                      "target_period": f"{record['target_period']:%Y-%m-%d}",
                                      "actual": test[TARGET_COLUMN].astype(float).to_numpy(),
                                      "raw_prediction": p, "prediction": p}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- analysis

def metrics(frame: pd.DataFrame) -> dict:
    e = frame.prediction.to_numpy(float) - frame.actual.to_numpy(float)
    return {"rows": int(len(frame)), "providers": int(frame.org_code.nunique()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())), "wape_pct": float(100 * np.abs(e).sum() / np.abs(frame.actual).sum()),
            "bias": float(e.mean())}


def compare(primary: pd.DataFrame, a: str, b: str, months: list[str]) -> dict:
    part = primary.loc[primary.target_period.isin(months) & primary.candidate_id.isin([a, b])]
    wide = part.pivot_table(index=KEY, columns="candidate_id", values="prediction")
    actual = part.drop_duplicates(KEY).set_index(KEY).actual.reindex(wide.index)
    ea, eb = (wide[a] - actual).abs(), (wide[b] - actual).abs()
    diff = ea - eb
    monthly = diff.groupby(level="target_period").mean()
    provider = diff.groupby(level="org_code").mean()
    boot = cb.paired_provider_bootstrap(part.rename(columns={"candidate_id": "experiment"}), a, b)
    return {"candidate": a, "reference": b, "rows": int(len(diff)), "mae_candidate": float(ea.mean()),
            "mae_reference": float(eb.mean()), "mae_difference": float(diff.mean()),
            "mae_change_pct": float(100 * diff.mean() / eb.mean()),
            "months_better": int((monthly < 0).sum()), "months": int(len(monthly)),
            "providers_better": int((provider < 0).sum()), "providers": int(len(provider)),
            **{k: boot[k] for k in boot if k.endswith(("_diff", "_ci_low", "_ci_high")) or k in
               ("share_replicates_a_better_mae", "mae_ci_excludes_zero", "replicates", "seed")}}


def analyse(register: dict, predictions: pd.DataFrame, stage_a_root: Path) -> dict[str, pd.DataFrame]:
    primary = predictions.loc[predictions.seed.isin([PRIMARY_SEED, -1])]
    windows = {"primary": register["windows"]["primary"], "secondary": register["windows"]["secondary"]}
    summary_a = {"primary": pd.read_csv(stage_a_root / "config_summary_primary.csv"),
                 "secondary": pd.read_csv(stage_a_root / "config_summary_full_year.csv")}
    overall, monthly, comparisons, generalisation = [], [], [], []
    for name, months in windows.items():
        part = primary.loc[primary.target_period.isin(months)]
        for cid, g in part.groupby("candidate_id"):
            overall.append({"window": name, "candidate_id": cid, **metrics(g)})
            for month, gm in g.groupby("target_period"):
                monthly.append({"window": name, "candidate_id": cid, "target_period": month, **metrics(gm)})
        for c in register["candidates"]:
            if c["kind"] != "model":
                continue
            roles = [r for r in c["roles"] if r["assessment_window"].startswith(months[0][:7])]
            if not roles:
                continue
            control = f"{c['family']}_control"
            role_names = "; ".join(f"{r['role']} ({r['label']})" for r in roles)
            if c["candidate_id"] != control:
                row = compare(primary, c["candidate_id"], control, months)
                comparisons.append({"window": name, "family": c["family"], "roles": role_names, "against": "fixed control", **row})
                stage_a = summary_a[name].set_index("config_id").pooled_mae
                a_diff = float(stage_a[c["config_id"]] - stage_a[control])
                generalisation.append({"window": name, "family": c["family"], "candidate_id": c["candidate_id"],
                                       "roles": role_names, "stage_a_mae_difference": a_diff,
                                       "stage_a_change_pct": 100 * a_diff / float(stage_a[control]),
                                       "stage_b_mae_difference": row["mae_difference"],
                                       "stage_b_change_pct": row["mae_change_pct"],
                                       "stage_b_ci_low": row["mae_diff_ci_low"], "stage_b_ci_high": row["mae_diff_ci_high"],
                                       "same_direction": bool(np.sign(a_diff) == np.sign(row["mae_difference"]))})
            row = compare(primary, c["candidate_id"], "E01c", months)
            comparisons.append({"window": name, "family": c["family"], "roles": role_names, "against": "E01c", **row})
        row = compare(primary, "E01", "E01c", months)
        comparisons.append({"window": name, "family": "statistical benchmark", "roles": "benchmark", "against": "E01c", **row})

    seeds = []
    for (cid, seed), g in predictions.loc[predictions.seed.ge(0) & predictions.target_period.isin(windows["primary"])].groupby(["candidate_id", "seed"]):
        seeds.append({"candidate_id": cid, "seed": int(seed), **metrics(g)})
    seeds = pd.DataFrame(seeds)
    family_of = {c["candidate_id"]: c.get("family") for c in register["candidates"]}
    seeds["family"] = seeds.candidate_id.map(family_of)
    control_mae = seeds.loc[seeds.candidate_id.str.endswith("_control")].set_index(["family", "seed"]).mae
    seeds["minus_control_same_seed"] = [m - control_mae.get((f, s), np.nan) for f, s, m in zip(seeds.family, seeds.seed, seeds.mae)]
    seed_summary = seeds.groupby(["family", "candidate_id"]).agg(
        seeds=("seed", "size"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"), mae_min=("mae", "min"), mae_max=("mae", "max"),
        minus_control_min=("minus_control_same_seed", "min"), minus_control_max=("minus_control_same_seed", "max"),
        seeds_better_than_control=("minus_control_same_seed", lambda s: int((s < 0).sum()))).reset_index()
    return {"overall_metrics": pd.DataFrame(overall), "monthly_metrics": pd.DataFrame(monthly),
            "comparisons": pd.DataFrame(comparisons), "generalisation": pd.DataFrame(generalisation),
            "seed_metrics": seeds, "seed_summary": seed_summary}


def monthly_figure(monthly: pd.DataFrame, register: dict, dest: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest.mkdir(exist_ok=True)
    out = []
    data = monthly.loc[monthly.window.eq("primary")]
    for family in ho.FAMILIES:
        ids = [c["candidate_id"] for c in register["candidates"] if c.get("family") == family]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for cid in ids + ["E01c"]:
            g = data.loc[data.candidate_id.eq(cid)].sort_values("target_period")
            style = {"color": "#C44E52", "linewidth": 2.2} if cid.endswith("_control") else (
                {"color": "grey", "linestyle": "--"} if cid == "E01c" else {"linewidth": 1.2})
            ax.plot(pd.to_datetime(g.target_period).dt.strftime("%b"), g.mae, marker="o", markersize=3, label=cid, **style)
        ax.set_ylabel("MAE (attendances)")
        ax.set_title(f"N32 stage B, 2025 monthly MAE: {family}", fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = dest / f"monthly_{family}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        out.append(path.name)
    return out


# ---------------------------------------------------------------- run

def run_stage_b(repo: Path, *, workers: int = 4) -> Path:
    repo = Path(repo).resolve()
    started = time.perf_counter()
    stage_a_root, _ = verify_stage_a(repo)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    dest = repo / ho.OUTPUT_PARENT / "stage_b" / stamp
    dest.mkdir(parents=True, exist_ok=False)

    # 1. Freeze the candidate register before any 2025 data is prepared.
    register = build_register(repo, stage_a_root)
    digest = freeze_register(register, dest)

    # 2. N17 cohort and reproduction gate.
    df, provenance = hf.prepare_validation(repo)
    folds = list(hf.monthly_folds(df))
    if len(folds) != 12 or any(r["target_period"].year != 2025 for _, _, r in folds):
        raise ValueError("Stage B must use the twelve 2025 folds")
    gate = reproduction_gate(repo, folds, workers)
    _write_json(dest / "reproduction_gate.json", gate)
    if not gate["passed"]:
        raise RuntimeError(f"N17 reproduction gate failed; see {dest / 'reproduction_gate.json'}. Stage B stopped.")

    # 3. Fit every registered configuration and seed.
    register = check_register(dest, digest)
    jobs = [(c, s) for c in register["candidates"] if c["kind"] == "model" for s in c["seeds"]]
    fit_start = time.perf_counter()
    results = Parallel(n_jobs=workers, backend="loky")(delayed(fit_candidate)(c, s, folds) for c, s in jobs)
    fit_wall = time.perf_counter() - fit_start
    predictions = pd.concat([p for p, _ in results] + [benchmark_predictions(folds)], ignore_index=True)
    costs = pd.DataFrame([row for _, cs in results for row in cs])
    for cid, g in predictions.groupby(["candidate_id", "seed"]):
        if g.duplicated(KEY).any() or len(g) != 1452:
            raise ValueError(f"Unmatched evaluation rows for {cid}")

    # Controls at seed 42 must equal the reproduction run.
    for family in ho.FAMILIES:
        p = predictions.loc[predictions.candidate_id.eq(f"{family}_control") & predictions.seed.eq(PRIMARY_SEED)]
        if not np.isclose(metrics(p)["mae"], gate["families"][family]["reproduced_mae"], rtol=0, atol=0):
            raise ValueError("Control predictions differ from the reproduction gate")

    # 4. Analysis, with the register re-checked first.
    register = check_register(dest, digest)
    tables = analyse(register, predictions, stage_a_root)
    predictions.to_csv(dest / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    costs.to_csv(dest / "compute_costs.csv", index=False)
    costs.groupby("candidate_id").agg(fits=("fit_seconds", "size"), fit_seconds_total=("fit_seconds", "sum"),
                                      fit_seconds_mean=("fit_seconds", "mean"), fit_cpu_seconds_total=("fit_cpu_seconds", "sum")
                                      ).reset_index().to_csv(dest / "compute_costs_summary.csv", index=False)
    pd.DataFrame([{k: (r[k] if not isinstance(r[k], pd.Timestamp) else f"{r[k]:%Y-%m-%d}") for k in r}
                  for _, _, r in folds]).to_csv(dest / "folds.csv", index=False)
    for name, frame in tables.items():
        frame.to_csv(dest / f"{name}.csv", index=False)
    figures = monthly_figure(tables["monthly_metrics"], register, dest / "figures")

    metadata = {"stage": "N32", "part": "B", "label": LABEL, "bootstrap_note": BOOTSTRAP_NOTE,
                "candidate_register_sha256": digest, "stage_a_run": STAGE_A_RUN,
                "stage_a_metadata_sha256": STAGE_A_METADATA_SHA, "n17_provenance": provenance,
                "reproduction_gate_passed": gate["passed"], "fits": int(len(costs)), "workers": workers,
                "cpu_count": os.cpu_count(), "fit_wall_seconds": fit_wall,
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
                "figures": figures, "total_wall_seconds": time.perf_counter() - started}
    metadata["sha256"] = {p.relative_to(dest).as_posix(): sha256(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    _write_json(dest / "metadata.json", metadata)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="N32 stage B assessment")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(f"Stage B output: {run_stage_b(args.repo, workers=args.workers)}")


if __name__ == "__main__":
    main()
