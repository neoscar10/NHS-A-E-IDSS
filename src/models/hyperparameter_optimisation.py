"""N32: publication-aware hyperparameter optimisation for Ridge, Random Forest and HGB.

Stage A searches each model family on monthly inner folds with 2024 target months. Every fold
trains only on labels published by its decision date (target <= T - 2), uses the 13 causal core
features and scores every configuration on identical rows. The original fixed configurations
are included unchanged as controls.

Two selections are made from the same results:
* primary: January to November 2024 folds, so the choice was available on 31 December 2024,
  the decision date for a January 2025 forecast;
* secondary: all twelve 2024 folds, which would not have been available at that date.

Stage B (2025 assessment) is in ``src/models/hyperparameter_assessment.py``. Stage C (2026 exploratory
run) needs separate approval and is not implemented. No 2025 or 2026 outcome is read in stage A.
"""
from __future__ import annotations

import argparse
import copy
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

from src.models import supervised_models as sm
from src.models.evaluation_splits import (
    assign_chronological_splits,
    get_expanding_window_split,
    load_verified_features,
)
from src.models.feature_engineering import TARGET_COLUMN

STAGE = "N32"
FAMILIES = ("ridge", "random_forest", "hist_gradient_boosting")
STAGE_A_MONTHS = tuple(pd.date_range("2024-01-01", "2024-12-01", freq="MS"))
PRIMARY_MONTHS = tuple(pd.date_range("2024-01-01", "2024-11-01", freq="MS"))
STAGE_A_LIMIT = pd.Timestamp("2025-01-01")  # no row with this target month or later is used
SAMPLER_SEED = 20261205
BUDGET = {"random_forest": 40, "hist_gradient_boosting": 60}
CORE = tuple(sm.get_core_feature_columns())
KEYS = ("org_code", "origin_period", "decision_date", "target_period")
SPLIT_COLUMNS = ("split", "evaluation_eligible", "has_complete_core_features")
STAGE_A_COLUMNS = KEYS + (TARGET_COLUMN,) + SPLIT_COLUMNS + CORE
OUTPUT_PARENT = Path("outputs/models/hyperparameter_optimisation")

# Log-spaced alphas from 1e-3 to 1e4, with the control value 10 added exactly.
RIDGE_ALPHAS = tuple(sorted(set(float(a) for a in np.logspace(-3, 4, 41)) | {10.0}))

SEARCH_SPACE = {
    "ridge": {"alpha": {"grid": "41 log-spaced values from 1e-3 to 1e4 plus 10.0"}},
    "random_forest": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [8, 12, 16, 24, None],
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "max_features": [0.33, 0.5, 0.75, 1.0],
        "max_samples": [0.5, 0.7, None],
        "fixed": {"random_state": 42, "n_jobs": 1},
    },
    "hist_gradient_boosting": {
        "learning_rate": {"log_uniform": [0.01, 0.2]},
        "max_iter": [100, 200, 400, 800],
        "max_leaf_nodes": [7, 15, 31, 63],
        "min_samples_leaf": [5, 10, 20, 50, 100],
        "l2_regularization": {"zero_probability": 0.2, "log_uniform": [0.001, 10.0]},
        "max_features": [0.5, 0.75, 1.0],
        "loss": ["squared_error", "absolute_error"],
        "fixed": {"early_stopping": False, "random_state": 42},
    },
}

SELECTION_RULE = (
    "For each family, find the configuration with the lowest pooled MAE over the selection folds. "
    "Its standard error is the standard deviation of its monthly MAEs divided by the square root of the "
    "number of folds. Among configurations whose pooled MAE is no more than the best plus one standard "
    "error, choose the simplest by the family order below, then by config_id. Monthly errors are "
    "temporally dependent, so this is a pragmatic simplicity heuristic rather than a formal test."
)
SIMPLICITY_ORDER = {
    "ridge": "largest alpha",
    "random_forest": "largest min_samples_leaf, then smallest max_depth (None counts as unlimited), then fewest trees",
    "hist_gradient_boosting": "smallest max_iter x max_leaf_nodes, then largest min_samples_leaf, then largest l2_regularization",
}


# ---------------------------------------------------------------- configurations

def control_params(family: str) -> dict:
    return copy.deepcopy(sm.DEFAULT_MODEL_PARAMS[family])


def _canonical(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def _draw(family: str, rng: np.random.Generator) -> dict:
    space = SEARCH_SPACE[family]
    pick = lambda values: values[int(rng.integers(len(values)))]
    if family == "random_forest":
        params = {k: pick(space[k]) for k in ("n_estimators", "max_depth", "min_samples_leaf",
                                              "max_features", "max_samples")}
    else:
        lo, hi = space["learning_rate"]["log_uniform"]
        params = {"learning_rate": float(f"{np.exp(rng.uniform(np.log(lo), np.log(hi))):.4g}")}
        params.update({k: pick(space[k]) for k in ("max_iter", "max_leaf_nodes", "min_samples_leaf",
                                                   "max_features", "loss")})
        l2 = space["l2_regularization"]
        if rng.uniform() < l2["zero_probability"]:
            params["l2_regularization"] = 0.0
        else:
            lo, hi = l2["log_uniform"]
            params["l2_regularization"] = float(f"{np.exp(rng.uniform(np.log(lo), np.log(hi))):.4g}")
    return {**params, **space["fixed"]}


def sample_configurations(family: str, n: int | None = None, seed: int = SAMPLER_SEED) -> list[dict]:
    """Return the control first, then the searched configurations, without duplicates."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}")
    control = control_params(family)
    configs = [{"config_id": f"{family}_control", "family": family, "is_control": True, "params": control}]
    seen = {_canonical(control)}
    if family == "ridge":
        for i, alpha in enumerate(RIDGE_ALPHAS):
            params = {"alpha": alpha}
            if _canonical(params) in seen:
                continue
            seen.add(_canonical(params))
            configs.append({"config_id": f"ridge_{i:03d}", "family": family, "is_control": False, "params": params})
        return configs
    n = BUDGET[family] if n is None else n
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    attempts = 0
    while len(configs) < n + 1:
        attempts += 1
        if attempts > 100 * (n + 1):
            raise RuntimeError(f"Could not draw {n} distinct {family} configurations")
        params = _draw(family, rng)
        if _canonical(params) in seen:
            continue
        seen.add(_canonical(params))
        configs.append({"config_id": f"{family}_{len(configs):03d}", "family": family,
                        "is_control": False, "params": params})
    return configs


# ---------------------------------------------------------------- data and folds

def stage_a_frame(split_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only causal core columns and rows with target months before 2025."""
    if "split" not in split_df.columns:
        split_df = assign_chronological_splits(split_df)
    missing = [c for c in STAGE_A_COLUMNS if c not in split_df.columns]
    if missing:
        raise ValueError(f"Stage A input is missing columns: {missing}")
    frame = split_df.loc[split_df["target_period"].lt(STAGE_A_LIMIT), list(STAGE_A_COLUMNS)]
    return frame.reset_index(drop=True)


def inner_folds(frame: pd.DataFrame, months=STAGE_A_MONTHS):
    """Yield (train, evaluation, record) for each 2024 target month with T - 2 cutoffs."""
    if set(frame.columns) - set(STAGE_A_COLUMNS):
        raise ValueError("Stage A frame contains columns outside the causal core contract")
    if frame["target_period"].ge(STAGE_A_LIMIT).any():
        raise ValueError("Stage A frame contains target months from 2025 onwards")
    for month in months:
        month = pd.Timestamp(month)
        if month not in STAGE_A_MONTHS:
            raise ValueError(f"Stage A inner folds must use 2024 target months; got {month.date()}")
        fold = get_expanding_window_split(frame, month)
        cutoff = fold["latest_published_period"]
        train = fold["train_df"]
        train = train.loc[train["has_complete_core_features"] & train[list(CORE)].notna().all(axis=1)]
        evaluable = fold["eval_evaluable_df"]
        complete = evaluable["has_complete_core_features"] & evaluable[list(CORE)].notna().all(axis=1)
        test = evaluable.loc[complete]
        if train.empty or test.empty:
            raise ValueError(f"Empty inner fold for {month.date()}")
        if train["target_period"].max() > cutoff or cutoff != month - pd.DateOffset(months=2):
            raise ValueError("Publication cutoff violated")
        if not test["origin_period"].eq(cutoff).all():
            raise ValueError("Evaluation origin is not T - 2")
        record = {"target_period": month.strftime("%Y-%m-%d"), "decision_date": fold["decision_date"].strftime("%Y-%m-%d"),
                  "latest_published_period": cutoff.strftime("%Y-%m-%d"),
                  "training_rows": int(len(train)), "training_max_target": train["target_period"].max().strftime("%Y-%m-%d"),
                  "training_providers": int(train["org_code"].nunique()),
                  "evaluation_rows": int(len(test)), "excluded_incomplete_rows": int((~complete).sum()),
                  "unobserved_target_rows": int(len(fold["eval_excluded_df"]))}
        yield train.reset_index(drop=True), test.reset_index(drop=True), record


# ---------------------------------------------------------------- evaluation

def evaluate_configuration(config: dict, folds: list) -> tuple[list[dict], pd.DataFrame]:
    """Fit one configuration on every fold. Preprocessing is fitted inside the pipeline on fold rows only."""
    scores, predictions = [], []
    with threadpool_limits(limits=1):
        for train, test, record in folds:
            wall, cpu = time.perf_counter(), time.process_time()
            pipe = sm.fit_model(config["family"], train, feature_columns=list(CORE), **config["params"])
            fit_wall, fit_cpu = time.perf_counter() - wall, time.process_time() - cpu
            start = time.perf_counter()
            pred = sm.predict_with_model(pipe, test, feature_columns=list(CORE))
            predict_wall = time.perf_counter() - start
            actual = test[TARGET_COLUMN].astype(float).to_numpy()
            error = pred["prediction"].to_numpy() - actual
            scores.append({"config_id": config["config_id"], "family": config["family"],
                           "target_period": record["target_period"], "rows": len(test),
                           "sum_abs_error": float(np.abs(error).sum()), "sum_sq_error": float((error ** 2).sum()),
                           "sum_error": float(error.sum()), "sum_actual": float(np.abs(actual).sum()),
                           "mae": float(np.abs(error).mean()), "clipped_predictions": int(pred["was_clipped"].sum()),
                           "training_rows": record["training_rows"], "fit_seconds": fit_wall,
                           "fit_cpu_seconds": fit_cpu, "predict_seconds": predict_wall})
            predictions.append(pd.DataFrame({"config_id": config["config_id"], "org_code": test["org_code"].to_numpy(),
                                             "target_period": record["target_period"],
                                             "prediction": pred["prediction"].to_numpy()}))
    return scores, pd.concat(predictions, ignore_index=True)


def check_identical_rows(predictions: pd.DataFrame) -> None:
    keys = None
    for config_id, group in predictions.groupby("config_id"):
        current = set(map(tuple, group[["org_code", "target_period"]].to_numpy()))
        if group.duplicated(["org_code", "target_period"]).any():
            raise ValueError(f"Duplicate evaluation rows for {config_id}")
        if keys is None:
            keys = current
        elif current != keys:
            raise ValueError(f"Configuration {config_id} was scored on different rows")


def summarise(scores: pd.DataFrame, configs: list[dict], months) -> pd.DataFrame:
    labels = {pd.Timestamp(m).strftime("%Y-%m-%d") for m in months}
    part = scores.loc[scores["target_period"].isin(labels)]
    if part.groupby("config_id")["target_period"].nunique().ne(len(labels)).any():
        raise ValueError("Some configurations are missing selection folds")
    grouped = part.groupby(["config_id", "family"])
    out = grouped.agg(rows=("rows", "sum"), sum_abs_error=("sum_abs_error", "sum"), sum_sq_error=("sum_sq_error", "sum"),
                      sum_error=("sum_error", "sum"), sum_actual=("sum_actual", "sum"),
                      monthly_mae_sd=("mae", "std"), monthly_mae_min=("mae", "min"), monthly_mae_max=("mae", "max"),
                      folds=("mae", "size"), fit_seconds=("fit_seconds", "sum")).reset_index()
    out["pooled_mae"] = out["sum_abs_error"] / out["rows"]
    out["pooled_rmse"] = np.sqrt(out["sum_sq_error"] / out["rows"])
    out["bias"] = out["sum_error"] / out["rows"]
    out["wape_pct"] = 100 * out["sum_abs_error"] / out["sum_actual"]
    out["standard_error"] = out["monthly_mae_sd"] / np.sqrt(out["folds"])
    meta = pd.DataFrame([{"config_id": c["config_id"], "is_control": c["is_control"],
                          **{f"param_{k}": v for k, v in effective_params(c["family"], c["params"]).items()}}
                         for c in configs])
    out = out.merge(meta, on="config_id", how="left")
    out["rank_in_family"] = out.groupby("family")["pooled_mae"].rank(method="first").astype(int)
    return out.drop(columns=["sum_sq_error", "sum_error", "sum_actual"]).sort_values(["family", "rank_in_family"])


def effective_params(family: str, params: dict) -> dict:
    """Searched parameters as the estimator actually uses them, including scikit-learn defaults."""
    searched = [k for k in SEARCH_SPACE[family] if k != "fixed"]
    model = sm.create_model_pipeline(family, **params).named_steps["model"].get_params()
    return {k: model[k] for k in searched}


def _simplicity_key(family: str, params: dict) -> tuple:
    if family == "ridge":
        return (-params["alpha"],)
    if family == "random_forest":
        depth = np.inf if params["max_depth"] is None else params["max_depth"]
        return (-params["min_samples_leaf"], depth, params["n_estimators"])
    return (params["max_iter"] * params["max_leaf_nodes"], -params["min_samples_leaf"], -params["l2_regularization"])


def select_one_se(summary: pd.DataFrame, configs: list[dict], family: str) -> dict:
    by_id = {c["config_id"]: c for c in configs}
    fam = summary.loc[summary["family"].eq(family)].sort_values(["pooled_mae", "config_id"])
    if fam.empty:
        raise ValueError(f"No results for {family}")
    best = fam.iloc[0]
    threshold = float(best["pooled_mae"] + best["standard_error"])
    eligible = fam.loc[fam["pooled_mae"].le(threshold)]
    ordered = sorted(eligible["config_id"], key=lambda cid: (_simplicity_key(family, by_id[cid]["params"]), cid))
    chosen = ordered[0]
    row = fam.set_index("config_id").loc[chosen]
    control = fam.loc[fam["is_control"]].iloc[0]
    return {"family": family, "selected_config_id": chosen, "selected_params": by_id[chosen]["params"],
            "selected_pooled_mae": float(row["pooled_mae"]), "selected_monthly_mae_sd": float(row["monthly_mae_sd"]),
            "best_config_id": str(best["config_id"]), "best_pooled_mae": float(best["pooled_mae"]),
            "best_standard_error": float(best["standard_error"]), "one_se_threshold": threshold,
            "configurations_within_one_se": int(len(eligible)),
            "control_pooled_mae": float(control["pooled_mae"]), "control_rank": int(control["rank_in_family"]),
            "selected_minus_control_mae": float(row["pooled_mae"] - control["pooled_mae"]),
            "selected_is_control": bool(by_id[chosen]["is_control"]),
            "selected_effective_params": effective_params(family, by_id[chosen]["params"]),
            "boundary_parameters": boundary_parameters(family, effective_params(family, by_id[chosen]["params"]))}


def boundary_parameters(family: str, params: dict) -> list[str]:
    """Parameters whose selected value sits at an edge of the searched range."""
    if family == "ridge":
        return ["alpha"] if params["alpha"] in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]) else []
    space, edges = SEARCH_SPACE[family], []
    for name, values in space.items():
        if name == "fixed" or name not in params:
            continue
        if isinstance(values, list):
            ordered = [v for v in values if v is not None]
            if None in values and params[name] is None:
                edges.append(name)  # None means unlimited depth or all rows: the upper edge
            elif None not in values and len(ordered) > 1 and isinstance(ordered[0], (int, float)) \
                    and params[name] in (min(ordered), max(ordered)):
                edges.append(name)
            elif None in values and params[name] == min(ordered):
                edges.append(name)
        elif "log_uniform" in values:
            lo, hi = values["log_uniform"]
            value = params[name]
            span = np.log(hi) - np.log(lo)
            if value > 0 and (np.log(value) - np.log(lo) < 0.05 * span or np.log(hi) - np.log(value) < 0.05 * span):
                edges.append(name)
    return edges


# ---------------------------------------------------------------- run

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def sensitivity_figures(summary: pd.DataFrame, dest: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest.mkdir(exist_ok=True)
    plots = {"ridge": ["alpha"],
             "random_forest": ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples"],
             "hist_gradient_boosting": ["learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
                                        "l2_regularization", "max_features", "loss"]}
    written = []
    for family, params in plots.items():
        fam = summary.loc[summary["family"].eq(family)]
        fig, axes = plt.subplots(1, len(params), figsize=(3.2 * len(params), 3.2), squeeze=False)
        categorical = {"max_depth", "max_samples", "loss"}
        label = lambda v: "None" if v is None or (isinstance(v, float) and np.isnan(v)) else (
            str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
        for ax, name in zip(axes[0], params):
            x = fam[f"param_{name}"]
            if name in categorical:
                order = sorted({label(v) for v in x}, key=lambda s: (s == "None", float(s) if s.replace(".", "").isdigit() else s))
                x = x.map(label).map({s: i for i, s in enumerate(order)})
                ax.set_xticks(range(len(order)), order)
            ax.scatter(x, fam["pooled_mae"], s=14, alpha=0.7, color="#4C72B0", label="searched")
            ctrl = fam.loc[fam["is_control"]]
            ax.scatter(x.loc[ctrl.index], ctrl["pooled_mae"], s=40, marker="D", color="#C44E52", label="fixed control")
            if name in ("alpha", "learning_rate", "l2_regularization") and (fam[f"param_{name}"] > 0).all():
                ax.set_xscale("log")
            ax.set_xlabel(name)
            ax.set_ylabel("Pooled MAE, Jan to Nov 2024")
            ax.tick_params(labelsize=8)
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"N32 stage A sensitivity: {family}", fontsize=10)
        fig.tight_layout()
        path = dest / f"sensitivity_{family}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path.name)
    return written


def run_stage_a(repo: Path, *, workers: int = 4, dry_run: bool = False) -> Path:
    repo = Path(repo).resolve()
    started = time.perf_counter()
    features, provenance = load_verified_features(repo)
    frame = stage_a_frame(assign_chronological_splits(features))
    months = (STAGE_A_MONTHS[0], STAGE_A_MONTHS[10]) if dry_run else STAGE_A_MONTHS
    folds = list(inner_folds(frame, months))
    configs = [c for fam in FAMILIES for c in sample_configurations(fam)]
    if dry_run:
        configs = [c for fam in FAMILIES for c in sample_configurations(fam)[:2]]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    dest = repo / OUTPUT_PARENT / ("dry_runs" if dry_run else "") / stamp
    dest.mkdir(parents=True, exist_ok=False)
    spec = {"stage": STAGE, "part": "A", "dry_run": dry_run, "families": list(FAMILIES),
            "inner_months": [m.strftime("%Y-%m") for m in STAGE_A_MONTHS],
            "primary_selection_months": [m.strftime("%Y-%m") for m in PRIMARY_MONTHS],
            "secondary_selection_months": [m.strftime("%Y-%m") for m in STAGE_A_MONTHS],
            "features": list(CORE), "eligibility": "evaluation_eligible and complete core features",
            "publication_rule": "training labels with target_period <= T - 2 for target month T",
            "metric": "pooled MAE over all evaluation rows in the selection folds",
            "search_space": SEARCH_SPACE, "ridge_alphas": list(RIDGE_ALPHAS), "budget": BUDGET,
            "sampler_seed": SAMPLER_SEED, "selection_rule": SELECTION_RULE, "simplicity_order": SIMPLICITY_ORDER,
            "controls": {f: control_params(f) for f in FAMILIES}}
    _write_json(dest / "search_space.json", spec)
    spec_sha = _sha(dest / "search_space.json")

    pd.DataFrame([{"config_id": c["config_id"], "family": c["family"], "is_control": c["is_control"],
                   "params": _canonical(c["params"])} for c in configs]).to_csv(dest / "configurations.csv", index=False)
    pd.DataFrame([r for _, _, r in folds]).to_csv(dest / "inner_folds.csv", index=False)

    search_start = time.perf_counter()
    results = Parallel(n_jobs=workers, backend="loky")(delayed(evaluate_configuration)(c, folds) for c in configs)
    search_wall = time.perf_counter() - search_start
    scores = pd.DataFrame([row for rows, _ in results for row in rows])
    predictions = pd.concat([p for _, p in results], ignore_index=True)
    check_identical_rows(predictions)
    scores.to_csv(dest / "inner_fold_scores.csv", index=False)
    predictions.to_csv(dest / "inner_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    fits = len(scores)
    costs = scores.groupby("family").agg(fits=("fit_seconds", "size"), fit_seconds_total=("fit_seconds", "sum"),
                                         fit_seconds_mean=("fit_seconds", "mean"), fit_seconds_max=("fit_seconds", "max"),
                                         fit_cpu_seconds_total=("fit_cpu_seconds", "sum"),
                                         predict_seconds_total=("predict_seconds", "sum")).reset_index()
    costs.to_csv(dest / "compute_costs.csv", index=False)

    metadata = {"stage": STAGE, "part": "A", "dry_run": dry_run, "search_space_sha256": spec_sha,
                "label": "Supervised hyperparameter tuning period (2024 target months). 2023 and 2024 data were "
                         "used earlier as training data (N08, N09) and the unsupervised development fit ran to 2024-09 "
                         "(N10 to N15); no clustering output is used here.",
                "provenance": provenance, "configurations": len(configs), "folds": len(folds), "fits": fits,
                "workers": workers, "cpu_count": os.cpu_count(), "search_wall_seconds": search_wall,
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}

    if dry_run:
        mean_fit = scores.groupby("family")["fit_seconds"].mean()
        full_fits = {f: len(sample_configurations(f)) * len(STAGE_A_MONTHS) for f in FAMILIES}
        projected = {f: full_fits[f] * float(mean_fit[f]) for f in FAMILIES}
        metadata["projection"] = {"basis": "mean fit time of the dry-run configurations; searched configurations vary in cost",
                                  "full_fits": full_fits, "projected_fit_seconds_single_core": projected,
                                  "projected_wall_minutes_with_workers": sum(projected.values()) / workers / 60}
    else:
        primary = summarise(scores, configs, PRIMARY_MONTHS)
        secondary = summarise(scores, configs, STAGE_A_MONTHS)
        primary.to_csv(dest / "config_summary_primary.csv", index=False)
        secondary.to_csv(dest / "config_summary_full_year.csv", index=False)
        selection = {"stage": STAGE, "part": "A", "search_space_sha256": spec_sha, "rule": SELECTION_RULE,
                     "primary": {"label": "Selected on January to November 2024 folds; available on 31 December 2024, the "
                                          "decision date for January 2025. Carried to stage B.",
                                 "folds": [m.strftime("%Y-%m") for m in PRIMARY_MONTHS],
                                 "families": {f: select_one_se(primary, configs, f) for f in FAMILIES}},
                     "secondary": {"label": "Selected on all twelve 2024 folds; not available at the January 2025 decision "
                                            "date. Any stage B assessment would start in February 2025.",
                                   "folds": [m.strftime("%Y-%m") for m in STAGE_A_MONTHS],
                                   "families": {f: select_one_se(secondary, configs, f) for f in FAMILIES}}}
        _write_json(dest / "selection.json", selection)
        metadata["figures"] = sensitivity_figures(primary, dest / "figures")

    metadata["total_wall_seconds"] = time.perf_counter() - started
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    metadata["sha256"] = {p.relative_to(dest).as_posix(): _sha(p) for p in files}
    _write_json(dest / "metadata.json", metadata)
    return dest


def run_stage_c(*_, **__):
    raise NotImplementedError("Stage C (2026 exploratory run) needs separate approval after stages A and B.")


def main() -> None:
    parser = argparse.ArgumentParser(description="N32 publication-aware hyperparameter optimisation")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--stage", choices=["A", "B", "C"], default="A")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "B":
        from src.models.hyperparameter_assessment import run_stage_b
        print(f"Stage B output: {run_stage_b(args.repo, workers=args.workers)}")
        return
    if args.stage == "C":
        run_stage_c()
    dest = run_stage_a(args.repo, workers=args.workers, dry_run=args.dry_run)
    print(f"Stage A output: {dest}")


if __name__ == "__main__":
    main()
