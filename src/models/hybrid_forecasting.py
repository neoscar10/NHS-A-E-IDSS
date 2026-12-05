"""N17: paired publication-aware hybrid forecasting ablations (2025 validation)."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.cohort_selection import load_accepted_m06
from src.data import unsupervised_features as u
from src.models import baselines as b, supervised_models as sm
from src.models import cluster_evaluation as ce, cluster_transitions as ct, cluster_selection as cs
from src.models.evaluation_splits import load_verified_features, assign_chronological_splits, get_expanding_window_split
from src.models.feature_engineering import TARGET_COLUMN

KEY = ["org_code", "origin_period"]
RAW = tuple(cs.FEATURES)
CORE = tuple(sm.get_core_feature_columns())
MEMBERSHIP = ("cluster_variable",)
GEOMETRY = ("cluster_distance", "cluster_margin", "cluster_outside_envelope")
TEMPORAL = ("previous_state_known", "cluster_changed", "elapsed_state_months")
FEATURE_SETS = {"E02": CORE, "E03": CORE + RAW, "E04": CORE + RAW + MEMBERSHIP,
                "E05": CORE + RAW + MEMBERSHIP + GEOMETRY,
                "E06": CORE + RAW + MEMBERSHIP + GEOMETRY + TEMPORAL}
BASELINES = {"latest_published": b.predict_latest_published, "seasonal_naive": b.predict_seasonal_naive}
MONTHS = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
FEATURE_SHA = "adfd18831c2d6e4151f9739fa387f0496f8438b3cbe0cbadba3314d7fe626d14"
M06_SHA = "16500cdcd05cb1cd4cac4e8b6b973c5586770696c2cf115f5157b9051a146aef"


def causal_temporal_features(assigned):
    """Only current and earlier assigned origins; gaps reset elapsed residence.

    previous_state_known distinguishes unknown preceding state from no change.
    elapsed_state_months is observed to date, never completed spell length.
    """
    p = assigned.copy()
    p["origin_period"] = pd.to_datetime(p.origin_period, errors="raise")
    if (p.empty or p[KEY].isna().any().any() or p.duplicated(KEY).any()
            or not p.origin_period.dt.is_month_start.all() or not p.cluster_variable.isin([0, 1]).all()):
        raise ValueError("Invalid assigned origin keys or states")
    p = p.sort_values(KEY).reset_index(drop=True)
    elapsed, known, changed = [], [], []
    previous = None
    duration = 0
    for row in p.itertuples(index=False):
        adjacent = bool(previous is not None and row.org_code == previous.org_code
                        and row.origin_period == previous.origin_period + pd.DateOffset(months=1))
        moved = bool(adjacent and row.cluster_variable != previous.cluster_variable)
        duration = duration + 1 if adjacent and not moved else 1
        known.append(int(adjacent))
        changed.append(int(moved))
        elapsed.append(duration)
        previous = row
    p["previous_state_known"] = known
    p["cluster_changed"] = changed
    p["elapsed_state_months"] = elapsed
    return p


def frozen_profiles(raw, model):
    """Reuse exact N11 transform and N14 assignment; never fit a new cluster model."""
    cfg = model["preprocessing"]
    keys, x, mask = ce.frozen_transform(raw, cfg)
    labels, distance, margin = ce.assign(x, np.asarray(model["centres"], dtype=float))
    result = keys.copy()
    result["org_code"] = result.org_code.astype(str)
    result[list(RAW)] = raw.loc[mask, list(RAW)].to_numpy()
    result["cluster_variable"] = labels
    result["cluster_distance"] = distance
    result["cluster_margin"] = margin
    result["cluster_outside_envelope"] = (distance > np.asarray(model["distance_p95"])[labels]).astype(int)
    return causal_temporal_features(result)


def reconcile_validation_profiles(profiles, verified):
    """Confirm newly computed 2025 features reproduce the audited N14 assignments."""
    saved, _ = ct.load_assignments(verified)
    saved["origin_period"] = pd.to_datetime(saved.origin_period)
    p = profiles.loc[profiles.origin_period.between("2024-11-01", "2025-10-01")]
    join = p.merge(saved, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not join._merge.eq("both").all():
        raise ValueError("Rebuilt profile keys disagree with N14")
    np.testing.assert_array_equal(join.cluster_variable, join.cluster)
    np.testing.assert_allclose(join.cluster_distance, join.distance, atol=1e-9, rtol=1e-8)
    np.testing.assert_allclose(join.cluster_margin, join.margin, atol=1e-9, rtol=1e-8)
    np.testing.assert_array_equal(join.cluster_outside_envelope.astype(bool), join.outside_development_p95)
    return len(join)


def prepare_validation(repo):
    """Verify frozen inputs and restrict computation to target-year 2025 or earlier.

    Reading full historical files for integrity does not authorise 2026 analysis.
    """
    verified = ct.verify_selection(repo)
    features, provenance = load_verified_features(Path(repo))
    if provenance["m06_csv_sha256"] != M06_SHA or provenance["feature_csv_sha256"] != FEATURE_SHA:
        raise ValueError("Forecast feature or M06 fingerprint mismatch")
    panel, manifest = load_accepted_m06(Path(repo))
    if manifest["dataset"]["sha256"] != M06_SHA:
        raise ValueError("M06 fingerprint mismatch")
    history = panel.loc[pd.to_datetime(panel.period).le("2025-10-01")].copy()
    raw = u.build_operational_profiles(history, cutoff=pd.Timestamp("2025-10-01"))
    model = verified["decision"]["model"]
    if pd.Timestamp(model["preprocessing"]["fit_end"]) > MONTHS[0] - pd.DateOffset(months=2):
        raise ValueError("Frozen clustering fit exceeds first forecast cutoff")
    profiles = frozen_profiles(raw, model)
    matched = reconcile_validation_profiles(profiles, verified)
    df = features.loc[features.target_period.le(MONTHS[-1])].copy()
    df["org_code"] = df.org_code.astype(str)
    df = assign_chronological_splits(df)
    df = df.merge(profiles, on=KEY, how="left", validate="one_to_one")
    # No labels, IDs, future outcomes, or completed spells in any predictor.
    cols = list(FEATURE_SETS["E06"])
    df["common_complete"] = np.isfinite(df[cols].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    if df.target_period.gt(MONTHS[-1]).any():
        raise ValueError("Unexpected test target")
    return df, {"forecast_provenance": provenance, "n15_run": ct.N15_RUN,
                "n15_metadata_sha256": ct.N15_META_SHA, "n15_model_sha256": ct.N15_MODEL_SHA,
                "matched_n14_validation_assignments": matched,
                "cluster_fit_end": model["preprocessing"]["fit_end"]}


def monthly_folds(df, months=MONTHS):
    """Same complete training/evaluation keys for every ablation and baseline."""
    if df.target_period.gt(MONTHS[-1]).any():
        raise ValueError("2026 scoring is not permitted in this validation module")
    for month in months:
        month = pd.Timestamp(month)
        if month not in MONTHS:
            raise ValueError("Only target-year 2025 months are permitted")
        fold = get_expanding_window_split(df, month)
        all_train = fold["train_df"]
        all_eval = fold["eval_evaluable_df"]
        train = all_train.loc[all_train.common_complete].copy()
        test = all_eval.loc[all_eval.common_complete].copy()
        if train.empty or test.empty:
            raise ValueError(f"Empty common cohort for {month.date()}")
        if train.target_period.gt(fold["latest_published_period"]).any():
            raise ValueError("Unpublished training labels")
        if not test.origin_period.eq(fold["latest_published_period"]).all():
            raise ValueError("Forecast origin mismatch")
        record = {"target_period": month, "decision_date": fold["decision_date"],
                  "latest_published_period": fold["latest_published_period"],
                  "eligible_training_rows": len(all_train), "common_training_rows": len(train),
                  "evaluable_rows": len(all_eval), "common_evaluation_rows": len(test),
                  "excluded_incomplete_rows": len(all_eval)-len(test),
                  "unobserved_target_rows": len(fold["eval_excluded_df"]),
                  "training_max_target": train.target_period.max()}
        yield train, test, record


def run_validation(df, months=MONTHS, models=sm.MODEL_NAMES):
    """Use existing fixed N09 estimators, no tuning, identical cohort per fold."""
    rows, folds, ledger = [], [], []
    for train, test, record in monthly_folds(df, months):
        folds.append(record)
        month = record["target_period"]
        population = df.loc[df.target_period.eq(month), ["org_code", "origin_period", "target_period",
                            "evaluation_eligible", "common_complete"]].copy()
        population["scored"] = population.evaluation_eligible & population.common_complete
        ledger.append(population)
        key = test[["org_code", "origin_period", "target_period", TARGET_COLUMN, "cluster_variable"]].copy()
        key["cluster_variable"] = key.cluster_variable.astype(int)
        def append(experiment, model, raw, clipped):
            raw = np.asarray(raw, dtype=float)
            clipped = np.asarray(clipped, dtype=float)
            if not np.isfinite(raw).all() or not np.isfinite(clipped).all():
                raise ValueError("Nonfinite prediction")
            rows.append(key.assign(experiment=experiment, model=model,
                                   raw_prediction=raw, prediction=clipped))
        for name, fn in BASELINES.items():
            pred = fn(test).to_numpy()
            append("E01", name, pred, pred)
        with threadpool_limits(limits=1):
            for experiment, columns in FEATURE_SETS.items():
                for name in models:
                    pipe = sm.fit_model(name, train, feature_columns=list(columns))
                    pred = sm.predict_with_model(pipe, test, feature_columns=list(columns))
                    append(experiment, name, pred.raw_prediction, pred.prediction)
        print(f"{month:%Y-%m}: {len(train)} training / {len(test)} scored rows")
    predictions = pd.concat(rows, ignore_index=True)
    cohort = pd.concat(ledger, ignore_index=True)
    expected = set(map(tuple, cohort.loc[cohort.scored, ["org_code","target_period"]].to_numpy()))
    for _, p in predictions.groupby(["experiment","model"]):
        if p.duplicated(["org_code","target_period"]).any() or set(map(tuple,p[["org_code","target_period"]].to_numpy())) != expected:
            raise ValueError("Unpaired evaluation rows")
    return predictions, pd.DataFrame(folds), cohort


def metric_table(predictions, breakdown=()):
    group_cols = ["experiment", "model", *breakdown]
    rows = []
    for keys, group in predictions.groupby(group_cols, sort=True):
        actual = group[TARGET_COLUMN].to_numpy(dtype=float)
        pred = group.prediction.to_numpy(dtype=float)
        rows.append({**dict(zip(group_cols, keys)), "rows": len(group),
                     "providers": group.org_code.nunique(), **b.compute_regression_metrics(actual,pred),
                     "mean_error": float(np.mean(pred-actual)),
                     "clipped_predictions": int(group.raw_prediction.lt(0).sum())})
    return pd.DataFrame(rows)


def paired_ablations(predictions):
    """Within-family paired errors; positive improvement means lower MAE."""
    result = []
    pairs = (("E02","E03"),("E03","E04"),("E04","E05"),("E05","E06"),("E03","E05"),("E03","E06"))
    key = ["org_code","target_period"]
    for model in predictions.loc[predictions.experiment.ne("E01"),"model"].unique():
        for earlier,later in pairs:
            x = predictions.loc[predictions.model.eq(model)&predictions.experiment.eq(earlier)]
            y = predictions.loc[predictions.model.eq(model)&predictions.experiment.eq(later)]
            merged = x.merge(y,on=key,validate="one_to_one",suffixes=("_old","_new"))
            if len(merged)!=len(x) or len(merged)!=len(y) or not len(merged):
                raise ValueError("Unpaired ablation rows")
            if not merged[f"{TARGET_COLUMN}_old"].eq(merged[f"{TARGET_COLUMN}_new"]).all():
                raise ValueError("Actual labels differ between experiments")
            truth = merged[f"{TARGET_COLUMN}_old"].astype(float)
            diff = (merged.prediction_old-truth).abs() - (merged.prediction_new-truth).abs()
            by_month = diff.groupby(merged.target_period).mean()
            by_provider = diff.groupby(merged.org_code).mean()
            result.append({"model":model,"reference":earlier,"candidate":later,"rows":len(merged),
                           "mae_improvement":float(diff.mean()),
                           "months_improved":int(by_month.gt(0).sum()),"months":len(by_month),
                           "providers_improved":int(by_provider.gt(0).sum()),"providers":len(by_provider)})
    return pd.DataFrame(result)


def validation_decision(metrics):
    """Candidate lock proposal, MAE primary; no 2026 outcomes involved."""
    def best(ids):
        subset = metrics[metrics.experiment.isin(ids)].sort_values(["mae","rmse","experiment","model"])
        if subset.empty:
            raise ValueError("Missing experiment group")
        r = subset.iloc[0]
        return {"experiment":str(r.experiment),"model":str(r.model),"validation_mae":float(r.mae)}
    baseline = best(["E01"])
    core = best(["E02"])
    raw = best(["E03"])
    hybrid = best(["E04","E05","E06"])
    overall = best(list(FEATURE_SETS)+["E01"])
    return {"status":"validation_review_pending","primary_metric":"mae",
            "tie_break":["rmse","experiment","model"],"best_baseline":baseline,
            "best_core":core,"best_raw_control":raw,"best_hybrid":hybrid,
            "best_overall":overall,"hybrid_beats_best_raw_control":hybrid["validation_mae"]<raw["validation_mae"],
            "hybrid_beats_best_baseline":hybrid["validation_mae"]<baseline["validation_mae"],
            "test_used":False,"test_policy":"Freeze approved specification before separate 2026 retrospective evaluation."}


def export_validation(repo, tables, decision, provenance):
    dest = Path(repo)/"outputs/models/hybrid_validation"/(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        frame.to_csv(dest/f"{name}.csv",index=False)
    (dest/"validation_decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    meta = {"schema_version":"1.0","scope":"target_year_2025_validation_only","test_used":False,
            "provenance":provenance,"feature_sets":{k:list(v) for k,v in FEATURE_SETS.items()},
            "model_params":sm.DEFAULT_MODEL_PARAMS,"environment":sm.get_environment_versions(),
            "module_sha256":cs.sha256_file(__file__),
            "sha256":{p.name:cs.sha256_file(p) for p in sorted(dest.iterdir())}}
    (dest/"hybrid_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return dest
