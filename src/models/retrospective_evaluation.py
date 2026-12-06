"""N18: locked 2026 retrospective comparison of four N17-selected configurations."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.cohort_selection import load_accepted_m06
from src.data import unsupervised_features as u
from src.models import hybrid_forecasting as hf, cluster_selection as cs, cluster_transitions as ct
from src.models import supervised_models as sm, baselines as b
from src.models.evaluation_splits import load_verified_features, assign_chronological_splits, get_expanding_window_split
from src.models.feature_engineering import TARGET_COLUMN

LOCK_PATH = Path("docs/N18_FROZEN_SPEC.json")
N17_RUN = "20261129T215757Z_d1d81aec"
N17_META_SHA = "591b82f96245cb2d82c8a1b196cda4a6db14880fa6bb956dfdd60740cc472742"
N17_DECISION_SHA = "8630eb805e6afff0a9bebfe61ecac4d910c4ceb571e588fdc6336fce1b04cfdc"
N17_FILES = {"cluster_metrics.csv", "cohort.csv", "folds.csv", "metrics.csv",
             "monthly_metrics.csv", "paired_ablations.csv", "predictions.csv", "validation_decision.json"}
MONTHS = pd.date_range("2026-01-01", "2026-09-01", freq="MS")
KEY = ["org_code", "target_period"]
EXPECTED = (("statistical_benchmark","E01","latest_published"),
            ("supervised_benchmark","E02","hist_gradient_boosting"),
            ("raw_feature_control","E03","hist_gradient_boosting"),
            ("selected_hybrid","E05","hist_gradient_boosting"))
DECISION_KEYS = ("best_baseline","best_core","best_raw_control","best_hybrid")


def validate_lock(lock):
    """Reject changes to the approved feature/estimator contract and scope."""
    if (lock["schema_version"] != "1.0" or lock["scope"] != "retrospective_target_year_2026_january_to_september"
            or lock["source_n17_run"] != N17_RUN or lock["source_n17_metadata_sha256"] != N17_META_SHA
            or lock["source_n17_decision_sha256"] != N17_DECISION_SHA
            or lock["n15_run"] != ct.N15_RUN or lock["n15_model_sha256"] != ct.N15_MODEL_SHA
            or lock["m06_sha256"] != hf.M06_SHA or lock["feature_csv_sha256"] != hf.FEATURE_SHA
            or lock["target_start"] != "2026-01-01" or lock["target_end"] != "2026-09-01"
            or lock["horizon_months"] != 2 or lock["primary_metric"] != "mae"
            or lock["clip_nonnegative"] is not True
            or lock["model_params"] != sm.DEFAULT_MODEL_PARAMS["hist_gradient_boosting"]
            or lock["model_params"]["early_stopping"] is not False
            or lock["common_complete_columns"] != list(hf.FEATURE_SETS["E06"])):
        raise ValueError("Frozen protocol mismatch")
    specs = lock["configurations"]
    if tuple((s["role"],s["experiment"],s["model"]) for s in specs) != EXPECTED:
        raise ValueError("Frozen model inventory mismatch")
    for s in specs:
        expected = ["type1_origin"] if s["experiment"] == "E01" else list(hf.FEATURE_SETS[s["experiment"]])
        if s["features"] != expected or not np.isfinite(s["validation_mae"]):
            raise ValueError("Frozen predictor or validation metric mismatch")
    return lock


def verify_n17(repo):
    """Verify the original validation run before any test-period preparation."""
    repo = Path(repo)
    lock_path = repo / LOCK_PATH
    lock = validate_lock(json.loads(lock_path.read_text(encoding="utf-8")))
    root = repo / "outputs/models/hybrid_validation" / N17_RUN
    meta_path = root / "hybrid_metadata.json"
    if cs.sha256_file(meta_path) != N17_META_SHA:
        raise ValueError("N17 metadata fingerprint mismatch")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (meta["scope"] != "target_year_2025_validation_only" or meta["test_used"] is not False
            or set(meta["sha256"]) != N17_FILES
            or meta["sha256"]["validation_decision.json"] != N17_DECISION_SHA
            or meta["model_params"]["hist_gradient_boosting"] != lock["model_params"]
            or meta["feature_sets"] != {k:list(v) for k,v in hf.FEATURE_SETS.items()}
            or meta["provenance"]["n15_run"] != ct.N15_RUN
            or meta["provenance"]["n15_model_sha256"] != ct.N15_MODEL_SHA
            or meta["provenance"]["forecast_provenance"]["m06_csv_sha256"] != hf.M06_SHA
            or meta["provenance"]["forecast_provenance"]["feature_csv_sha256"] != hf.FEATURE_SHA):
        raise ValueError("Unexpected N17 provenance")
    for name,digest in meta["sha256"].items():
        if cs.sha256_file(root/name) != digest:
            raise ValueError(f"N17 artefact fingerprint mismatch: {name}")
    decision = json.loads((root/"validation_decision.json").read_text(encoding="utf-8"))
    if decision["test_used"] is not False or decision["primary_metric"] != "mae":
        raise ValueError("Unexpected validation decision")
    predictions = pd.read_csv(root/"predictions.csv",dtype={"org_code":str})
    predictions["target_period"] = pd.to_datetime(predictions.target_period)
    cohort = pd.read_csv(root/"cohort.csv",dtype={"org_code":str})
    cohort["target_period"] = pd.to_datetime(cohort.target_period)
    if (not pd.api.types.is_bool_dtype(cohort.scored) or cohort.duplicated(KEY).any()
            or not cohort.target_period.dt.year.eq(2025).all()):
        raise ValueError("Invalid validation cohort")
    expected = set(map(tuple,cohort.loc[cohort.scored,KEY].to_numpy()))
    actual_configs = {(e,m) for e,m in predictions[["experiment","model"]].drop_duplicates().itertuples(index=False,name=None)}
    expected_configs = {("E01",m) for m in hf.BASELINES} | {(e,m) for e in hf.FEATURE_SETS for m in sm.MODEL_NAMES}
    if actual_configs != expected_configs or len(expected) != 1452:
        raise ValueError("Unexpected N17 experiment inventory")
    for _,g in predictions.groupby(["experiment","model"]):
        if g.duplicated(KEY).any() or set(map(tuple,g[KEY].to_numpy())) != expected:
            raise ValueError("N17 evaluation keys differ")
    if predictions.groupby(KEY)[TARGET_COLUMN].nunique(dropna=False).ne(1).any():
        raise ValueError("N17 actual labels disagree")
    recomputed = hf.metric_table(predictions)
    recorded = pd.read_csv(root/"metrics.csv")
    order = ["experiment","model"]
    pd.testing.assert_frame_equal(recomputed.sort_values(order).reset_index(drop=True),
                                  recorded[recomputed.columns].sort_values(order).reset_index(drop=True),
                                  check_dtype=False,rtol=1e-9,atol=1e-8)
    reviewed = hf.validation_decision(recomputed)
    for spec,key in zip(lock["configurations"],DECISION_KEYS):
        for actual in (decision[key],reviewed[key]):
            if (actual["experiment"] != spec["experiment"] or actual["model"] != spec["model"]
                    or not np.isclose(actual["validation_mae"],spec["validation_mae"],rtol=1e-10,atol=1e-8)):
                raise ValueError("Locked configuration differs from N17 decision")
    return lock, {"n17_run":N17_RUN,"n17_metadata_sha256":N17_META_SHA,
                  "lock_sha256":cs.sha256_file(lock_path),"verified_n17_files":len(N17_FILES)}


def prepare_test(repo):
    """Rebuild causal history through July 2026 only after validation lock passes."""
    lock, provenance = verify_n17(repo)
    verified = ct.verify_selection(repo)
    features, source = load_verified_features(Path(repo))
    if source["m06_csv_sha256"] != hf.M06_SHA or source["feature_csv_sha256"] != hf.FEATURE_SHA:
        raise ValueError("Accepted forecast input fingerprint mismatch")
    panel, manifest = load_accepted_m06(Path(repo))
    if manifest["dataset"]["sha256"] != hf.M06_SHA:
        raise ValueError("M06 fingerprint mismatch")
    cutoff = MONTHS[-1]-pd.DateOffset(months=2)
    history = panel.loc[pd.to_datetime(panel.period).le(cutoff)].copy()
    raw = u.build_operational_profiles(history,cutoff=cutoff)
    model = verified["decision"]["model"]
    if pd.Timestamp(model["preprocessing"]["fit_end"]) > pd.Timestamp("2024-09-01"):
        raise ValueError("Frozen clustering fitted beyond development scope")
    profiles = hf.frozen_profiles(raw,model)
    matched = hf.reconcile_validation_profiles(profiles,verified)
    df = features.loc[features.target_period.le(MONTHS[-1])].copy()
    df["org_code"] = df.org_code.astype(str)
    df = assign_chronological_splits(df).merge(profiles,on=hf.KEY,how="left",validate="one_to_one")
    df["common_complete"] = np.isfinite(df[lock["common_complete_columns"]].to_numpy(dtype=float,na_value=np.nan)).all(axis=1)
    if df.target_period.gt(MONTHS[-1]).any() or df.origin_period.gt(cutoff).any():
        raise ValueError("Data outside frozen evaluation scope")
    provenance.update(forecast_provenance=source,n15_run=ct.N15_RUN,n15_model_sha256=ct.N15_MODEL_SHA,
                      matched_n14_validation_assignments=matched,cluster_fit_end=model["preprocessing"]["fit_end"],
                      latest_profile_origin=cutoff.date().isoformat())
    return df,lock,provenance


def monthly_folds(df, months=MONTHS):
    """Matched train and score populations with publication-aware label cutoffs."""
    if df.target_period.gt(MONTHS[-1]).any():
        raise ValueError("Target beyond September 2026")
    for month in months:
        month = pd.Timestamp(month)
        if month not in MONTHS:
            raise ValueError("Only January–September 2026 test months are allowed")
        fold = get_expanding_window_split(df,month)
        if fold["partition"] != "test":
            raise ValueError("Wrong chronological partition")
        all_train, all_eval = fold["train_df"], fold["eval_evaluable_df"]
        train = all_train.loc[all_train.common_complete].copy()
        test = all_eval.loc[all_eval.common_complete].copy()
        cutoff = fold["latest_published_period"]
        if train.empty or test.empty:
            raise ValueError("Empty matched cohort")
        if train.target_period.gt(cutoff).any() or not test.origin_period.eq(cutoff).all():
            raise ValueError("Publication cutoff violation")
        if not test.target_period.eq(month).all() or train[TARGET_COLUMN].isna().any() or test[TARGET_COLUMN].isna().any():
            raise ValueError("Missing or misaligned target")
        yield train,test,{"target_period":month,"decision_date":fold["decision_date"],
            "latest_published_period":cutoff,"training_max_target":train.target_period.max(),
            "eligible_training_rows":len(all_train),"common_training_rows":len(train),
            "evaluable_rows":len(all_eval),"common_evaluation_rows":len(test),
            "excluded_incomplete_rows":len(all_eval)-len(test),
            "unobserved_target_rows":len(fold["eval_excluded_df"])}


def run_test(df,lock,months=MONTHS):
    """Refit only supervised parameters per fold; never select from test errors."""
    validate_lock(lock)
    rows,folds,ledgers = [],[],[]
    for train,test,record in monthly_folds(df,months):
        folds.append(record)
        month = record["target_period"]
        pop = df.loc[df.target_period.eq(month),["org_code","origin_period","target_period","evaluation_eligible","common_complete"]].copy()
        pop["scored"] = pop.evaluation_eligible & pop.common_complete
        ledgers.append(pop)
        key = test[["org_code","origin_period","target_period",TARGET_COLUMN,"cluster_variable",
                    "cluster_distance","cluster_margin","cluster_outside_envelope"]].copy()
        key["cluster_variable"] = key.cluster_variable.astype(int)
        for spec in lock["configurations"]:
            with threadpool_limits(limits=1):
                if spec["experiment"] == "E01":
                    raw = pred = b.predict_latest_published(test).to_numpy()
                else:
                    # Exact frozen parameters, no test-derived overrides.
                    pipe = sm.fit_model(spec["model"],train,feature_columns=spec["features"],**lock["model_params"])
                    values = sm.predict_with_model(pipe,test,feature_columns=spec["features"],clip_non_negative=True)
                    raw,pred = values.raw_prediction.to_numpy(),values.prediction.to_numpy()
            if not np.isfinite(raw).all() or not np.isfinite(pred).all() or (pred<0).any():
                raise ValueError("Invalid test prediction")
            rows.append(key.assign(role=spec["role"],experiment=spec["experiment"],model=spec["model"],
                                   raw_prediction=raw,prediction=pred))
        print(f"{month:%Y-%m}: {len(train)} training / {len(test)} scored rows")
    predictions = pd.concat(rows,ignore_index=True)
    cohort = pd.concat(ledgers,ignore_index=True)
    expected = set(map(tuple,cohort.loc[cohort.scored,KEY].to_numpy()))
    if set(predictions.role) != {s["role"] for s in lock["configurations"]}:
        raise ValueError("Missing locked configuration")
    for _,g in predictions.groupby("role"):
        if g.duplicated(KEY).any() or set(map(tuple,g[KEY].to_numpy())) != expected:
            raise ValueError("Unpaired test evaluation keys")
    for col in (TARGET_COLUMN,"cluster_variable","origin_period"):
        if predictions.groupby(KEY)[col].nunique(dropna=False).ne(1).any():
            raise ValueError("Inconsistent outcomes or cluster assignments")
    return predictions,pd.DataFrame(folds),cohort


def paired_comparisons(predictions):
    """Report predeclared E05 comparisons, including cluster breakdown, not reselection."""
    hybrid = predictions.loc[predictions.experiment.eq("E05")]
    rows = []
    for reference in ("E01","E02","E03"):
        old = predictions.loc[predictions.experiment.eq(reference)]
        paired = old.merge(hybrid,on=KEY,suffixes=("_ref","_hybrid"),validate="one_to_one")
        if len(paired)!=len(old) or len(paired)!=len(hybrid) or not len(paired):
            raise ValueError("Unpaired test contrasts")
        if not paired[f"{TARGET_COLUMN}_ref"].eq(paired[f"{TARGET_COLUMN}_hybrid"]).all() or not paired.cluster_variable_ref.eq(paired.cluster_variable_hybrid).all():
            raise ValueError("Inconsistent paired actuals or clusters")
        paired["abs_ref"] = (paired.prediction_ref-paired[f"{TARGET_COLUMN}_ref"]).abs()
        paired["abs_hybrid"] = (paired.prediction_hybrid-paired[f"{TARGET_COLUMN}_ref"]).abs()
        paired["improvement"] = paired.abs_ref-paired.abs_hybrid
        groups = [("overall",paired)] + [(f"cluster_{int(c)}",g) for c,g in paired.groupby("cluster_variable_ref")]
        for label,g in groups:
            ref_mae = float(g.abs_ref.mean())
            improvement = float(g.improvement.mean())
            per_month = g.groupby("target_period").improvement.mean()
            per_provider = g.groupby("org_code").improvement.mean()
            rows.append({"reference":reference,"candidate":"E05","group":label,"rows":len(g),
                         "providers":g.org_code.nunique(),"reference_mae":ref_mae,
                         "hybrid_mae":float(g.abs_hybrid.mean()),"mae_improvement":improvement,
                         "relative_mae_improvement_pct":100*improvement/ref_mae if ref_mae else np.nan,
                         "months_improved":int(per_month.gt(0).sum()),"months":len(per_month),
                         "providers_improved":int(per_provider.gt(0).sum()),"providers_compared":len(per_provider)})
    return pd.DataFrame(rows)


def summary_tables(predictions,folds,cohort,lock):
    metrics=hf.metric_table(predictions)
    val=pd.DataFrame([{"experiment":s["experiment"],"model":s["model"],"role":s["role"],
                       "validation_mae":s["validation_mae"]} for s in lock["configurations"]])
    metrics=val.merge(metrics,on=["experiment","model"],validate="one_to_one")
    metrics["test_minus_validation_mae"]=metrics.mae-metrics.validation_mae
    clusters=hf.metric_table(predictions,("cluster_variable",))
    monthly=hf.metric_table(predictions,("target_period",))
    paired=paired_comparisons(predictions)
    return {"predictions":predictions,"folds":folds,"cohort":cohort,"metrics":metrics,
            "monthly_metrics":monthly,"cluster_metrics":clusters,"paired_comparisons":paired}


def export_results(repo,tables,lock,provenance):
    dest=Path(repo)/"outputs/models/retrospective_test"/(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        frame.to_csv(dest/f"{name}.csv",index=False)
    # Preserve exact locked specification, not a new test-derived decision.
    (dest/"frozen_spec.json").write_bytes((Path(repo)/LOCK_PATH).read_bytes())
    meta={"schema_version":"1.0","scope":lock["scope"],"test_used":True,
          "test_based_reselection":False,"provenance":provenance,
          "model_params":lock["model_params"],"environment":sm.get_environment_versions(),
          "module_sha256":cs.sha256_file(__file__),
          "sha256":{p.name:cs.sha256_file(p) for p in sorted(dest.iterdir())}}
    (dest/"retrospective_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return dest
