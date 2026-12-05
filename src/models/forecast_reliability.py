"""N19: fixed pre-test residual intervals and retrospective TreeSHAP diagnostics."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import retrospective_evaluation as re
from src.models import hybrid_forecasting as hf, cluster_selection as cs, supervised_models as sm
from src.models.feature_engineering import TARGET_COLUMN

SPEC_PATH = Path("docs/N19_DIAGNOSTIC_SPEC.json")
N18_RUN = "20261129T222530Z_8b61e0b1"
N18_META_SHA = "50fd7b60c0562c58cbe5c4c5b0a15465c87accfd12c364e52da923e83b47a397"
N18_LOCK_SHA = "9efaa4b288249cfa4aa42abd652de51d107179dc9f696d610fb2f73286d410e4"
CAL_START = pd.Timestamp("2025-01-01")
CAL_END = pd.Timestamp("2025-11-01")
LEVELS = (.80,.95)
EXPERIMENTS = ("E01","E02","E03","E05")
SHAP_EXPERIMENTS = ("E02","E03","E05")
KEY = ["org_code","target_period"]
N18_FILES = {"cluster_metrics.csv","cohort.csv","folds.csv","frozen_spec.json","metrics.csv",
             "monthly_metrics.csv","paired_comparisons.csv","predictions.csv"}
REPLAY_ATOL = 1e-6
REPLAY_RTOL = 1e-8


def read_predictions(path):
    p = pd.read_csv(path,dtype={"org_code":str})
    for col in ("origin_period","target_period"):
        p[col] = pd.to_datetime(p[col],errors="raise")
    if (p[KEY].isna().any().any() or p.duplicated(KEY+["experiment","model"]).any()
            or not p.origin_period.dt.is_month_start.all()
            or not p.target_period.eq(p.origin_period+pd.DateOffset(months=2)).all()
            or not np.isfinite(p[[TARGET_COLUMN,"raw_prediction","prediction"]].to_numpy(dtype=float)).all()
            or (p[[TARGET_COLUMN,"prediction"]]<0).any().any()
            or not p.cluster_variable.isin([0,1]).all()):
        raise ValueError("Invalid archived predictions")
    np.testing.assert_allclose(p.prediction,np.maximum(p.raw_prediction,0),rtol=1e-10,atol=1e-8)
    return p


def verify_inputs(repo):
    """Audit pinned N17/N18 evidence without changing any model decision."""
    repo = Path(repo)
    spec_path = repo/SPEC_PATH
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if (spec["schema_version"]!="1.0" or spec["n18_run"]!=N18_RUN
            or spec["n18_metadata_sha256"]!=N18_META_SHA or spec["n18_lock_sha256"]!=N18_LOCK_SHA
            or spec["n17_metadata_sha256"]!=re.N17_META_SHA
            or spec["calibration_start"]!=CAL_START.date().isoformat()
            or spec["calibration_end"]!=CAL_END.date().isoformat()
            or tuple(spec["interval_levels"])!=LEVELS or tuple(spec["interval_experiments"])!=EXPERIMENTS
            or tuple(spec["shap_experiments"])!=SHAP_EXPERIMENTS
            or spec["replay_atol"]!=REPLAY_ATOL or spec["replay_rtol"]!=REPLAY_RTOL):
        raise ValueError("Diagnostic specification differs from fixed protocol")
    lock, provenance = re.verify_n17(repo)
    if provenance["lock_sha256"] != N18_LOCK_SHA:
        raise ValueError("N18 lock fingerprint mismatch")
    root = repo/"outputs/models/retrospective_test"/N18_RUN
    path = root/"retrospective_metadata.json"
    if cs.sha256_file(path)!=N18_META_SHA:
        raise ValueError("N18 metadata fingerprint mismatch")
    meta=json.loads(path.read_text(encoding="utf-8"))
    if (meta["scope"]!=lock["scope"] or meta["test_used"] is not True
            or meta["test_based_reselection"] is not False or set(meta["sha256"])!=N18_FILES
            or meta["provenance"]["lock_sha256"]!=N18_LOCK_SHA
            or meta["provenance"]["n17_metadata_sha256"]!=re.N17_META_SHA
            or meta["model_params"]!=lock["model_params"]):
        raise ValueError("Unexpected N18 evidence contract")
    for name,digest in meta["sha256"].items():
        if cs.sha256_file(root/name)!=digest:
            raise ValueError(f"N18 artefact fingerprint mismatch: {name}")
    if cs.sha256_file(root/"frozen_spec.json")!=N18_LOCK_SHA:
        raise ValueError("Archived frozen specification mismatch")
    val=read_predictions(repo/"outputs/models/hybrid_validation"/re.N17_RUN/"predictions.csv")
    test=read_predictions(root/"predictions.csv")
    cohort=pd.read_csv(root/"cohort.csv",dtype={"org_code":str})
    cohort["target_period"]=pd.to_datetime(cohort.target_period)
    if (not pd.api.types.is_bool_dtype(cohort.scored) or cohort.duplicated(KEY).any()
            or not cohort.target_period.isin(re.MONTHS).all()
            or not test.target_period.isin(re.MONTHS).all()):
        raise ValueError("Invalid N18 cohort")
    expected=set(map(tuple,cohort.loc[cohort.scored,KEY].to_numpy()))
    wanted={(s["experiment"],s["model"]) for s in lock["configurations"]}
    if len(expected)!=1086 or set(map(tuple,test[["experiment","model"]].drop_duplicates().to_numpy()))!=wanted:
        raise ValueError("Unexpected N18 configuration or population")
    for _,g in test.groupby(["experiment","model"]):
        if set(map(tuple,g[KEY].to_numpy()))!=expected:
            raise ValueError("Unmatched N18 population")
    if test.groupby(KEY)[[TARGET_COLUMN,"cluster_variable"]].nunique(dropna=False).ne(1).any().any():
        raise ValueError("N18 outcome or profile mismatch")
    recorded=pd.read_csv(root/"metrics.csv")
    observed=hf.metric_table(test)
    keys=["experiment","model"]
    pd.testing.assert_frame_equal(observed.sort_values(keys).reset_index(drop=True),
        recorded[observed.columns].sort_values(keys).reset_index(drop=True),
        check_dtype=False,rtol=1e-9,atol=1e-8)
    folds=pd.read_csv(root/"folds.csv",parse_dates=["target_period","decision_date","latest_published_period","training_max_target"])
    if (folds.target_period.tolist()!=list(re.MONTHS)
            or not folds.latest_published_period.eq(folds.target_period-pd.DateOffset(months=2)).all()
            or not folds.decision_date.eq(folds.target_period-pd.Timedelta(days=1)).all()
            or folds.training_max_target.gt(folds.latest_published_period).any()):
        raise ValueError("Archived publication cutoff mismatch")
    provenance.update(n18_run=N18_RUN,n18_metadata_sha256=N18_META_SHA,
                      verified_n18_files=len(N18_FILES),diagnostic_spec_sha256=cs.sha256_file(spec_path))
    return val,test,lock,provenance


def calibrate(validation,lock):
    """Calibration is a function of 2025 data only, not the retrospective errors.

    Use one fixed pool available before the first 2026 forecast decision.
    December 2025 is excluded because it was not yet published then.
    """
    if (validation.empty or not validation.target_period.dt.year.eq(2025).all()
            or validation.duplicated(KEY+["experiment","model"]).any()):
        raise ValueError("Calibration requires unique 2025 validation predictions only")
    pool=validation.loc[validation.target_period.between(CAL_START,CAL_END)].copy()
    if CAL_END>re.MONTHS[0]-pd.DateOffset(months=2):
        raise ValueError("Unpublished calibration labels")
    rows=[]
    reference_keys=None
    for s in lock["configurations"]:
        g=pool.loc[pool.experiment.eq(s["experiment"]) & pool.model.eq(s["model"])]
        keys=set(map(tuple,g[KEY].to_numpy()))
        if not len(g) or (reference_keys is not None and keys!=reference_keys):
            raise ValueError("Unmatched calibration populations")
        reference_keys=keys
        if set(g.target_period)!=set(pd.date_range(CAL_START,CAL_END,freq="MS")):
            raise ValueError("Incomplete calibration window")
        errors=np.sort(np.abs(g[TARGET_COLUMN].to_numpy(dtype=float)-g.prediction.to_numpy(dtype=float)))
        if not np.isfinite(errors).all():
            raise ValueError("Invalid calibration residual")
        for level in LEVELS:
            rank=math.ceil((len(errors)+1)*level)
            if rank>len(errors):
                raise ValueError("Insufficient calibration sample for requested level")
            rows.append({"experiment":s["experiment"],"model":s["model"],"level":level,
                         "calibration_rows":len(errors),"calibration_providers":g.org_code.nunique(),
                         "calibration_start":CAL_START,"calibration_end":CAL_END,
                         "order_statistic_rank":rank,"half_width":float(errors[rank-1])})
    return pd.DataFrame(rows)


def prediction_intervals(test,calibration):
    """Generate fixed-width count intervals before evaluating retrospective coverage."""
    if not test.target_period.isin(re.MONTHS).all():
        raise ValueError("Only frozen retrospective months allowed")
    # Do not consult actual outcomes when computing bounds.
    bounds=test.drop(columns=[TARGET_COLUMN]).merge(calibration,on=["experiment","model"],how="left",validate="many_to_many")
    if (bounds.half_width.isna().any() or len(bounds)!=len(test)*len(LEVELS)
            or bounds.duplicated(KEY+["experiment","model","level"]).any()
            or not np.isfinite(bounds.half_width).all() or bounds.half_width.lt(0).any()):
        raise ValueError("Missing or duplicated interval calibration")
    bounds["lower"]=np.maximum(0,bounds.prediction-bounds.half_width)
    bounds["upper"]=bounds.prediction+bounds.half_width
    actual=test[KEY+[TARGET_COLUMN]].drop_duplicates()
    bounds=bounds.merge(actual,on=KEY,validate="many_to_one")
    bounds["width"]=bounds.upper-bounds.lower
    bounds["covered"]=bounds[TARGET_COLUMN].between(bounds.lower,bounds.upper)
    bounds["below"]=bounds[TARGET_COLUMN]<bounds.lower
    bounds["above"]=bounds[TARGET_COLUMN]>bounds.upper
    alpha=1-bounds.level
    bounds["interval_score"]=bounds.width+2/alpha*(np.maximum(bounds.lower-bounds[TARGET_COLUMN],0)
                                                    +np.maximum(bounds[TARGET_COLUMN]-bounds.upper,0))
    bounds["abs_error"]=(bounds.prediction-bounds[TARGET_COLUMN]).abs()
    bounds["signed_error"]=bounds.prediction-bounds[TARGET_COLUMN]
    return bounds


def reliability(intervals,breakdown=()):
    rows=[]
    cols=["experiment","model","level",*breakdown]
    for keys,g in intervals.groupby(cols,sort=True,dropna=False):
        rows.append({**dict(zip(cols,keys)),"rows":len(g),"providers":g.org_code.nunique(),
                     "coverage":float(g.covered.mean()),"coverage_minus_nominal":float(g.covered.mean()-g.level.iloc[0]),
                     "mean_width":float(g.width.mean()),"mean_interval_score":float(g.interval_score.mean()),
                     "below_share":float(g.below.mean()),"above_share":float(g.above.mean()),
                     "mae":float(g.abs_error.mean()),"bias":float(g.signed_error.mean())})
    return pd.DataFrame(rows)


def explain_fold(pipe,test,features,archived):
    """Exact TreeSHAP for HGB raw count outputs, with replay and additivity checks."""
    import shap
    x=sm.prepare_feature_matrix(test,feature_columns=features)
    raw=np.asarray(pipe.predict(x),dtype=float)
    expected=archived.raw_prediction.to_numpy(dtype=float)
    if not np.allclose(raw,expected,rtol=REPLAY_RTOL,atol=REPLAY_ATOL):
        raise ValueError("Archived prediction replay failed; restore original modelling environment")
    explainer=shap.TreeExplainer(pipe.named_steps["model"],feature_perturbation="tree_path_dependent",model_output="raw")
    values=np.asarray(explainer.shap_values(x,check_additivity=False),dtype=float)
    base=np.asarray(explainer.expected_value,dtype=float).reshape(-1)
    if values.shape!=(len(x),len(features)) or base.size!=1 or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError("Unexpected SHAP shape or nonfinite attribution")
    reconstructed=base[0]+values.sum(axis=1)
    np.testing.assert_allclose(reconstructed,raw,rtol=1e-7,atol=1e-5,
                               err_msg="SHAP additivity failed")
    return x,values,float(base[0]),raw,reconstructed


def run_explanations(repo,archived,lock):
    """Rebuild exact N18 fits; export every scored row, not cherry-picked cases."""
    df,verified_lock,provenance=re.prepare_test(repo)
    if verified_lock!=lock:
        raise ValueError("N18 lock changed")
    output,audits=[],[]
    for train,test,record in re.monthly_folds(df):
        month=record["target_period"]
        for s in lock["configurations"]:
            if s["experiment"] not in SHAP_EXPERIMENTS:
                continue
            expected=archived.loc[archived.target_period.eq(month)&archived.experiment.eq(s["experiment"])&archived.model.eq(s["model"])]
            aligned=test.merge(expected[KEY+["raw_prediction",TARGET_COLUMN,"cluster_variable"]],
                               on=KEY,validate="one_to_one",suffixes=("","_archived"))
            if len(aligned)!=len(expected) or len(aligned)!=len(test):
                raise ValueError("SHAP cohort differs from N18")
            if (not aligned[TARGET_COLUMN].eq(aligned[TARGET_COLUMN+"_archived"]).all()
                    or not aligned.cluster_variable.eq(aligned.cluster_variable_archived).all()):
                raise ValueError("SHAP actuals or frozen assignments differ")
            with threadpool_limits(limits=1):
                pipe=sm.fit_model(s["model"],train,feature_columns=s["features"],**lock["model_params"])
                x,values,base,raw,reconstructed=explain_fold(pipe,aligned,s["features"],aligned)
            key=aligned[KEY+["origin_period","cluster_variable"]].copy()
            key["experiment"]=s["experiment"]
            key["model"]=s["model"]
            key["raw_prediction"]=raw
            key["prediction"]=np.maximum(raw,0)
            key["base_value"]=base
            key["shap_sum"]=values.sum(axis=1)
            key["additivity_error"]=reconstructed-raw
            for i,feature in enumerate(s["features"]):
                output.append(key.assign(feature=feature,feature_value=x[feature].to_numpy(),shap_value=values[:,i]))
            audits.append({"target_period":month,"experiment":s["experiment"],"model":s["model"],
                           "rows":len(aligned),"training_rows":len(train),
                           "max_replay_error":float(np.max(np.abs(raw-aligned.raw_prediction.to_numpy()))),
                           "max_additivity_error":float(np.max(np.abs(reconstructed-raw)))})
        print(f"{month:%Y-%m}: SHAP replay verified")
    return pd.concat(output,ignore_index=True),pd.DataFrame(audits),provenance


def shap_summary(values,breakdown=()):
    cols=["experiment","model","feature",*breakdown]
    return (values.assign(abs_shap=values.shap_value.abs()).groupby(cols,sort=True)
            .agg(rows=("shap_value","size"),providers=("org_code","nunique"),
                 mean_abs_shap=("abs_shap","mean"),mean_signed_shap=("shap_value","mean"))
            .reset_index())


def export_results(repo,tables,provenance):
    from importlib.metadata import version
    dest=Path(repo)/"outputs/models/reliability"/(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    for name,table in tables.items():
        table.to_csv(dest/f"{name}.csv",index=False)
    (dest/"diagnostic_spec.json").write_bytes((Path(repo)/SPEC_PATH).read_bytes())
    meta={"schema_version":"1.0","scope":"fixed_2025_calibration_2026_retrospective_diagnostics",
          "calibration_uses_test_errors":False,"test_based_reselection":False,
          "provenance":provenance,"environment":{**sm.get_environment_versions(),"shap":version("shap")},
          "module_sha256":cs.sha256_file(__file__),"sha256":{p.name:cs.sha256_file(p) for p in sorted(dest.iterdir())}}
    (dest/"reliability_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return dest
