"""N20: evidence-backed, human-led A&E decision-support engine.

Retrospective archive and unlabelled frozen-snapshot forecasts are separate.
No live feeds, staffing prescriptions, clinical alerts or test-based tuning.
"""
from __future__ import annotations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.cohort_selection import load_accepted_m06
from src.data import unsupervised_features as u
from src.models import forecast_reliability as fr, retrospective_evaluation as re
from src.models import hybrid_forecasting as hf, cluster_selection as cs, cluster_transitions as ct
from src.models import supervised_models as sm, baselines as b
from src.models.evaluation_splits import load_verified_features, assign_chronological_splits, get_expanding_window_split
from src.models.feature_engineering import TARGET_COLUMN

N19_RUN = "20261129T224835Z_d6e32cfb"
N19_META_SHA = "db0291535e48a365c987237c69655ff0b3d9bebc7ddb0f938ff7a5d54d603d42"
N19_SPEC_SHA = "cc696be9daeadbd81deccf56dc6acadea1712e32018bb99bb28e88b9cb05e98c"
N19_FILES = {"calibration.csv","cluster_reliability.csv","diagnostic_spec.json",
             "envelope_reliability.csv","monthly_reliability.csv","prediction_intervals.csv",
             "reliability.csv","shap_cluster_importance.csv","shap_importance.csv",
             "shap_replay_audit.csv","shap_values.csv"}
DEFAULT_EXPERIMENT = "E02"
EXPERIMENTS = ("E01","E02","E03","E05")
SNAPSHOT_TARGETS = pd.date_range("2026-10-01","2026-11-01",freq="MS")
KEY = ["org_code","target_period"]
LABELS = {0:"Relatively stable demand",1:"Higher demand variability"}
LIMITATIONS = [
    "Research prototype using a frozen, potentially revised NHS reporting snapshot; not a live forecast service.",
    "E02 is a prototype default chosen after retrospective comparison, not an independently validated replacement for E05.",
    "Nominal prediction interval coverage is not guaranteed; pooled residuals are dependent and reuse model-development data.",
    "Distance-envelope evidence is exploratory and descriptive, not a calibrated risk probability or clinical alert.",
    "SHAP explains model output rather than causal effects; correlated features may redistribute attribution.",
    "No staffing, capacity, patient-level or treatment recommendation is generated."
]


def date_string(value):
    return pd.Timestamp(value).date().isoformat()


def month_start(value):
    month = pd.Timestamp(value)
    if pd.isna(month) or month != month.to_period("M").to_timestamp():
        raise ValueError("Target must be a month-start date")
    return month


def assert_table(actual, expected, keys):
    """Compare independently reconstructed tabular evidence, allowing CSV rounding."""
    pd.testing.assert_frame_equal(actual.sort_values(keys).reset_index(drop=True),
        expected[actual.columns].sort_values(keys).reset_index(drop=True),
        check_dtype=False,rtol=1e-8,atol=1e-7)


def verify_evidence(repo):
    """Read the exact N19 release; verify hashes and recalculate key diagnostics."""
    repo=Path(repo)
    val,test,lock,provenance=fr.verify_inputs(repo)
    root=repo/"outputs/models/reliability"/N19_RUN
    path=root/"reliability_metadata.json"
    if cs.sha256_file(path)!=N19_META_SHA:
        raise ValueError("N19 metadata fingerprint mismatch")
    meta=json.loads(path.read_text(encoding="utf-8"))
    if (meta["scope"]!="fixed_2025_calibration_2026_retrospective_diagnostics"
            or meta["calibration_uses_test_errors"] is not False
            or meta["test_based_reselection"] is not False
            or set(meta["sha256"])!=N19_FILES
            or meta["provenance"]["n18_metadata_sha256"]!=fr.N18_META_SHA
            or meta["provenance"]["lock_sha256"]!=fr.N18_LOCK_SHA
            or meta["provenance"]["diagnostic_spec_sha256"]!=N19_SPEC_SHA
            or meta["sha256"]["diagnostic_spec.json"]!=N19_SPEC_SHA
            or cs.sha256_file(repo/fr.SPEC_PATH)!=N19_SPEC_SHA):
        raise ValueError("Unexpected N19 evidence contract")
    for name,digest in meta["sha256"].items():
        if cs.sha256_file(root/name)!=digest:
            raise ValueError(f"N19 artefact fingerprint mismatch: {name}")
    cal=fr.calibrate(val,lock)
    stored_cal=pd.read_csv(root/"calibration.csv",parse_dates=["calibration_start","calibration_end"])
    assert_table(cal,stored_cal,["experiment","model","level"])
    intervals=fr.prediction_intervals(test,cal)
    archived=pd.read_csv(root/"prediction_intervals.csv",dtype={"org_code":str},
                         parse_dates=["origin_period","target_period","calibration_start","calibration_end"])
    assert_table(intervals,archived,KEY+["experiment","model","level"])
    for name,breakdown in (("reliability",()),("monthly_reliability",("target_period",)),
                           ("cluster_reliability",("cluster_variable",)),
                           ("envelope_reliability",("cluster_outside_envelope",))):
        stored=pd.read_csv(root/(name+".csv"),parse_dates=["target_period"] if name=="monthly_reliability" else None)
        assert_table(fr.reliability(intervals,breakdown),stored,["experiment","model","level",*breakdown])
    values=pd.read_csv(root/"shap_values.csv",dtype={"org_code":str},parse_dates=["origin_period","target_period"])
    audit=pd.read_csv(root/"shap_replay_audit.csv",parse_dates=["target_period"])
    validate_explanations(values,test,lock,audit)
    for name,breakdown in (("shap_importance",()),("shap_cluster_importance",("cluster_variable",))):
        assert_table(fr.shap_summary(values,breakdown),pd.read_csv(root/(name+".csv")),
                     ["experiment","model","feature",*breakdown])
    selected=ct.verify_selection(repo)
    model=selected["decision"]["model"]
    provenance.update(n19_run=N19_RUN,n19_metadata_sha256=N19_META_SHA,
                      n19_verified_files=len(N19_FILES),n15_model_sha256=ct.N15_MODEL_SHA)
    return {"lock":lock,"cluster_model":model,"calibration":cal,"test":test,"validation":val,
            "intervals":intervals,"shap_values":values,
            "envelope":fr.reliability(intervals,("cluster_outside_envelope",)),
            "overall":fr.reliability(intervals),"provenance":provenance}


def validate_explanations(values,test,lock,audit):
    specs={s["experiment"]:s for s in lock["configurations"] if s["experiment"] in fr.SHAP_EXPERIMENTS}
    keys=KEY+["experiment","model"]
    if (values.duplicated(keys+["feature"]).any() or set(values.experiment)!=set(specs)
            or not np.isfinite(values[["raw_prediction","prediction","base_value","shap_value","feature_value","shap_sum","additivity_error"]].to_numpy(dtype=float)).all()):
        raise ValueError("Invalid archived SHAP contributions")
    for exp,s in specs.items():
        group=values[values.experiment.eq(exp)]
        if not group.model.eq(s["model"]).all():
            raise ValueError("Unexpected SHAP estimator")
        expected=test.loc[test.experiment.eq(exp)]
        if set(map(tuple,group[KEY].drop_duplicates().to_numpy()))!=set(map(tuple,expected[KEY].to_numpy())):
            raise ValueError("SHAP keys differ from forecast keys")
        for _,g in group.groupby(KEY):
            if set(g.feature)!=set(s["features"]):
                raise ValueError("Incomplete SHAP features")
            for col in ("base_value","raw_prediction","prediction","origin_period","cluster_variable","shap_sum","additivity_error"):
                if g[col].nunique(dropna=False)!=1:
                    raise ValueError("Inconsistent SHAP row metadata")
        first=group.drop_duplicates(KEY).merge(expected,on=KEY,suffixes=("","_archive"),validate="one_to_one")
        np.testing.assert_allclose(first.raw_prediction,first.raw_prediction_archive,atol=fr.REPLAY_ATOL,rtol=fr.REPLAY_RTOL)
        np.testing.assert_allclose(first.prediction,first.prediction_archive,atol=fr.REPLAY_ATOL,rtol=fr.REPLAY_RTOL)
        if not first.origin_period.eq(first.origin_period_archive).all() or not first.cluster_variable.eq(first.cluster_variable_archive).all():
            raise ValueError("SHAP origin or cluster mismatch")
        sums=group.groupby(KEY).agg(base=("base_value","first"),raw=("raw_prediction","first"),
                                    shap=("shap_value","sum"),stored=("shap_sum","first"))
        np.testing.assert_allclose(sums.shap,sums.stored,atol=1e-5,rtol=1e-7)
        np.testing.assert_allclose(sums.base+sums.shap,sums.raw,atol=1e-5,rtol=1e-7)
    if (audit.duplicated(["target_period","experiment"]).any() or len(audit)!=27
            or set(map(tuple,audit[["target_period","experiment"]].to_numpy()))!={(m,e) for m in re.MONTHS for e in fr.SHAP_EXPERIMENTS}
            or not np.isfinite(audit[["max_replay_error","max_additivity_error"]].to_numpy(dtype=float)).all()
            or (audit[["max_replay_error","max_additivity_error"]]<0).any().any()):
        raise ValueError("Invalid archived SHAP replay audit")
    counts=test.loc[test.experiment.isin(fr.SHAP_EXPERIMENTS)].groupby(["target_period","experiment"]).size()
    actual=audit.set_index(["target_period","experiment"]).rows.reindex(counts.index)
    if not actual.eq(counts).all():
        raise ValueError("SHAP replay counts differ from test cohort")


def interval_bounds(prediction,calibration,experiment,model):
    p=float(prediction)
    if not np.isfinite(p) or p<0:
        raise ValueError("Invalid attendance prediction")
    rows=calibration.loc[calibration.experiment.eq(experiment)&calibration.model.eq(model)].sort_values("level")
    if tuple(rows.level)!=fr.LEVELS or not np.isfinite(rows.half_width).all() or rows.half_width.lt(0).any() or not rows.half_width.is_monotonic_increasing:
        raise ValueError("Invalid frozen calibration")
    return [{"nominal_level":float(r.level),"lower":max(0.,p-float(r.half_width)),
             "upper":p+float(r.half_width),"half_width":float(r.half_width),
             "calibration_rows":int(r.calibration_rows),"calibration_end":date_string(r.calibration_end)}
             for r in rows.itertuples(index=False)]


def profile_context(row,model):
    cluster=int(row["cluster_variable"])
    distance=float(row["cluster_distance"])
    margin=float(row["cluster_margin"])
    if cluster not in LABELS or not np.isfinite([distance,margin]).all() or min(distance,margin)<0:
        raise ValueError("Invalid frozen profile")
    limit=float(model["distance_p95"][cluster])
    outside=bool(row["cluster_outside_envelope"])
    if (distance>limit)!=outside and not np.isclose(distance,limit,rtol=0,atol=1e-12):
        raise ValueError("Envelope indicator disagrees with frozen threshold")
    return {"cluster_id":cluster,"label":LABELS[cluster],"centroid_distance":distance,
            "centroid_margin":margin,"development_distance_p95":limit,"outside_development_envelope":outside}


def reliability_context(profile,envelope,experiment,model):
    rows=envelope.loc[envelope.experiment.eq(experiment)&envelope.model.eq(model)&
                      envelope.cluster_outside_envelope.eq(int(profile["outside_development_envelope"]))].sort_values("level")
    historical=[{"nominal_level":float(r.level),"empirical_coverage":float(r.coverage),
                 "mae":float(r.mae),"rows":int(r.rows),"provider_codes":int(r.providers)}
                for r in rows.itertuples(index=False)]
    if profile["outside_development_envelope"]:
        code="outside_historical_envelope"
        message=("Outside the frozen development distance envelope. Review the forecast and source context. "
                 "Retrospective group errors and coverage are descriptive, not an individual risk estimate.")
    else:
        code="inside_historical_envelope"
        message=("Within the frozen development distance envelope. This does not guarantee forecast accuracy.")
    return {"code":code,"message":message,"historical_group":historical,
            "evidence_period":"2026-01 to 2026-09","diagnostic_only":True}


def explanation_payload(raw,prediction,base,feature_names,feature_values,shap_values):
    raw,prediction,base=float(raw),float(prediction),float(base)
    vals=np.asarray(shap_values,dtype=float)
    feature_values=np.asarray(feature_values,dtype=float)
    if (len(feature_names)!=len(set(feature_names)) or vals.shape!=(len(feature_names),)
            or feature_values.shape!=vals.shape or not np.isfinite(vals).all()
            or not np.isfinite(feature_values).all() or not np.isfinite([raw,prediction,base]).all()):
        raise ValueError("Invalid SHAP explanation")
    np.testing.assert_allclose(base+vals.sum(),raw,atol=1e-5,rtol=1e-7)
    np.testing.assert_allclose(max(0.,raw),prediction,atol=1e-6,rtol=1e-8)
    ordered=sorted(zip(feature_names,feature_values,vals),key=lambda x:(-abs(x[2]),x[0]))
    return {"method":"TreeSHAP tree_path_dependent raw output","base_value":base,
            "raw_prediction":raw,"clipped_prediction":prediction,"clipping_adjustment":prediction-raw,
            "contributions":[{"feature":name,"feature_value":float(value),"shap_value":float(shap)}
                             for name,value,shap in ordered]}


def explain_snapshot(pipe,x,features):
    import shap
    explainer=shap.TreeExplainer(pipe.named_steps["model"],feature_perturbation="tree_path_dependent",model_output="raw")
    values=np.asarray(explainer.shap_values(x,check_additivity=False),dtype=float)
    base=np.asarray(explainer.expected_value,dtype=float).reshape(-1)
    raw=np.asarray(pipe.predict(x),dtype=float)
    if values.shape!=(len(x),len(features)) or base.size!=1 or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError("Invalid snapshot SHAP output")
    np.testing.assert_allclose(base[0]+values.sum(axis=1),raw,atol=1e-5,rtol=1e-7)
    return raw,values,float(base[0])


class DecisionSupportEngine:
    """Verified evidence adapter plus publication-aware frozen-snapshot inference."""

    def __init__(self,repo):
        self.repo=Path(repo).resolve()
        self.evidence=verify_evidence(self.repo)
        self.lock=self.evidence["lock"]
        self.specs={s["experiment"]:s for s in self.lock["configurations"]}
        self._snapshot_cache={}
        self._snapshot_input=None

    def available_cases(self,mode="retrospective"):
        if mode=="retrospective":
            return self.evidence["test"][KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
        if mode=="snapshot":
            return self._prepare_snapshot()[KEY+["common_complete"]].loc[lambda d:d.target_period.isin(SNAPSHOT_TARGETS)].sort_values(KEY).reset_index(drop=True)
        raise ValueError("Unknown mode")

    def previous_assignment(self,org_code,target):
        """Frozen-model cluster at the adjacent earlier origin (target - 3 months), or (None, None).

        Uses only hash-verified archives: N18 rows for February-September 2026 targets and, for
        January 2026, the N17 December-2025 validation row (origin October 2025), assigned by the
        same frozen N15 model and published before the 31 December 2025 decision date.
        """
        target=month_start(target)
        previous=target-pd.DateOffset(months=1)
        for source in ("test","validation"):
            p=self.evidence.get(source)
            if p is None:
                continue
            rows=p.loc[p.org_code.eq(str(org_code))&p.target_period.eq(previous)]
            if rows.empty:
                continue
            if (not rows.origin_period.eq(previous-pd.DateOffset(months=2)).all()
                    or rows.cluster_variable.nunique()!=1 or not rows.cluster_variable.isin([0,1]).all()):
                raise ValueError("Inconsistent archived previous assignment")
            return int(rows.cluster_variable.iloc[0]),source
        return None,None

    def _base_record(self,row,experiment,mode,explanation):
        spec=self.specs[experiment]
        profile=profile_context(row,self.evidence["cluster_model"])
        target=month_start(row["target_period"])
        origin=month_start(row["origin_period"])
        if target!=origin+pd.DateOffset(months=2):
            raise ValueError("Forecast origin mismatch")
        return {"schema_version":"1.0","status":"available","mode":mode,"org_code":str(row["org_code"]),
                "target_period":date_string(target),"origin_period":date_string(origin),
                "decision_date":date_string(target-pd.Timedelta(days=1)),
                "experiment":experiment,"model":spec["model"],"prediction":float(row["prediction"]),
                "prediction_intervals":interval_bounds(row["prediction"],self.evidence["calibration"],experiment,spec["model"]),
                "operational_profile":profile,"reliability_context":reliability_context(profile,self.evidence["envelope"],experiment,spec["model"]),
                "explanation":explanation,"limitations":list(LIMITATIONS),
                "provenance":{"n15_model_sha256":ct.N15_MODEL_SHA,"n18_lock_sha256":fr.N18_LOCK_SHA,
                              "n19_run":N19_RUN,"n19_metadata_sha256":N19_META_SHA,"m06_sha256":hf.M06_SHA}}

    def _unavailable(self,org_code,target,experiment,mode,reason):
        return {"schema_version":"1.0","status":"unavailable","mode":mode,"org_code":str(org_code),
                "target_period":date_string(target),"experiment":experiment,"reason":reason,
                "prediction":None,"limitations":list(LIMITATIONS)}

    def get_retrospective(self,org_code,target,experiment=DEFAULT_EXPERIMENT,include_observed=False):
        """Archived research demonstration. Observed outcome is opt-in, never an input."""
        target=month_start(target)
        if experiment not in self.specs or target not in re.MONTHS:
            raise ValueError("Unsupported archived configuration or target")
        p=self.evidence["test"]
        p=p.loc[p.org_code.eq(str(org_code))&p.target_period.eq(target)&p.experiment.eq(experiment)]
        if p.empty:
            return self._unavailable(org_code,target,experiment,"retrospective","No scored provider-month in the matched retrospective population.")
        if len(p)!=1:
            raise ValueError("Ambiguous archived prediction")
        row=p.iloc[0]
        explanation={"method":"latest published attendance T-2","formula":"prediction = attendance at origin"} if experiment=="E01" else None
        if experiment!="E01":
            s=self.evidence["shap_values"]
            s=s.loc[s.org_code.eq(str(org_code))&s.target_period.eq(target)&s.experiment.eq(experiment)]
            if s.empty:
                raise ValueError("Missing archived SHAP explanation")
            explanation=explanation_payload(row.raw_prediction,row.prediction,s.base_value.iloc[0],
                                            s.feature.tolist(),s.feature_value.to_numpy(),s.shap_value.to_numpy())
        result=self._base_record(row,experiment,"retrospective",explanation)
        if include_observed:
            actual=float(row[TARGET_COLUMN])
            result["retrospective_outcome"]={"observed":actual,"signed_error":float(row.prediction-actual),
                   "absolute_error":float(abs(row.prediction-actual)),
                   "interval_coverage":[{"nominal_level":i["nominal_level"],"covered":i["lower"]<=actual<=i["upper"]}
                                        for i in result["prediction_intervals"]]}
        return result

    def _prepare_snapshot(self):
        if self._snapshot_input is not None:
            return self._snapshot_input
        features,source=load_verified_features(self.repo)
        panel,manifest=load_accepted_m06(self.repo)
        if (source["m06_csv_sha256"]!=hf.M06_SHA or source["feature_csv_sha256"]!=hf.FEATURE_SHA
                or manifest["dataset"]["sha256"]!=hf.M06_SHA):
            raise ValueError("Frozen snapshot input mismatch")
        # Historical profiles are computed per origin using trailing histories only.
        cutoff=SNAPSHOT_TARGETS[-1]-pd.DateOffset(months=2)
        raw=u.build_operational_profiles(panel.loc[pd.to_datetime(panel.period).le(cutoff)].copy(),cutoff=cutoff)
        profiles=hf.frozen_profiles(raw,self.evidence["cluster_model"])
        selected=ct.verify_selection(self.repo)
        if hf.reconcile_validation_profiles(profiles,selected)!=1454:
            raise ValueError("Historical profile reconciliation failed")
        df=features.loc[features.target_period.le(SNAPSHOT_TARGETS[-1])].copy()
        df["org_code"]=df.org_code.astype(str)
        df=assign_chronological_splits(df).merge(profiles,on=hf.KEY,how="left",validate="one_to_one")
        df["common_complete"]=np.isfinite(df[self.lock["common_complete_columns"]].to_numpy(dtype=float,na_value=np.nan)).all(axis=1)
        future=df.loc[df.target_period.isin(SNAPSHOT_TARGETS)]
        if future.empty or not future.split.eq("future_unlabelled").all() or future.target_observed.any() or future[TARGET_COLUMN].notna().any():
            raise ValueError("Snapshot forecast targets must be unlabelled")
        self._snapshot_input=df
        return df

    def _forecast_month(self,target,experiment):
        cache_key=(target,experiment)
        if cache_key in self._snapshot_cache:
            return self._snapshot_cache[cache_key]
        df=self._prepare_snapshot()
        train,forecast,cutoff=snapshot_fold(df,target)
        spec=self.specs[experiment]
        if forecast.empty:
            self._snapshot_cache[cache_key]={}
            return {}
        explanations=[]
        if experiment=="E01":
            raw=b.predict_latest_published(forecast).to_numpy(dtype=float)
            explanations=[{"method":"latest published attendance T-2","formula":"prediction = attendance at origin"} for _ in raw]
        else:
            with threadpool_limits(limits=1):
                pipe=sm.fit_model(spec["model"],train,feature_columns=spec["features"],**self.lock["model_params"])
                x=sm.prepare_feature_matrix(forecast,feature_columns=spec["features"])
                raw,shap_values,base=explain_snapshot(pipe,x,spec["features"])
            for i,r in enumerate(raw):
                explanations.append(explanation_payload(r,max(0.,r),base,spec["features"],x.iloc[i].to_numpy(),shap_values[i]))
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite snapshot prediction")
        records={}
        for i,(_,row) in enumerate(forecast.iterrows()):
            row=row.copy()
            row["prediction"]=max(0.,float(raw[i]))
            result=self._base_record(row,experiment,"snapshot",explanations[i])
            profile=result["operational_profile"]
            profile.update(previous_state_known=bool(row["previous_state_known"]),
                           changed_from_previous=bool(row["cluster_changed"]) if row["previous_state_known"] else None,
                           elapsed_observed_state_months=int(row["elapsed_state_months"]))
            result["training_context"]={"latest_permitted_label":date_string(cutoff),
                                        "training_max_target":date_string(train.target_period.max()),
                                        "training_rows":len(train),"target_observed_in_snapshot":False}
            records[str(row.org_code)]=result
        self._snapshot_cache[cache_key]=records
        return records

    def get_snapshot_forecast(self,org_code,target,experiment=DEFAULT_EXPERIMENT):
        """Forecast an unlabelled target in the frozen source, not a live future service."""
        target=month_start(target)
        if target not in SNAPSHOT_TARGETS or experiment not in self.specs:
            raise ValueError("Unsupported snapshot target or configuration")
        records=self._forecast_month(target,experiment)
        return records.get(str(org_code)) or self._unavailable(org_code,target,experiment,"snapshot",
                  "Provider origin absent or incomplete under the frozen matched-cohort rule.")


def snapshot_fold(df,target):
    target=month_start(target)
    if target not in SNAPSHOT_TARGETS:
        raise ValueError("Unsupported snapshot target")
    fold=get_expanding_window_split(df,target)
    cutoff=target-pd.DateOffset(months=2)
    if fold["partition"]!="future_unlabelled" or fold["latest_published_period"]!=cutoff:
        raise ValueError("Unexpected snapshot partition")
    train=fold["train_df"].loc[lambda d:d.common_complete].copy()
    # Do not require evaluation eligibility for unlabelled inference.
    forecast=fold["eval_all_df"].loc[lambda d:d.common_complete].copy()
    if (train.empty or train.target_period.gt(cutoff).any() or train[TARGET_COLUMN].isna().any()
            or not forecast.origin_period.eq(cutoff).all()
            or forecast.target_observed.any() or forecast[TARGET_COLUMN].notna().any()
            or forecast.evaluation_eligible.any()):
        raise ValueError("Snapshot publication or target-label violation")
    return train,forecast,cutoff
