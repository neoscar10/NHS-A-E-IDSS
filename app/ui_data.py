"""Read-only adapters for the verified N20 engine; no model fitting in UI code."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.models import decision_support as ds
from src.models import hybrid_forecasting as hf, forecast_reliability as fr

EXPERIMENT_LABELS = {"E01":"Latest published attendance (E01)", "E02":"Core Gradient Boosting (E02)",
                     "E03":"Raw-feature Gradient Boosting (E03)", "E05":"Hybrid Gradient Boosting + clustering (E05)"}
MODE_LABELS = {"retrospective":"Retrospective · Jan–Sep 2026",
               "snapshot":"Unlabelled snapshot · Oct–Nov 2026"}
PROFILE_LABELS = {0:"Relatively stable", 1:"Higher variability"}
FEATURE_LABELS = {
    "type1_origin":"Latest published attendance", "type1_origin_lag_1":"Origin lag 1 month",
    "type1_origin_lag_2":"Origin lag 2 months", "type1_origin_lag_3":"Origin lag 3 months",
    "type1_origin_lag_12":"Origin lag 12 months", "type1_target_lag_12":"Same target month last year",
    "type1_origin_roll_mean_3":"3-month rolling mean", "type1_origin_roll_mean_6":"6-month rolling mean",
    "type1_origin_roll_mean_12":"12-month rolling mean", "target_month":"Target month",
    "target_days_in_month":"Days in target month", "target_month_sin":"Seasonality (sine)",
    "target_month_cos":"Seasonality (cosine)", "mean_daily_attendance_12m":"Mean daily attendance (12m)",
    "attendance_cv_12m":"Attendance variability (CV)", "recent_demand_ratio":"Recent demand ratio",
    "admission_rate_12m":"Admission rate (12m)", "cluster_variable":"Cluster membership",
    "cluster_distance":"Centroid distance", "cluster_margin":"Centroid margin",
    "cluster_outside_envelope":"Outside development envelope"
}
TARGET = ds.TARGET_COLUMN


def load_engine(repo):
    return ds.DecisionSupportEngine(Path(repo))


def safe_number(value, decimals=0):
    return "Not available" if value is None or not np.isfinite(value) else f"{value:,.{decimals}f}"


def get_record(engine, mode, provider, target, experiment, include_observed=False):
    if mode == "retrospective":
        return engine.get_retrospective(provider, target, experiment, include_observed=include_observed)
    if mode == "snapshot":
        if include_observed:
            raise ValueError("Observed outcomes are not available in snapshot mode")
        return engine.get_snapshot_forecast(provider, target, experiment)
    raise ValueError("Unknown forecast mode")


def case_options(engine, mode, target):
    cases=engine.available_cases(mode).copy()
    cases=cases.loc[pd.to_datetime(cases.target_period).eq(pd.Timestamp(target))]
    if mode=="snapshot":
        cases=cases.loc[cases.common_complete]
    return sorted(cases.org_code.astype(str).unique().tolist())


def available_months(engine,mode):
    cases=engine.available_cases(mode)
    return sorted(pd.to_datetime(cases.target_period).dt.strftime("%Y-%m-%d").unique().tolist())


def metrics(engine,breakdown=()):
    return hf.metric_table(engine.evidence["test"],breakdown)


def reliability(engine,breakdown=()):
    return fr.reliability(engine.evidence["intervals"],breakdown)


def feature_importance(engine,breakdown=()):
    return fr.shap_summary(engine.evidence["shap_values"],breakdown)


def trajectory(engine,provider):
    """Retrospective scored rows only. Never impute unscored months or bridge gaps."""
    p=engine.evidence["test"]
    subset=p.loc[p.experiment.eq("E02") & p.org_code.eq(provider),
                 ["target_period","cluster_variable","cluster_distance","cluster_margin","cluster_outside_envelope"]].copy()
    months=pd.DataFrame({"target_period":pd.date_range("2026-01-01","2026-09-01",freq="MS")})
    joined=months.merge(subset,on="target_period",how="left",validate="one_to_one")
    joined["profile"]=joined.cluster_variable.map(PROFILE_LABELS).fillna("Not scored")
    joined["month_label"]=joined.target_period.dt.strftime("%b")
    known=joined.cluster_variable.notna() & joined.cluster_variable.shift().notna()
    joined["transition"]=pd.Series(pd.NA,index=joined.index,dtype="boolean")
    joined.loc[known,"transition"]=joined.loc[known,"cluster_variable"].ne(joined.cluster_variable.shift().loc[known])
    return joined


def provider_intervals(engine,provider,experiment,include_observed=False):
    df=engine.evidence["intervals"]
    columns=["target_period","level","lower","upper","prediction"]
    if include_observed:
        columns.append(TARGET)
    return df.loc[df.org_code.eq(provider)&df.experiment.eq(experiment),columns].copy()


def json_record(record):
    return json.dumps(record,indent=2,allow_nan=False)


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")
