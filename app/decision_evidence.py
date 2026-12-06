"""Read-only N31 evidence and N30 scenario adapters."""
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
from app import neural_evidence as ev
from src.models import expected_utility as eu, decision_probability as dp

TABLES={"probability_predictions","probability_metrics","reliability_bins","monthly_metrics","hypothetical_policy_metrics"}
KEYS=["ratio","model","org_code","target_period"]

def runs(repo):
    return [p.parent.name for p in sorted((Path(repo)/"outputs/models/decision_probability").glob("*/metadata.json"),reverse=True)]

def linked_forecasts(repo,run):
    b=ev.load_reliability(repo,run)
    m=b["metadata"]
    v=ev.load_forecasts(repo,"N27",m["validation_run"],"validation")
    t=ev.load_forecasts(repo,"N27",m["test_run"],"test")
    if v["metadata_sha256"]!=m["validation_metadata_sha256"] or t["metadata_sha256"]!=m["test_metadata_sha256"]:
        raise ValueError("Linked forecast metadata mismatch")
    return b,v,t

def compare_frames(recorded,expected,keys):
    if set(recorded.columns)!=set(expected.columns):raise ValueError("Unexpected evidence columns")
    a=recorded.sort_values(keys).reset_index(drop=True)
    b=expected.sort_values(keys).reset_index(drop=True)
    if len(a)!=len(b) or a.duplicated(keys).any() or b.duplicated(keys).any():raise ValueError("Unexpected evidence keys")
    for col in b:
        if pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col].to_numpy(float),b[col].to_numpy(float),atol=1e-7,rtol=1e-10,equal_nan=True):raise ValueError(f"Evidence calculation mismatch: {col}")
        elif not a[col].astype(str).eq(b[col].astype(str)).all():raise ValueError(f"Evidence label mismatch: {col}")

def validate_settings(m):
    """Require the exact N31 writer contract; report the mismatched field."""
    expected={"stage":"N31","seed":42,"calibration_end":"2025-11-01",
              "calibration_rows_per_model":1331,"test_rows_per_model_threshold":1086,
              "primary_ratio":1.0,"threshold_ratios":list(dp.RATIOS),"utilities":asdict(dp.U),
              "threshold_definition":"ratio * max(E01c, 1); strict exceedance",
              "tie_accounting":"routine; ties remain visible"}
    for key,value in expected.items():
        if m.get(key)!=value:
            raise ValueError(f"Unexpected N31 setting: {key}; expected {value!r}, found {m.get(key)!r}")

def load_probability(repo,run):
    if not run or Path(run).name!=run or run in (".","..") or "/" in run or "\\" in run:raise ValueError("Invalid run identifier")
    root=Path(repo)/"outputs/models/decision_probability"/run
    m=json.loads((root/"metadata.json").read_text(encoding="utf-8"))
    validate_settings(m)
    if set(m.get("sha256",{}))!={name+".csv" for name in TABLES}:raise ValueError("Incomplete N31 evidence inventory")
    tables={}
    for name in TABLES:
        f=root/(name+".csv")
        if ev.sha(f)!=m["sha256"][f.name]:raise ValueError(f"Fingerprint mismatch: {f.name}")
        tables[name]=pd.read_csv(f,dtype={"org_code":str})
    b,v,t=linked_forecasts(repo,m["reliability_run"])
    for prefix,bundle in (("reliability",b),("validation",v),("test",t)):
        if m[prefix+"_run"]!=bundle["run"] or m[prefix+"_metadata_sha256"]!=bundle["metadata_sha256"]:raise ValueError("N31 source mismatch")
    val=v["tables"]["predictions"]; test=t["tables"]["predictions"]
    actual=dp.primary_rows(test,"E01c")[dp.KEYS+["actual"]]
    pred=pd.concat([dp.forecast_probabilities(test.drop(columns="actual"),val,r) for r in dp.RATIOS],ignore_index=True)
    pred=pred.merge(actual,on=dp.KEYS,validate="many_to_one")
    pred["event"]=(pred.actual>pred.threshold).astype(int)
    rec=pd.DataFrame([dp.policy_record(p,y) for p,y in zip(pred.p_above,pred.event)]).drop(columns="p_above")
    pred=pd.concat([pred.reset_index(drop=True),rec],axis=1)
    compare_frames(tables["probability_predictions"],pred,KEYS)
    metrics=[];bins=[];monthly=[];policy=[]
    for (ratio,model),g in pred.groupby(["ratio","model"]):
        tag={"ratio":ratio,"model":model}
        metrics.append({**tag,**dp.probability_summary(g.p_above,g.event)})
        bins.append(dp.reliability_bins(g.p_above,g.event).assign(**tag))
        for month,h in g.groupby("target_period"):
            monthly.append({**tag,"target_period":month,**dp.probability_summary(h.p_above,h.event)})
        policy.append({**tag,"rows":len(g),"review_rate":g.accounting_action.eq("review").mean(),"ties":int(g.preferred_action.eq("tie").sum()),**{k:float(g[k].mean()) for k in ("hypothetical_utility","always_routine","always_review","oracle_regret")}})
    scores=pd.DataFrame(metrics)
    ref=scores.loc[scores.model.eq("historical_event_rate"),["ratio","brier"]].rename(columns={"brier":"reference_brier"})
    scores=scores.merge(ref,on="ratio",validate="many_to_one")
    scores["brier_skill"]=np.where(scores.reference_brier>0,1-scores.brier/scores.reference_brier,np.nan)
    for name,expected,keys in [("probability_metrics",scores,["ratio","model"]),("reliability_bins",pd.concat(bins),["ratio","model","bin"]),("monthly_metrics",pd.DataFrame(monthly),["ratio","model","target_period"]),("hypothetical_policy_metrics",pd.DataFrame(policy),["ratio","model"])]:
        compare_frames(tables[name],expected,keys)
    return {"run":run,"metadata":m,"metadata_sha256":ev.sha(root/"metadata.json"),"tables":tables}
