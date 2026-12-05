"""N31: fixed retrospective probability and hypothetical utility-policy evaluation."""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import numpy as np
import pandas as pd
from app import neural_evidence as ev
from src.models.expected_utility import Utilities, evaluate, residual_pool, empirical_probability, CAL_END

MODELS=("E01c","residual_lstm","residual_mlp")
RATIOS=(1.0,.95,1.05)  # primary 1.0; others sensitivity only
U=Utilities(0,-100,-20,-40)
KEYS=["org_code","target_period"]

def threshold_for(baseline, ratio):
    b=np.asarray(baseline,float)
    if not np.isfinite(b).all() or (b<0).any() or not np.isfinite(ratio) or ratio<=0:
        raise ValueError("Invalid threshold inputs")
    return np.maximum(b,1)*ratio

def probability_summary(p,y):
    p,y=np.asarray(p,float),np.asarray(y,float)
    if p.ndim!=1 or p.shape!=y.shape or not len(p) or not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid probability evaluation arrays")
    return {"rows":len(p),"events":int(y.sum()),"event_rate":float(y.mean()),
            "mean_probability":float(p.mean()),"calibration_bias":float(p.mean()-y.mean()),
            "brier":float(np.mean((p-y)**2))}

def reliability_bins(p,y):
    probability_summary(p,y)
    p,y=np.asarray(p,float),np.asarray(y,float)
    # Fixed ten equal-width bins, include probability 1 in final bin.
    ids=np.minimum((p*10).astype(int),9)
    return pd.DataFrame([{"bin":i,"lower":i/10,"upper":(i+1)/10,"rows":int((ids==i).sum()),
          "mean_probability":float(p[ids==i].mean()) if (ids==i).any() else np.nan,
          "event_rate":float(y[ids==i].mean()) if (ids==i).any() else np.nan} for i in range(10)])

def policy_record(p,event,u=U):
    if event not in (0,1): raise ValueError("Invalid state")
    d=evaluate(p,u)
    # Deterministic tie convention for retrospective accounting only.
    action=1 if d["preferred_action"]=="contingency_review" else 0
    m=u.matrix()
    realised=float(m[action,int(event)])
    return {**d,"accounting_action":"review" if action else "routine",
            "hypothetical_utility":realised,"always_routine":float(m[0,int(event)]),
            "always_review":float(m[1,int(event)]),
            "oracle_regret":float(m[:,int(event)].max()-realised)}

def primary_rows(p,model):
    return p.loc[p.model.eq(model)&p.seed.eq(-1 if model=="E01c" else 42)].copy()

def forecast_probabilities(test,validation,ratio):
    """Return predictions using only forecast columns and historical outcomes."""
    baseline=primary_rows(validation,"E01c")
    baseline=baseline.loc[pd.to_datetime(baseline.target_period).between("2025-01-01",CAL_END)]
    if len(baseline)!=1331 or baseline.duplicated(KEYS).any(): raise ValueError("Incomplete reference calibration")
    historical_rate=float((baseline.actual>threshold_for(baseline.baseline,ratio)).mean())
    base=primary_rows(test,"E01c")
    if len(base)!=1086 or base.duplicated(KEYS).any(): raise ValueError("Incomplete test cohort")
    ref=base[KEYS+["baseline"]].rename(columns={"baseline":"reference_baseline"})
    rows=[]
    for model in MODELS:
        g=primary_rows(test,model)[KEYS+["origin_period","decision_date","prediction","baseline"]]
        g=g.merge(ref,on=KEYS,validate="one_to_one")
        if len(g)!=1086 or not np.allclose(g.baseline,g.reference_baseline,rtol=0,atol=1e-7):
            raise ValueError("Unmatched threshold cohort")
        if pd.to_datetime(g.origin_period).min()<CAL_END: raise ValueError("Calibration not available at origin")
        r=residual_pool(validation,model)
        g["threshold"]=threshold_for(g.baseline,ratio)
        g["p_above"]=[empirical_probability(p,b,h,r) for p,b,h in zip(g.prediction,g.baseline,g.threshold)]
        rows.append(g.assign(model=model,ratio=ratio))
    reference=rows[0].copy().assign(model="historical_event_rate",p_above=historical_rate)
    return pd.concat([*rows,reference],ignore_index=True).drop(columns=["reference_baseline"])

def run(repo,*,reliability_run):
    repo=Path(repo).resolve()
    b=ev.load_reliability(repo,reliability_run)
    m=b["metadata"]
    v=ev.load_forecasts(repo,"N27",m["validation_run"],"validation")
    t=ev.load_forecasts(repo,"N27",m["test_run"],"test")
    validation=v["tables"]["predictions"]
    test=t["tables"]["predictions"]
    # Separate evaluation labels from decision inputs.
    actual=primary_rows(test,"E01c")[KEYS+["actual"]]
    forecasts=pd.concat([forecast_probabilities(test.drop(columns="actual"),validation,r) for r in RATIOS],ignore_index=True)
    # Only after probabilities are frozen attach outcomes to score them.
    scored=forecasts.merge(actual,on=KEYS,validate="many_to_one")
    if len(scored)!=1086*4*3: raise ValueError("Invalid scored population")
    scored["event"]=(scored.actual>scored.threshold).astype(int)
    records=pd.DataFrame([policy_record(p,y) for p,y in zip(scored.p_above,scored.event)]).drop(columns="p_above")
    scored=pd.concat([scored.reset_index(drop=True),records],axis=1)
    summary=[]; bins=[]; monthly=[]; policy=[]
    for (ratio,model),g in scored.groupby(["ratio","model"]):
        tag={"ratio":ratio,"model":model}
        summary.append({**tag,**probability_summary(g.p_above,g.event)})
        bins.append(reliability_bins(g.p_above,g.event).assign(**tag))
        for month,h in g.groupby("target_period"):
            monthly.append({**tag,"target_period":month,**probability_summary(h.p_above,h.event)})
        policy.append({**tag,"rows":len(g),"review_rate":g.accounting_action.eq("review").mean(),
          "ties":int(g.preferred_action.eq("tie").sum()),
          **{k:float(g[k].mean()) for k in ("hypothetical_utility","always_routine","always_review","oracle_regret")}})
    scores=pd.DataFrame(summary)
    ref=scores.loc[scores.model.eq("historical_event_rate"),["ratio","brier"]].rename(columns={"brier":"reference_brier"})
    scores=scores.merge(ref,on="ratio",validate="many_to_one")
    scores["brier_skill"]=np.where(scores.reference_brier>0,1-scores.brier/scores.reference_brier,np.nan)
    dest=repo/"outputs/models/decision_probability"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    tables={"probability_predictions":scored,"probability_metrics":scores,"reliability_bins":pd.concat(bins,ignore_index=True),
            "monthly_metrics":pd.DataFrame(monthly),"hypothetical_policy_metrics":pd.DataFrame(policy)}
    for name,frame in tables.items():frame.to_csv(dest/(name+".csv"),index=False)
    meta={"stage":"N31","scope":"exploratory retrospective evaluation; not a validated capacity or intervention model",
          "reliability_run":reliability_run,"reliability_metadata_sha256":b["metadata_sha256"],
          "validation_run":v["run"],"validation_metadata_sha256":v["metadata_sha256"],
          "test_run":t["run"],"test_metadata_sha256":t["metadata_sha256"],"calibration_end":str(CAL_END.date()),
          "calibration_rows_per_model":1331,"test_rows_per_model_threshold":1086,"seed":42,
          "threshold_ratios":list(RATIOS),"primary_ratio":1.0,"threshold_definition":"ratio * max(E01c, 1); strict exceedance",
          "utilities":asdict(U),"tie_accounting":"routine; ties remain visible",
          "reference":"Jan-Nov 2025 empirical event frequency for the same relative threshold",
          "limitations":"2025 informed model design; 2026 previously examined. Pooled residual dependence and transport assumptions. Utilities are hypothetical; no observed intervention benefits, no causal comparison, no automatic actions.",
          "sha256":{f.name:ev.sha(f) for f in sorted(dest.glob("*.csv"))}}
    (dest/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return dest,scores
