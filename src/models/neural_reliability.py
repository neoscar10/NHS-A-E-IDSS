"""N29: retrospective neural reliability and correction attribution."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd
import torch
from src.models.neural_forecasting import (
    history_matrix, calendar_baseline, fit_predict, metrics, tensor,
)
from src.models.evaluation_splits import load_verified_features, assign_chronological_splits, get_expanding_window_split
from src.data.cohort_selection import load_accepted_m06
from src.models.supervised_models import get_core_feature_columns, prepare_feature_matrix
from src.models.feature_engineering import TARGET_COLUMN

MODELS = ("E01c","residual_lstm","residual_mlp")
LEVELS = (.80,.95)
KEYS = ["org_code","target_period"]
CAL_END = pd.Timestamp("2025-11-01")
SEED = 42

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def quantile_rank(scores, level):
    a = np.sort(np.asarray(scores,float))
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or (a<0).any() or not 0<level<1:
        raise ValueError("Invalid calibration scores")
    rank = int(np.ceil((len(a)+1)*level))
    if rank>len(a):
        raise ValueError("Insufficient calibration observations")
    return float(a[rank-1])

def select_run(repo, partition):
    root = Path(repo)/"outputs/models/residual_neural_forecasting"
    candidates = []
    for f in sorted(root.glob("*/metadata.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("partition")==partition and m.get("seeds")==[42,43,44] and m.get("epochs")==60:
            candidates.append(f.parent)
    if not candidates:
        raise FileNotFoundError(f"No three-seed, 60-epoch {partition} run found in {root}")
    # Timestamp order only, not scores; display and preserve chosen identity.
    return candidates[-1]

def verified_predictions(path, partition, split, provenance):
    path = Path(path)
    m = json.loads((path/"metadata.json").read_text(encoding="utf-8"))
    if m.get("stage")!="N27" or m.get("partition")!=partition or m.get("seeds")!=[42,43,44] or m.get("primary_seed")!=42 or m.get("epochs")!=60:
        raise ValueError("Unexpected run settings")
    for key in ("m06_csv_sha256","feature_csv_sha256"):
        if m["provenance"][key]!=provenance[key]:
            raise ValueError(f"Provenance mismatch: {key}")
    if "predictions.csv" not in m["sha256"]:
        raise ValueError("Missing predictions fingerprint")
    for name,digest in m["sha256"].items():
        if sha(path/name)!=digest:
            raise ValueError(f"Output fingerprint mismatch: {name}")
    p = pd.read_csv(path/"predictions.csv",dtype={"org_code":str},parse_dates=["target_period","origin_period","decision_date"])
    expected = split.loc[split.split.eq(partition)&split.evaluation_eligible,KEYS+["origin_period","decision_date",TARGET_COLUMN]]
    expected = expected.rename(columns={TARGET_COLUMN:"actual"})
    selected=[]
    for model in MODELS:
        g=p.loc[p.model.eq(model)&p.seed.eq(-1 if model=="E01c" else SEED)].copy()
        check=g.merge(expected,on=KEYS,validate="one_to_one",suffixes=("_p","_source"))
        if len(check)!=len(expected) or len(g)!=len(expected):
            raise ValueError("Unmatched evaluation cohort")
        for col in ("origin_period","decision_date","actual"):
            if not check[f"{col}_p"].eq(check[f"{col}_source"]).all():
                raise ValueError(f"Mismatch: {col}")
        if not np.isfinite(g[["actual","prediction","baseline","correction"]].to_numpy()).all() or (g[["actual","prediction","baseline"]]<0).any().any():
            raise ValueError("Invalid forecast")
        if not np.allclose(g.prediction,np.maximum(g.baseline+g.correction,0),rtol=0,atol=1e-6):
            raise ValueError("Forecast decomposition mismatch")
        selected.append(g)
    result=pd.concat(selected,ignore_index=True)
    if result.groupby(KEYS).baseline.nunique().ne(1).any():
        raise ValueError("Baseline differs by model")
    return result,m

def attach_profile(predictions, calendar):
    rows=predictions.drop_duplicates(KEYS)[KEYS+["origin_period"]].copy()
    # history_matrix requires the origin count for consistency checking.
    latest=calendar[["org_code","period","type1_attendances"]].rename(columns={"period":"origin_period","type1_attendances":"type1_origin"}).copy()
    latest["origin_period"]=pd.to_datetime(latest.origin_period)
    rows=rows.merge(latest,on=["org_code","origin_period"],validate="one_to_one")
    h=history_matrix(calendar,rows)
    origins=pd.to_datetime(rows.origin_period)
    days=np.column_stack([(origins-pd.DateOffset(months=k)).dt.days_in_month.to_numpy() for k in range(11,-1,-1)])
    daily=h/days
    mean=daily.mean(axis=1)
    rows["historical_daily_mean"]=mean
    rows["historical_daily_cv"]=daily.std(axis=1)/np.maximum(mean,1e-12)
    return predictions.merge(rows[KEYS+["historical_daily_mean","historical_daily_cv"]],on=KEYS,validate="many_to_one")

def evaluate_intervals(cal, test):
    """Freeze all calibration thresholds at Nov 2025 (available for Jan 2026)."""
    cal=cal.loc[cal.target_period.le(CAL_END)].copy()
    if cal.empty or test.empty or test.origin_period.min()<CAL_END:
        raise ValueError("Calibration violates publication timing")
    ref=cal.loc[cal.model.eq("E01c")]
    size_edges=np.quantile(ref.historical_daily_mean,[.2,.4,.6,.8])
    cv_edges=np.quantile(ref.historical_daily_cv,[1/3,2/3])
    # Fixed calibration quantiles; ties may create empty groups.
    out=[]; params=[]
    for model in MODELS:
        c=cal.loc[cal.model.eq(model)]
        t=test.loc[test.model.eq(model)].copy()
        errors=np.abs(c.actual-c.prediction).to_numpy()
        for method in ("absolute","relative_baseline"):
            denom=np.maximum(c.baseline.to_numpy(),1) if method=="relative_baseline" else np.ones(len(c))
            scale=np.maximum(t.baseline.to_numpy(),1) if method=="relative_baseline" else np.ones(len(t))
            for level in LEVELS:
                q=quantile_rank(errors/denom,level)
                half=q*scale
                v=t.assign(method=method,level=level,lower=np.maximum(t.prediction-half,0),upper=t.prediction+half)
                v["covered"]=v.actual.between(v.lower,v.upper)
                v["width"]=v.upper-v.lower
                v["relative_width_pct"]=100*v.width/np.maximum(v.baseline,1)
                v["size_group"]=np.searchsorted(size_edges,v.historical_daily_mean,side="right")+1
                v["variability_group"]=np.searchsorted(cv_edges,v.historical_daily_cv,side="right")+1
                out.append(v)
                params.append({"model":model,"method":method,"level":level,"q":q,"calibration_rows":len(c),"calibration_end":str(CAL_END.date())})
    return pd.concat(out,ignore_index=True),pd.DataFrame(params),{"size_edges":size_edges.tolist(),"cv_edges":cv_edges.tolist()}

def interval_summary(p, group):
    rows=[]
    for key,g in p.groupby(group):
        rows.append({**dict(zip(group,key if isinstance(key,tuple) else (key,))),
                     **metrics(g.actual,g.prediction),"providers":g.org_code.nunique(),
                     "coverage_pct":100*g.covered.mean(),"mean_width":g.width.mean(),
                     "mean_relative_width_pct":g.relative_width_pct.mean()})
    return pd.DataFrame(rows)

def integrated_gradients(model, x, history=None, *, steps=128):
    """Zero standardised input reference; trapezoidal numerical integration."""
    if steps<1:
        raise ValueError("steps must be positive")
    sx=torch.zeros_like(x)
    sh=None if history is None else torch.zeros_like(history)
    for i in range(steps+1):
        a=i/steps
        xx=(a*x).detach().requires_grad_(True)
        hh=None if history is None else (a*history).detach().requires_grad_(True)
        inputs=(xx,) if hh is None else (xx,hh)
        grad=torch.autograd.grad(model(xx,hh).sum(),inputs)
        weight=.5 if i in (0,steps) else 1.
        sx+=weight*grad[0].detach()
        if sh is not None:
            sh+=weight*grad[1].detach()
    return x*sx/steps,None if sh is None else history*sh/steps

def explain(repo, split, calendar, test):
    columns=get_core_feature_columns()
    explanations=[]; checks=[]
    for month in sorted(test.target_period.unique()):
        fold=get_expanding_window_split(split,month)
        train=fold["train_df"].loc[fold["train_df"][columns].notna().all(axis=1)].reset_index(drop=True)
        ev=fold["eval_evaluable_df"].reset_index(drop=True)
        X,Xe=prepare_feature_matrix(train).to_numpy(),prepare_feature_matrix(ev).to_numpy()
        ht,he=history_matrix(calendar,train),history_matrix(calendar,ev)
        y=train[TARGET_COLUMN].to_numpy(float)-calendar_baseline(train,ht)
        for name in ("lstm","mlp"):
            raw,_,_,(model,xs,ys,ss)=fit_predict(name,X,y,Xe,ht,he,seed=42,epochs=60,return_fitted=True)
            recorded=test.loc[test.model.eq("residual_"+name)&test.target_period.eq(month)]
            check=ev[KEYS].assign(replay=raw).merge(recorded[KEYS+["correction"]],on=KEYS,validate="one_to_one")
            if len(check)!=len(ev) or len(check)!=len(recorded) or not np.allclose(check.replay,check.correction,rtol=0,atol=.02):
                raise ValueError(f"Replay differs from archived forecast: {name} {month}. Check environment; do not interpret mismatched model.")
            x=tensor(xs.transform(Xe))
            h=None if ss is None else tensor(ss.transform(he.reshape(-1,1)).reshape(-1,12,1))
            with torch.no_grad():
                ref=float(model(torch.zeros_like(x),None if h is None else torch.zeros_like(h))[0])*ys.scale_[0]+ys.mean_[0]
            ax,ah=integrated_gradients(model,x,h)
            values=ax.detach().numpy()*ys.scale_[0]
            labels=list(columns)
            if ah is not None:
                values=np.column_stack([values,ah.detach().numpy().squeeze(-1)*ys.scale_[0]])
                labels+= [f"sequence_origin_lag_{k}" for k in range(11,-1,-1)]
            error=raw-ref-values.sum(axis=1)
            checks.append({"model":"residual_"+name,"target_period":str(pd.Timestamp(month).date()),"rows":len(ev),
                           "max_replay_error":float(np.abs(check.replay-check.correction).max()),
                           "mean_abs_completeness_error":float(np.abs(error).mean()),"max_abs_completeness_error":float(np.abs(error).max()),
                           "pct_within_5_attendances":float(100*(np.abs(error)<=5).mean())})
            frame=ev[KEYS].assign(model="residual_"+name,reference_correction=ref,replayed_correction=raw,completeness_error=error)
            for i,label in enumerate(labels):
                frame[label]=values[:,i]
            explanations.append(frame.melt(id_vars=KEYS+["model","reference_correction","replayed_correction","completeness_error"],value_vars=labels,var_name="input",value_name="attribution"))
        print("Explained",pd.Timestamp(month).strftime("%Y-%m"),flush=True)
    long=pd.concat(explanations,ignore_index=True)
    summary=long.groupby(["model","input"]).attribution.agg(mean_signed="mean",mean_abs=lambda v:v.abs().mean()).reset_index()
    return long,summary,pd.DataFrame(checks)

def run(repo, validation_run=None, test_run=None, *, explain_models=True):
    repo=Path(repo).resolve()
    features,provenance=load_verified_features(repo)
    calendar,_=load_accepted_m06(repo)
    split=assign_chronological_splits(features)
    vpath=Path(validation_run) if validation_run else select_run(repo,"validation")
    tpath=Path(test_run) if test_run else select_run(repo,"test")
    print("Validation evidence:",vpath,"\nRetrospective evidence:",tpath)
    v,vm=verified_predictions(vpath,"validation",split,provenance)
    t,tm=verified_predictions(tpath,"test",split,provenance)
    intervals,params,edges=evaluate_intervals(attach_profile(v,calendar),attach_profile(t,calendar))
    groups=["model","method","level"]
    tables={"interval_predictions":intervals,"calibration":params,"overall":interval_summary(intervals,groups),
            "by_size":interval_summary(intervals,groups+["size_group"]),
            "by_variability":interval_summary(intervals,groups+["variability_group"]),
            "by_month":interval_summary(intervals,groups+["target_period"])}
    dest=repo/"outputs/models/neural_reliability"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    for n,f in tables.items(): f.to_csv(dest/f"{n}.csv",index=False)
    if explain_models:
        long,summary,checks=explain(repo,split,calendar,t)
        for n,f in {"attributions":long,"attribution_summary":summary,"replay_checks":checks}.items():
            f.to_csv(dest/f"{n}.csv",index=False)
    meta={"stage":"N29","scope":"exploratory retrospective","seed":42,"models":list(MODELS),
          "calibration_end":str(CAL_END.date()),"group_edges":edges,
          "validation_metadata_sha256":sha(vpath/"metadata.json"),"test_metadata_sha256":sha(tpath/"metadata.json"),
          "validation_run":vpath.name,"test_run":tpath.name,"provenance":provenance,
          "explain_models":explain_models,"torch":str(torch.__version__),
          "limitations":"Empirical coverage only; correlated provider-months, revised data and model selection. IG explains correction relative to training mean reference, not total demand or causality; correlated inputs share attribution.",
          "sha256":{f.name:sha(f) for f in sorted(dest.glob("*.csv"))}}
    (dest/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    return dest
