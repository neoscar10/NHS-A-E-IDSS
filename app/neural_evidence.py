"""Read-only neural research evidence for Streamlit; no PyTorch import."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

M06_SHA="16500cdcd05cb1cd4cac4e8b6b973c5586770696c2cf115f5157b9051a146aef"
FEATURE_SHA="adfd18831c2d6e4151f9739fa387f0496f8438b3cbe0cbadba3314d7fe626d14"
N18_SHA="50fd7b60c0562c58cbe5c4c5b0a15465c87accfd12c364e52da923e83b47a397"
FOLD_ROWS={"validation":1452,"test":1086}
MODELS=("mlp","deep_mlp","lstm")
KEYS=["org_code","target_period"]
DIRS={"N26":"neural_forecasting","N27":"residual_neural_forecasting","N29":"neural_reliability",
      "N28 comparison":"neural_retrospective_comparison"}
REQUIRED={"N26":{"predictions","metrics","monthly_metrics","training_curves","folds"},
          "N27":{"predictions","metrics","seed_metrics","monthly_metrics","paired_provider_bootstrap","training_curves","folds"},
          "N29":{"interval_predictions","calibration","overall","by_size","by_variability","by_month","attributions","attribution_summary","replay_checks"},
          "N28 comparison":{"matched_metrics","paired_comparisons"}}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_meta(path):
    return json.loads((Path(path)/"metadata.json").read_text(encoding="utf-8"))

def run_path(repo, stage, run):
    if stage not in DIRS or not isinstance(run,str) or Path(run).name!=run or run in ("",".","..") or "/" in run or "\\" in run:
        raise ValueError("Invalid evidence run identifier")
    return Path(repo)/"outputs/models"/DIRS[stage]/run

def candidates(repo,stage,partition=None):
    """Timestamp order, not performance order. Invalid candidates still fail at load."""
    root=Path(repo)/"outputs/models"/DIRS[stage]
    found=[]
    for p in sorted(root.glob("*/metadata.json"),reverse=True):
        try:
            m=read_meta(p.parent)
            if stage=="N28 comparison" or (m.get("stage")==stage and (partition is None or m.get("partition")==partition)):
                found.append(p.parent.name)
        except (OSError,ValueError,TypeError):
            continue
    return found

def read_bundle(repo,stage,run):
    path=run_path(repo,stage,run)
    m=read_meta(path)
    if stage!="N28 comparison" and m.get("stage")!=stage:
        raise ValueError("Unexpected stage")
    hashes=m.get("sha256")
    if not isinstance(hashes,dict) or not hashes:
        raise ValueError("Missing result fingerprints")
    tables={}
    for name,digest in hashes.items():
        if Path(name).name!=name or "/" in name or "\\" in name or not name.endswith(".csv"):
            raise ValueError("Invalid evidence filename")
        if sha(path/name)!=digest:
            raise ValueError(f"Fingerprint mismatch: {name}")
        tables[name[:-4]]=pd.read_csv(path/name,dtype={"org_code":str})
    if not REQUIRED[stage].issubset(tables):
        raise ValueError("Incomplete result bundle")
    if stage!="N28 comparison":
        p=m.get("provenance",{})
        if p.get("m06_csv_sha256")!=M06_SHA or p.get("feature_csv_sha256")!=FEATURE_SHA:
            raise ValueError("Unexpected frozen input fingerprints")
    return {"metadata":m,"tables":tables,"run":run,"metadata_sha256":sha(path/"metadata.json")}

def load_forecasts(repo,stage,run,partition):
    if stage not in ("N26","N27") or partition not in FOLD_ROWS:
        raise ValueError("Unexpected forecast stage or partition")
    b=read_bundle(repo,stage,run)
    m,t=b["metadata"],b["tables"]
    if m.get("partition")!=partition or m.get("epochs")!=60:
        raise ValueError("Unexpected forecast settings")
    p=t["predictions"]
    n=FOLD_ROWS[partition]
    months=pd.to_datetime(p.target_period)
    origins=pd.to_datetime(p.origin_period)
    decisions=pd.to_datetime(p.decision_date)
    start,end=("2025-01-01","2025-12-01") if partition=="validation" else ("2026-01-01","2026-09-01")
    if not months.between(start,end).all() or set(months.unique())!=set(pd.date_range(start,end,freq="MS")):
        raise ValueError("Unexpected target months")
    if not (origins+pd.DateOffset(months=2)).eq(months).all() or not decisions.eq(months-pd.Timedelta(days=1)).all():
        raise ValueError("Invalid forecast timing")
    if not np.isfinite(p[["actual","prediction"]].to_numpy()).all() or (p[["actual","prediction"]]<0).any().any():
        raise ValueError("Invalid predictions")
    if stage=="N26":
        if m.get("seed")!=42: raise ValueError("Unexpected N26 seed")
        expected={(name,) for name in ("E01","E01c",*MODELS)}
        groups=["model"]
    else:
        if m.get("primary_seed")!=42 or m.get("seeds") not in ([42],[42,43,44]):
            raise ValueError("Unexpected N27 seed configuration")
        expected={("E01c",-1)}|{(f"{mode}_{name}",seed) for mode in ("direct","residual") for name in MODELS for seed in m["seeds"]}
        groups=["model","seed"]
        if not np.allclose(p.prediction,np.maximum(p.baseline+p.correction,0),rtol=0,atol=1e-6):
            raise ValueError("Invalid baseline/correction decomposition")
    actual_groups=set(map(tuple,p[groups].drop_duplicates().to_numpy()))
    if actual_groups!=expected: raise ValueError("Unexpected model inventory")
    reference=None
    for _,g in p.groupby(groups):
        keys=set(map(tuple,g[KEYS].to_numpy()))
        if len(g)!=n or len(keys)!=n or (reference is not None and keys!=reference):
            raise ValueError("Unmatched forecast cohort")
        reference=keys
    if p.groupby(KEYS).actual.nunique().ne(1).any():
        raise ValueError("Actual outcomes disagree")
    # Recompute central metrics so a mismatching summary cannot be rendered.
    primary=p if stage=="N26" else p.loc[p.seed.isin([-1,42])]
    rec=t["metrics"].set_index("model")
    if set(rec.index)!=set(primary.model) or not rec.index.is_unique:
        raise ValueError("Invalid summary inventory")
    for name,g in primary.groupby("model"):
        e=g.prediction-g.actual
        checks={"rows":len(g),"mae":e.abs().mean(),"rmse":np.sqrt((e**2).mean()),
                "wape_pct":100*e.abs().sum()/g.actual.abs().sum(),"bias":e.mean()}
        for k,v in checks.items():
            if not np.isclose(rec.loc[name,k],v,rtol=1e-9,atol=1e-7):
                raise ValueError(f"Metric mismatch: {name}/{k}")
    return b

def load_comparison(repo,forecast):
    b=read_bundle(repo,"N28 comparison",forecast["run"])
    m=b["metadata"]
    if m.get("neural_metadata_sha256")!=forecast["metadata_sha256"] or m.get("n18_metadata_sha256")!=N18_SHA or m.get("primary_seed")!=42 or m.get("rows_per_model")!=1086:
        raise ValueError("Comparison provenance mismatch")
    return b

def load_reliability(repo,run):
    b=read_bundle(repo,"N29",run)
    m,t=b["metadata"],b["tables"]
    if m.get("seed")!=42 or m.get("calibration_end")!="2025-11-01" or not m.get("explain_models"):
        raise ValueError("Unexpected reliability settings")
    for part,key in (("validation","validation"),("test","test")):
        linked=load_forecasts(repo,"N27",m[f"{key}_run"],part)
        if linked["metadata_sha256"]!=m[f"{key}_metadata_sha256"] or linked["metadata"].get("seeds")!=[42,43,44]:
            raise ValueError("Reliability source run mismatch")
        if part=="test": test=linked["tables"]["predictions"]
    intervals=t["interval_predictions"]
    if set(intervals.model)!={"E01c","residual_lstm","residual_mlp"} or set(intervals.method)!={"absolute","relative_baseline"} or set(intervals.level)!={.8,.95}:
        raise ValueError("Unexpected interval inventory")
    if len(intervals)!=1086*3*2*2 or intervals.duplicated(KEYS+["model","method","level"]).any():
        raise ValueError("Invalid interval population")
    for _,g in intervals.groupby(["model","method","level"]):
        name=g.model.iloc[0]
        ref=test.loc[test.model.eq(name)&test.seed.eq(-1 if name=="E01c" else 42)]
        j=g.merge(ref[KEYS+["actual","prediction"]],on=KEYS,validate="one_to_one",suffixes=("","_source"))
        if len(j)!=1086 or not np.allclose(j.actual,j.actual_source,rtol=0,atol=1e-7) or not np.allclose(j.prediction,j.prediction_source,rtol=0,atol=1e-7):
            raise ValueError("Interval forecast mismatch")
        if not np.isfinite(g[["lower","upper"]].to_numpy()).all() or not ((g.lower>=0)&(g.lower<=g.prediction)&(g.prediction<=g.upper)).all():
            raise ValueError("Invalid interval bounds")
    if len(t["replay_checks"])!=18 or t["replay_checks"].max_replay_error.max()>.02:
        raise ValueError("Replay checks failed")
    a=t["attributions"]
    if a.duplicated(KEYS+["model","input"]).any() or not np.isfinite(a[["attribution","reference_correction","replayed_correction","completeness_error"]].to_numpy()).all():
        raise ValueError("Invalid attribution inventory")
    for name in ("residual_lstm","residual_mlp"):
        ref=test.loc[test.model.eq(name)&test.seed.eq(42)]
        g=a.loc[a.model.eq(name)]
        expected_inputs=25 if name=="residual_lstm" else 13
        if len(g)!=1086*expected_inputs or not g.groupby(KEYS).size().eq(expected_inputs).all():
            raise ValueError("Incomplete attribution rows")
        j=g.drop_duplicates(KEYS).merge(ref[KEYS+["correction"]],on=KEYS,validate="one_to_one")
        if len(j)!=1086 or not np.allclose(j.replayed_correction,j.correction,rtol=0,atol=.02):
            raise ValueError("Attribution replay mismatch")
    return b
