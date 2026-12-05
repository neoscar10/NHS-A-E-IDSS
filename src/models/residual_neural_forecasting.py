"""N27: exploratory statistical-neural residual forecasting, preserving N26."""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import sklearn
from src.models.neural_forecasting import (
    MODELS, SEED, EPOCHS, BATCH_SIZE, history_matrix, calendar_baseline,
    fit_predict, metrics,
)
from src.models.evaluation_splits import load_verified_features, assign_chronological_splits, get_expanding_window_split
from src.data.cohort_selection import load_accepted_m06
from src.models.supervised_models import get_core_feature_columns, prepare_feature_matrix
from src.models.feature_engineering import TARGET_COLUMN

SEEDS = (42, 43, 44)
BOOTSTRAP_DRAWS = 2000
KEYS = ["org_code", "target_period"]

def residual_targets(actual, baseline):
    y, b = np.asarray(actual, float), np.asarray(baseline, float)
    if y.shape != b.shape or not np.isfinite(y).all() or not np.isfinite(b).all() or (b < 0).any():
        raise ValueError("Invalid residual inputs")
    return y-b

def combine_forecast(baseline, correction):
    b, c = np.asarray(baseline, float), np.asarray(correction, float)
    if b.shape != c.shape or not np.isfinite(b).all() or not np.isfinite(c).all() or (b < 0).any():
        raise ValueError("Invalid correction inputs")
    raw = b+c
    if not np.isfinite(raw).all():
        raise ValueError("Invalid raw forecast")
    return raw, np.maximum(raw, 0)

def paired_bootstrap(predictions, candidate, reference="E01c", *, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Provider-block resampling; negative MAE difference favours candidate."""
    a = predictions.loc[predictions.model.eq(candidate), KEYS+["actual","prediction"]]
    b = predictions.loc[predictions.model.eq(reference), KEYS+["actual","prediction"]]
    g = a.merge(b, on=KEYS, suffixes=("_a","_b"), validate="one_to_one")
    if len(g)!=len(a) or len(g)!=len(b) or g.empty or not np.array_equal(g.actual_a,g.actual_b):
        raise ValueError("Unmatched comparison")
    g["diff"] = np.abs(g.prediction_a-g.actual_a)-np.abs(g.prediction_b-g.actual_b)
    blocks = g.groupby("org_code").agg(total=("diff","sum"), n=("diff","size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0,len(blocks),size=(draws,len(blocks)))
    simulated = blocks.total.to_numpy()[idx].sum(axis=1)/blocks.n.to_numpy()[idx].sum(axis=1)
    low,high = np.quantile(simulated,[.025,.975])
    return {"candidate":candidate,"reference":reference,"mae_difference":float(g["diff"].mean()),
            "ci95_low":float(low),"ci95_high":float(high),"providers":len(blocks),"draws":draws}

def score_groups(predictions, columns):
    return pd.DataFrame([{**dict(zip(columns, key if isinstance(key,tuple) else (key,))),
                          **metrics(g.actual,g.prediction)}
                         for key,g in predictions.groupby(columns)])

def run(repo, *, partition="validation", seeds=SEEDS, epochs=EPOCHS):
    if partition not in ("validation","test") or not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Invalid experiment settings")
    repo = Path(repo).resolve()
    features, provenance = load_verified_features(repo)
    calendar, _ = load_accepted_m06(repo)
    split = assign_chronological_splits(features)
    columns = get_core_feature_columns()
    expected = split.loc[split["split"].eq(partition) & split["evaluation_eligible"]]
    if expected.empty:
        raise ValueError("Empty evaluation population")
    prepare_feature_matrix(expected)
    keys = set(map(tuple,expected[KEYS].to_numpy()))
    outputs, curves, folds = [], [], []
    months = sorted(expected.target_period.unique())
    for month in months:
        fold = get_expanding_window_split(split,month)
        train = fold["train_df"].loc[fold["train_df"][columns].notna().all(axis=1)].reset_index(drop=True)
        ev = fold["eval_evaluable_df"].reset_index(drop=True)
        if train.empty or ev.empty or train.target_period.max()>fold["latest_published_period"]:
            raise ValueError("Invalid training cutoff")
        X, Xe = prepare_feature_matrix(train).to_numpy(), prepare_feature_matrix(ev).to_numpy()
        y = train[TARGET_COLUMN].to_numpy(float)
        ht, he = history_matrix(calendar,train), history_matrix(calendar,ev)
        bt, be = calendar_baseline(train,ht), calendar_baseline(ev,he)
        residual = residual_targets(y,bt)
        base = ev[["org_code","origin_period","decision_date","target_period",TARGET_COLUMN]].rename(columns={TARGET_COLUMN:"actual"})
        outputs.append(base.assign(model="E01c",seed=-1,baseline=be,correction=0.,raw_prediction=be,prediction=be,was_clipped=False))
        for model in MODELS:
            for seed in seeds:
                for mode,target in (("direct",y),("residual",residual)):
                    name = f"{mode}_{model}"
                    start = perf_counter()
                    values, losses, params = fit_predict(model,X,target,Xe,ht,he,seed=seed,epochs=epochs)
                    correction = values if mode=="residual" else values-be
                    raw, forecast = combine_forecast(be,correction)
                    outputs.append(base.assign(model=name,seed=seed,baseline=be,correction=correction,
                                               raw_prediction=raw,prediction=forecast,was_clipped=raw<0))
                    folds.append({"model":name,"seed":seed,"target_period":str(pd.Timestamp(month).date()),
                                  "training_cutoff":str(fold["latest_published_period"].date()),"train_rows":len(train),
                                  "parameters":params,"elapsed_seconds":perf_counter()-start})
                    curves.extend({"model":name,"seed":seed,"target_period":str(pd.Timestamp(month).date()),
                                   "epoch":i+1,"scaled_train_mae":v} for i,v in enumerate(losses))
        print("Completed",pd.Timestamp(month).strftime("%Y-%m"),flush=True)
    p = pd.concat(outputs,ignore_index=True)
    for (name,seed),g in p.groupby(["model","seed"]):
        if g.duplicated(KEYS).any() or set(map(tuple,g[KEYS].to_numpy()))!=keys:
            raise ValueError(f"Unmatched cohort: {name}/{seed}")
    seed_scores = score_groups(p,["model","seed"])
    # Seed 42 is the primary comparison; other seeds test sensitivity, not winner selection.
    primary = p.loc[p.seed.isin([-1,seeds[0]])].copy()
    scores = score_groups(primary,["model"]).sort_values("mae")
    monthly = score_groups(primary,["model","target_period"])
    comparisons = []
    for model in MODELS:
        for candidate,reference in ((f"residual_{model}","E01c"),(f"direct_{model}","E01c"),
                                    (f"residual_{model}",f"direct_{model}")):
            comparisons.append(paired_bootstrap(primary,candidate,reference))
    dest = repo/"outputs/models/residual_neural_forecasting"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    tables = {"predictions":p,"metrics":scores,"seed_metrics":seed_scores,"monthly_metrics":monthly,
              "paired_provider_bootstrap":pd.DataFrame(comparisons),"training_curves":pd.DataFrame(curves),"folds":pd.DataFrame(folds)}
    for name,frame in tables.items():
        frame.to_csv(dest/f"{name}.csv",index=False)
    metadata = {"stage":"N27","partition":partition,"exploratory":True,"seeds":list(seeds),"primary_seed":seeds[0],
                "epochs":epochs,"batch_size":BATCH_SIZE,"architectures":list(MODELS),"provenance":provenance,
                "torch":str(torch.__version__),"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__,
                "baseline":"mean of last 3 published monthly daily rates times target days",
                "target":"actual minus causal E01c baseline","bootstrap":"provider blocks; exploratory, not independent across months",
                "limitation":"2025 results informed this design; 2026 previously examined; neither is untouched confirmation.",
                "sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dest.glob("*.csv"))}}
    (dest/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return dest,scores

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--retrospective",action="store_true")
    parser.add_argument("--primary-only",action="store_true",help="Run seed 42 only; no seed sensitivity")
    args = parser.parse_args()
    dest,scores = run(args.repo,partition="test" if args.retrospective else "validation",
                      seeds=(42,) if args.primary_only else SEEDS)
    print(dest)
    print(scores.to_string(index=False))

if __name__=="__main__":
    main()
