"""N26: exploratory neural forecasting; no changes to accepted N01–N25 evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from src.data.cohort_selection import load_accepted_m06
from src.models.evaluation_splits import load_verified_features, assign_chronological_splits, get_expanding_window_split
from src.models.supervised_models import get_core_feature_columns, prepare_feature_matrix
from src.models.feature_engineering import TARGET_COLUMN

MODELS = ("mlp", "deep_mlp", "lstm")
SEQUENCE_LENGTH = 12
SEED = 42
EPOCHS = 60
BATCH_SIZE = 128

def history_matrix(calendar, rows):
    """Exact calendar lookups; oldest to newest, through T-2 only."""
    c = calendar[["org_code", "period", "is_observed", "type1_attendances"]].copy()
    c["period"] = pd.to_datetime(c["period"])
    if c.duplicated(["org_code", "period"]).any():
        raise ValueError("Duplicate calendar keys")
    c["value"] = pd.to_numeric(c["type1_attendances"], errors="raise").astype(float).where(c["is_observed"])
    lookup = c.set_index(["org_code", "period"])["value"]
    origins = pd.to_datetime(rows["origin_period"])
    target = pd.to_datetime(rows["target_period"])
    if not (origins + pd.DateOffset(months=2) == target).all():
        raise ValueError("Publication cutoff violated")
    seq = np.column_stack([
        lookup.reindex(pd.MultiIndex.from_arrays([rows["org_code"], origins - pd.DateOffset(months=k)])).to_numpy(dtype=float)
        for k in range(SEQUENCE_LENGTH-1, -1, -1)
    ])
    if not np.isfinite(seq).all() or (seq < 0).any():
        raise ValueError("Missing/invalid history; no imputation or positional shifting")
    if not np.allclose(seq[:, -1], rows["type1_origin"].to_numpy(dtype=float), rtol=0, atol=1e-8):
        raise ValueError("Calendar and origin feature disagree")
    return seq

class RecurrentRegressor(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.recurrent = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)
        self.head = nn.Sequential(nn.Linear(16+n_features, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, history):
        _, (h, _) = self.recurrent(history)
        return self.head(torch.cat([x, h[-1]], dim=1)).squeeze(-1)

class DenseRegressor(nn.Module):
    def __init__(self, n_features, widths):
        super().__init__()
        layers = []
        for width in widths:
            layers += [nn.Linear(n_features, width), nn.ReLU()]
            n_features = width
        self.net = nn.Sequential(*layers, nn.Linear(n_features, 1))

    def forward(self, x, history=None):
        return self.net(x).squeeze(-1)

def make_model(name, n_features=13):
    if name == "mlp":
        return DenseRegressor(n_features, (32,))
    if name == "deep_mlp":
        return DenseRegressor(n_features, (64, 32, 16))
    if name == "lstm":
        return RecurrentRegressor(n_features)
    raise ValueError(f"Unknown architecture: {name}")

def tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32))

def fit_predict(name, X_train, y_train, X_eval, seq_train, seq_eval, *, seed=SEED, epochs=EPOCHS, return_fitted=False):
    """All fitted transformations learn exclusively from the training fold."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    xs = StandardScaler().fit(X_train)
    ys = StandardScaler().fit(np.asarray(y_train).reshape(-1, 1))
    x, xe = tensor(xs.transform(X_train)), tensor(xs.transform(X_eval))
    y = tensor(ys.transform(np.asarray(y_train).reshape(-1, 1)).ravel())
    if name == "lstm":
        ss = StandardScaler().fit(seq_train.reshape(-1, 1))
        h = tensor(ss.transform(seq_train.reshape(-1, 1)).reshape(-1, SEQUENCE_LENGTH, 1))
        he = tensor(ss.transform(seq_eval.reshape(-1, 1)).reshape(-1, SEQUENCE_LENGTH, 1))
    else:
        h = he = None
        ss = None
    model = make_model(name, x.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    loss_fn = nn.L1Loss()
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x), generator=generator).split(BATCH_SIZE):
            optimiser.zero_grad()
            pred = model(x[idx], None if h is None else h[idx])
            loss = loss_fn(pred, y[idx])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(x))
    model.eval()
    with torch.no_grad():
        raw = ys.inverse_transform(model(xe, he).numpy().reshape(-1, 1)).ravel().astype(float)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite forecast")
    result = (raw, losses, sum(p.numel() for p in model.parameters()))
    return (*result, (model, xs, ys, ss)) if return_fitted else result

def metrics(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    if a.shape != p.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(p).all() or np.abs(a).sum() == 0:
        raise ValueError("Invalid scoring inputs")
    e = p-a
    return {"rows": len(a), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt(np.mean(e**2))),
            "wape_pct": float(100*np.abs(e).sum()/np.abs(a).sum()), "bias": float(e.mean())}

def calendar_baseline(rows, seq):
    origins = pd.to_datetime(rows["origin_period"])
    days = np.column_stack([(origins-pd.DateOffset(months=k)).dt.days_in_month.to_numpy() for k in (2, 1, 0)])
    return (seq[:, -3:]/days).mean(axis=1)*pd.to_datetime(rows["target_period"]).dt.days_in_month.to_numpy()

def run(repo, *, partition="validation", seed=SEED, epochs=EPOCHS):
    """Validation only by default; retrospective evaluation requires explicit opt-in."""
    if partition not in ("validation", "test"):
        raise ValueError("Unknown partition")
    repo = Path(repo).resolve()
    features, provenance = load_verified_features(repo)
    calendar, _ = load_accepted_m06(repo)
    split = assign_chronological_splits(features)
    columns = get_core_feature_columns()
    months = sorted(split.loc[split["split"].eq(partition), "target_period"].unique())
    expected = split.loc[split["split"].eq(partition) & split["evaluation_eligible"]]
    if not len(months) or not len(expected):
        raise ValueError("Empty evaluation partition")
    # Fail rather than silently alter the evaluation population.
    prepare_feature_matrix(expected)
    keys = ["org_code", "target_period"]
    outputs, curves, folds = [], [], []
    for month in months:
        fold = get_expanding_window_split(split, month)
        train = fold["train_df"].loc[fold["train_df"][columns].notna().all(axis=1)].reset_index(drop=True)
        ev = fold["eval_evaluable_df"].reset_index(drop=True)
        if train.empty or ev.empty or train["target_period"].max() > fold["latest_published_period"]:
            raise ValueError("Invalid publication-aware fold")
        X = prepare_feature_matrix(train).to_numpy()
        Xe = prepare_feature_matrix(ev).to_numpy()
        y = train[TARGET_COLUMN].to_numpy(dtype=float)
        ht, he = history_matrix(calendar, train), history_matrix(calendar, ev)
        base = ev[["org_code","origin_period","decision_date","target_period",TARGET_COLUMN]].rename(columns={TARGET_COLUMN:"actual"})
        for name in ("E01", "E01c", *MODELS):
            start = perf_counter()
            if name == "E01":
                raw, loss, params = ev["type1_origin"].to_numpy(float), [], 0
            elif name == "E01c":
                raw, loss, params = calendar_baseline(ev, he), [], 0
            else:
                raw, loss, params = fit_predict(name, X, y, Xe, ht, he, seed=seed, epochs=epochs)
            out = base.assign(model=name, raw_prediction=raw, prediction=np.maximum(raw,0), was_clipped=raw<0)
            outputs.append(out)
            folds.append({"model":name,"target_period":str(pd.Timestamp(month).date()),"train_rows":len(train),
                          "training_cutoff":str(fold["latest_published_period"].date()),"parameters":params,
                          "elapsed_seconds":perf_counter()-start})
            curves.extend({"model":name,"target_period":str(pd.Timestamp(month).date()),"epoch":i+1,"scaled_train_mae":v} for i,v in enumerate(loss))
    predictions = pd.concat(outputs, ignore_index=True)
    expected_keys = set(map(tuple, expected[keys].to_numpy()))
    for name, group in predictions.groupby("model"):
        if group.duplicated(keys).any() or set(map(tuple, group[keys].to_numpy())) != expected_keys:
            raise ValueError(f"Unmatched evaluation rows: {name}")
    scores = pd.DataFrame([{"model":name,**metrics(g.actual,g.prediction)} for name,g in predictions.groupby("model")])
    monthly = pd.DataFrame([{"model":name,"target_period":str(pd.Timestamp(month).date()),**metrics(g.actual,g.prediction)}
                            for (name,month),g in predictions.groupby(["model","target_period"])])
    dest = repo/"outputs"/"models"/"neural_forecasting"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True, exist_ok=False)
    for name, frame in {"predictions":predictions,"metrics":scores,"monthly_metrics":monthly,"training_curves":pd.DataFrame(curves),"folds":pd.DataFrame(folds)}.items():
        frame.to_csv(dest/f"{name}.csv", index=False)
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob("*.csv"))}
    metadata = {"stage":"N26","exploratory":True,"partition":partition,"seed":seed,"epochs":epochs,
                "batch_size":BATCH_SIZE,"optimiser":"AdamW","lr":0.001,"weight_decay":0.001,"loss":"scaled MAE",
                "sequence_months":SEQUENCE_LENGTH,"core_features":columns,"models":list(MODELS),
                "provenance":provenance,"python":platform.python_version(),"torch":str(torch.__version__),
                "numpy":np.__version__,"pandas":pd.__version__,"sha256":hashes,
                "limitation":"2026 previously examined; no independent holdout claim. Historical revisions remain."}
    (dest/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return dest, scores.sort_values("mae")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--retrospective",action="store_true",help="Explicitly evaluate 2026; not an untouched test")
    p.add_argument("--seed",type=int,default=SEED)
    args = p.parse_args()
    dest,scores = run(args.repo,partition="test" if args.retrospective else "validation",seed=args.seed)
    print(dest)
    print(scores.to_string(index=False))

if __name__ == "__main__":
    main()
