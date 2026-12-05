"""V1.4 retrospectively introduced calendar-adjusted statistical benchmarks.

RETROSPECTIVELY INTRODUCED (30 Nov 2026), after the 2025 validation and 2026
retrospective results of N17/N18 were known, in response to the V1.3 audit. They are
reported alongside, not instead of, the original E01 benchmark, and were not used
to select or tune any model.

* E01  latest published:            y_hat(T) = y(o)
* E01b calendar-adjusted latest:    y_hat(T) = y(o) / days(o) * days(T)
* E01c calendar-adjusted 3-month:   y_hat(T) = mean_k[ y(o-k) / days(o-k) ], k = 0,1,2, times days(T)

Every input is published by the decision date (o = T - 2); no parameter is estimated.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

BENCHMARKS = {
    "E01": "Latest published attendance (original benchmark)",
    "E01b": "Calendar-adjusted latest published attendance (retrospectively introduced)",
    "E01c": "Calendar-adjusted three-month average daily attendance (retrospectively introduced)",
}
RETROSPECTIVE = {"E01": False, "E01b": True, "E01c": True}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261130


def _days(period: pd.Series) -> pd.Series:
    return pd.to_datetime(period).dt.days_in_month.astype(float)


def predict(df: pd.DataFrame, benchmark: str) -> pd.Series:
    origin = pd.to_datetime(df.origin_period)
    target_days = _days(df.target_period)
    if benchmark == "E01":
        pred = df.type1_origin.astype(float)
    elif benchmark == "E01b":
        pred = df.type1_origin.astype(float) / _days(origin) * target_days
    elif benchmark == "E01c":
        rate = sum(df[col].astype(float) / _days(origin - pd.DateOffset(months=k))
                   for k, col in enumerate(("type1_origin", "type1_origin_lag_1", "type1_origin_lag_2"))) / 3
        pred = rate * target_days
    else:
        raise ValueError(f"Unknown benchmark {benchmark}")
    if not np.isfinite(pred.to_numpy(float)).all() or (pred < 0).any():
        raise ValueError(f"{benchmark}: non-finite or negative forecast (inputs incomplete)")
    return pred.rename("prediction")


def benchmark_predictions(population: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = population[["org_code", "origin_period", "target_period", "split", "actual",
                       "type1_origin_roll_mean_12"]].copy()
    for name in BENCHMARKS:
        rows.append(base.assign(experiment=name, model=name, prediction=predict(population, name).to_numpy(),
                                retrospectively_introduced=RETROSPECTIVE[name]))
    return pd.concat(rows, ignore_index=True)


def metrics(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    e = p - a
    return {"rows": int(len(a)), "mae": float(np.mean(np.abs(e))), "rmse": float(math.sqrt(np.mean(e ** 2))),
            "wape_pct": float(100 * np.sum(np.abs(e)) / np.sum(np.abs(a))), "bias": float(np.mean(e))}


def metric_table(predictions: pd.DataFrame, by=("split", "experiment", "model")) -> pd.DataFrame:
    by = list(by)
    rows = []
    for keys, g in predictions.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), "providers": int(g.org_code.nunique()), **metrics(g.actual, g.prediction)})
    return pd.DataFrame(rows)


def _provider_sums(frame: pd.DataFrame, a: str, b: str):
    """Per-provider sufficient statistics for paired metric differences."""
    wide = frame.pivot_table(index=["org_code", "target_period"], columns="experiment", values="prediction")
    actual = frame.drop_duplicates(["org_code", "target_period"]).set_index(["org_code", "target_period"]).actual
    wide = wide.join(actual)
    if wide[[a, b]].isna().any().any():
        raise ValueError("Unpaired rows in bootstrap comparison")
    ea, eb = wide[a] - wide.actual, wide[b] - wide.actual
    g = pd.DataFrame({"abs_a": ea.abs(), "abs_b": eb.abs(), "sq_a": ea ** 2, "sq_b": eb ** 2,
                      "err_a": ea, "err_b": eb, "actual": wide.actual.abs(), "n": 1.0}).groupby(level="org_code").sum()
    return g


def paired_provider_bootstrap(frame: pd.DataFrame, a: str, b: str, replicates: int = BOOTSTRAP_REPLICATES,
                              seed: int = BOOTSTRAP_SEED) -> dict:
    """Difference a - b in MAE, RMSE, WAPE and bias with providers resampled as blocks.

    Resampling whole providers keeps each provider's correlated months together.
    Negative MAE/RMSE/WAPE differences favour ``a``.
    """
    g = _provider_sums(frame, a, b)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=replicates).astype(float)
    def stats(w):
        n = w @ g.n.to_numpy()
        mae = (w @ g.abs_a.to_numpy() - w @ g.abs_b.to_numpy()) / n
        rmse = np.sqrt(w @ g.sq_a.to_numpy() / n) - np.sqrt(w @ g.sq_b.to_numpy() / n)
        wape = 100 * (w @ g.abs_a.to_numpy() - w @ g.abs_b.to_numpy()) / (w @ g.actual.to_numpy())
        bias = (w @ g.err_a.to_numpy() - w @ g.err_b.to_numpy()) / n
        return {"mae": mae, "rmse": rmse, "wape_pct": wape, "bias": bias}
    point = {k: float(v) for k, v in stats(np.ones(len(g))).items()}
    boot = stats(weights)
    out = {"model_a": a, "model_b": b, "providers": int(len(g)), "rows": int(g.n.sum()),
           "replicates": replicates, "seed": seed}
    for k, v in boot.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[f"{k}_diff"] = point[k]
        out[f"{k}_diff_ci_low"] = float(lo)
        out[f"{k}_diff_ci_high"] = float(hi)
    out["share_replicates_a_better_mae"] = float(np.mean(boot["mae"] < 0))
    out["mae_ci_excludes_zero"] = bool(out["mae_diff_ci_high"] < 0 or out["mae_diff_ci_low"] > 0)
    return out
