"""N24 (V1.4): exploratory investigation of prediction-interval reliability.

Separate from, and not replacing, the frozen N19 diagnostics. Four split-conformal
calibrations of the same point forecasts are compared:

* ``fixed_absolute``  |y - y_hat|, one half-width per model (the N19 method);
* ``relative``        |y - y_hat| / y_hat, bounds y_hat * (1 -/+ q);
* ``log``             |log y - log y_hat|, bounds y_hat * exp(-/+ q) (asymmetric);
* ``size_binned``     |y - y_hat| within provider-size terciles (Mondrian conformal).

Selection protocol (declared before any 2026 interval was computed):
development calibration Jan-Jun 2025, development evaluation Jul-Nov 2025. The method
with the smallest worst-case absolute coverage error across size fifths and both levels
on the development window is labelled ``development_preferred``; ties are broken by mean
relative width at 80%. The 2026 retrospective results are then reported for *all*
methods; no method is chosen or re-chosen on 2026 performance.

Provider size = trailing 12-month mean Type 1 attendance at the forecast origin
(known at the decision date). Size bands are fixed from the calibration pool.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

LEVELS = (0.80, 0.95)
METHODS = ("fixed_absolute", "relative", "log", "size_binned")
CAL_START, CAL_END = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-11-01")   # N19 pool (Dec 2025 unpublished)
DEV_CAL = (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-06-01"))
DEV_EVAL = (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-11-01"))
SIZE_COL = "type1_origin_roll_mean_12"
SELECTION_CRITERION = ("min over methods of max_{size fifth, level} |coverage - nominal| on Jul-Nov 2025; "
                       "tie-break: mean relative width at 80%")


def _rank(n: int, level: float) -> int:
    r = math.ceil((n + 1) * level)
    if r > n:
        raise ValueError("Calibration sample too small for the requested level")
    return r


def _quantile(values: np.ndarray, level: float) -> float:
    v = np.sort(np.asarray(values, float))
    if not np.isfinite(v).all():
        raise ValueError("Non-finite calibration score")
    return float(v[_rank(len(v), level) - 1])


def size_edges(sizes: pd.Series, bins: int) -> np.ndarray:
    edges = np.quantile(np.asarray(sizes, float), np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def assign_band(sizes: pd.Series, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, np.asarray(sizes, float), side="right") - 1, 0, len(edges) - 2)


def calibrate(pool: pd.DataFrame, method: str, level: float, tercile_edges: np.ndarray | None = None) -> dict:
    """Return the calibrated score(s) for one method/level from a residual pool."""
    y, p = pool.actual.to_numpy(float), pool.prediction.to_numpy(float)
    if method == "fixed_absolute":
        return {"q": _quantile(np.abs(y - p), level), "n": len(y)}
    if method == "relative":
        if (p <= 0).any():
            raise ValueError("Relative scores need positive forecasts")
        return {"q": _quantile(np.abs(y - p) / p, level), "n": len(y)}
    if method == "log":
        if (p <= 0).any() or (y <= 0).any():
            raise ValueError("Log scores need positive forecasts and outcomes")
        return {"q": _quantile(np.abs(np.log(y) - np.log(p)), level), "n": len(y)}
    if method == "size_binned":
        band = assign_band(pool[SIZE_COL], tercile_edges)
        return {"q_by_band": {int(b): _quantile(np.abs(y - p)[band == b], level) for b in range(len(tercile_edges) - 1)},
                "n_by_band": {int(b): int((band == b).sum()) for b in range(len(tercile_edges) - 1)}}
    raise ValueError(f"Unknown method {method}")


def apply(frame: pd.DataFrame, method: str, level: float, cal: dict, tercile_edges: np.ndarray | None = None) -> pd.DataFrame:
    """Bounds computed from forecasts only; outcomes are joined afterwards for scoring."""
    p = frame.prediction.to_numpy(float)
    if method == "fixed_absolute":
        lo, hi = np.maximum(0, p - cal["q"]), p + cal["q"]
    elif method == "relative":
        lo, hi = np.maximum(0, p * (1 - cal["q"])), p * (1 + cal["q"])
    elif method == "log":
        lo, hi = p * math.exp(-cal["q"]), p * math.exp(cal["q"])
    elif method == "size_binned":
        q = np.array([cal["q_by_band"][int(b)] for b in assign_band(frame[SIZE_COL], tercile_edges)])
        lo, hi = np.maximum(0, p - q), p + q
    else:
        raise ValueError(method)
    out = frame.copy()
    out["method"], out["level"], out["lower"], out["upper"] = method, level, lo, hi
    y = out.actual.to_numpy(float)
    out["width"] = hi - lo
    out["relative_width_pct"] = 100 * out.width / out.prediction
    out["covered"] = (y >= lo) & (y <= hi)
    out["below"], out["above"] = y < lo, y > hi
    alpha = 1 - level
    out["interval_score"] = out.width + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return out


def build_intervals(calibration_pool: pd.DataFrame, evaluation: pd.DataFrame, fifth_edges: np.ndarray) -> pd.DataFrame:
    """All methods x levels for every experiment present in both frames."""
    tercile_edges = size_edges(calibration_pool[SIZE_COL], 3)
    rows = []
    for exp, pool in calibration_pool.groupby("experiment"):
        target = evaluation.loc[evaluation.experiment.eq(exp)]
        if target.empty:
            continue
        for method in METHODS:
            for level in LEVELS:
                cal = calibrate(pool, method, level, tercile_edges)
                rows.append(apply(target, method, level, cal, tercile_edges))
    out = pd.concat(rows, ignore_index=True)
    out["size_fifth"] = assign_band(out[SIZE_COL], fifth_edges) + 1
    return out


def summarise(intervals: pd.DataFrame, by=()) -> pd.DataFrame:
    cols = ["experiment", "method", "level", *by]
    rows = []
    for keys, g in intervals.groupby(cols, sort=True):
        rows.append({**dict(zip(cols, keys)), "rows": len(g), "providers": g.org_code.nunique(),
                     "coverage": float(g.covered.mean()), "coverage_error": float(g.covered.mean() - g.level.iloc[0]),
                     "below_share": float(g.below.mean()), "above_share": float(g.above.mean()),
                     "mean_width": float(g.width.mean()), "mean_relative_width_pct": float(g.relative_width_pct.mean()),
                     "median_relative_width_pct": float(g.relative_width_pct.median()),
                     "mean_interval_score": float(g.interval_score.mean())})
    return pd.DataFrame(rows)


def development_selection(validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-2026 method preference using only 2025 data (calibrate Jan-Jun, evaluate Jul-Nov)."""
    cal = validation.loc[validation.target_period.between(*DEV_CAL)]
    ev = validation.loc[validation.target_period.between(*DEV_EVAL)]
    fifths = size_edges(cal[SIZE_COL], 5)
    iv = build_intervals(cal, ev, fifths)
    by_size = summarise(iv, ("size_fifth",))
    worst = (by_size.assign(abs_err=by_size.coverage_error.abs())
             .groupby(["experiment", "method"]).abs_err.max().rename("worst_size_coverage_error").reset_index())
    width = summarise(iv).query("level == 0.8")[["experiment", "method", "mean_relative_width_pct"]]
    table = worst.merge(width, on=["experiment", "method"]).sort_values(
        ["experiment", "worst_size_coverage_error", "mean_relative_width_pct"])
    table["development_preferred"] = ~table.duplicated("experiment")
    return table.reset_index(drop=True), by_size


def envelope_size_association(frame: pd.DataFrame) -> dict:
    """Is outside-envelope status associated with provider size? (requires archived N18 geometry)."""
    from scipy.stats import mannwhitneyu
    rows = frame.drop_duplicates(["org_code", "target_period"])
    out_size = rows.loc[rows.cluster_outside_envelope.astype(bool), SIZE_COL]
    in_size = rows.loc[~rows.cluster_outside_envelope.astype(bool), SIZE_COL]
    if out_size.empty or in_size.empty:
        return {"status": "insufficient_groups"}
    u_stat, p_value = mannwhitneyu(out_size, in_size, alternative="two-sided")
    return {"outside_rows": int(len(out_size)), "inside_rows": int(len(in_size)),
            "outside_providers": int(rows.loc[rows.cluster_outside_envelope.astype(bool)].org_code.nunique()),
            "median_size_outside": float(out_size.median()), "median_size_inside": float(in_size.median()),
            "auc_size_predicts_outside": float(u_stat / (len(out_size) * len(in_size))),
            "mann_whitney_p": float(p_value)}


def size_matched_comparison(intervals: pd.DataFrame) -> pd.DataFrame:
    """MAE, WAPE and coverage inside vs outside the envelope within size fifths (requires geometry)."""
    rows = []
    for keys, g in intervals.groupby(["experiment", "method", "level", "size_fifth", "cluster_outside_envelope"]):
        e = g.prediction - g.actual
        rows.append({**dict(zip(["experiment", "method", "level", "size_fifth", "outside_envelope"], keys)),
                     "rows": len(g), "mae": float(e.abs().mean()),
                     "wape_pct": float(100 * e.abs().sum() / g.actual.abs().sum()), "coverage": float(g.covered.mean())})
    return pd.DataFrame(rows)
