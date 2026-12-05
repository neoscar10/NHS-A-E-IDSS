"""N25 (V1.4): population-level evaluation of the unchanged N21/N22 rules.

The existing rule base is executed, without modification, on every scored 2026
retrospective provider-month (1,086) under explicit, documented planning assumptions.

Information separation
----------------------
The inference engine receives only decision-time information: the forecast, its
intervals, and assumptions derived from data published before the decision date
(the same-month-last-year actual, T-12). Observed 2026 outcomes are held in a separate
table and joined to the engine's outputs only after inference, for scoring.

Hypothetical capacity
---------------------
NHS capacity data are not used or available. Capacity scenarios are synthetic
(``capacity = T-12 actual x (1 + g)``). Outcome comparisons against them are
hypothetical planning analyses, not real NHS operational outcomes.

Operational-profile facts (R04, R07, R08) need the archived frozen clustering outputs.
Without them those facts are passed as unknown, so those rules evaluate to unknown and
R15 cannot fire; this is reported rather than imputed.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src.models import inference_engine as ie
from src.models.scenario_engine import PlanningAssumptions

RULES = [f"R{i:02d}" for i in range(1, 16)]
CAPACITY_RULES = ("R11", "R12", "R13", "R14")
PRIMARY = {"capacity_growth": 0.02, "demand_tolerance_pct": 5.0, "width_tolerance_pct": 10.0}
WIDTH_TOLERANCES = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
DEMAND_TOLERANCES = (0.0, 5.0, 10.0, 15.0)
CAPACITY_GROWTH = (-0.05, 0.0, 0.02, 0.05, 0.10)
LEVELS = (0.80, 0.95)


def decision_records(intervals: pd.DataFrame) -> pd.DataFrame:
    """One decision-time record per experiment/provider-month; contains no outcome column."""
    wide = intervals.pivot_table(index=["experiment", "org_code", "origin_period", "target_period", "prediction",
                                        "reference_t12", "size_fifth"],
                                 columns="level", values=["lower", "upper"]).reset_index()
    wide.columns = [f"{c[0]}_{round(100 * c[1])}" if isinstance(c, tuple) and c[1] != "" else
                    (c[0] if isinstance(c, tuple) else c) for c in wide.columns]
    return wide


def _record(row) -> dict:
    target = pd.Timestamp(row.target_period)
    return {"org_code": row.org_code, "target_period": target.date().isoformat(),
            "origin_period": pd.Timestamp(row.origin_period).date().isoformat(),
            "decision_date": (target - pd.Timedelta(days=1)).date().isoformat(),
            "mode": "retrospective", "experiment": row.experiment, "status": "available",
            "prediction": float(row.prediction),
            "prediction_intervals": [{"nominal_level": lvl, "lower": float(getattr(row, f"lower_{round(100 * lvl)}")),
                                      "upper": float(getattr(row, f"upper_{round(100 * lvl)}"))} for lvl in LEVELS],
            "operational_profile": {}}


def scenario(level: float, row, capacity_growth: float, demand_tol: float, width_tol: float) -> PlanningAssumptions:
    ref = float(row.reference_t12)
    return PlanningAssumptions(selected_level=level,
                               demand_review_requested=True, historical_reference=ref, reference_comparable=True,
                               demand_tolerance_pct=demand_tol,
                               width_review_requested=True, width_tolerance_pct=width_tol,
                               capacity_review_requested=True, assumed_capacity=ref * (1 + capacity_growth),
                               capacity_comparable=True)


def run_engine(knowledge: dict, records: pd.DataFrame, settings: list[dict]) -> pd.DataFrame:
    """Execute N22 on each record x setting. Returns one row per execution with rule states."""
    out = []
    for row in records.itertuples(index=False):
        record = _record(row)
        if "actual" in record:
            raise AssertionError("Outcome leaked into decision-time record")
        for s in settings:
            a = scenario(s["level"], row, s["capacity_growth"], s["demand_tolerance_pct"], s["width_tolerance_pct"])
            facts, issues, arithmetic = ie._build_facts(record, a, verified=True, archived_previous=None,
                                                        archived_cutoff_verified=True)
            result = ie._infer(knowledge, facts, issues, arithmetic)
            states = {t["rule_id"]: t["status"] for t in result["inference_trace"]}
            out.append({"experiment": row.experiment, "org_code": row.org_code, "target_period": row.target_period,
                        "size_fifth": row.size_fifth, "prediction": float(row.prediction), **s, "status": result["status"],
                        "assumed_capacity": a.assumed_capacity,
                        "selected_lower": facts["lower"], "selected_upper": facts["upper"],
                        "relative_width_pct": facts.get("relative_width_pct"),
                        "demand_change_pct": facts.get("demand_change_pct"),
                        "triggered": ",".join(result["triggered_rule_ids"]),
                        "actions": ",".join(r["action_id"] for r in result["recommendations"]),
                        **{f"{r}_state": states[r] for r in RULES}})
    return pd.DataFrame(out)


def settings_grid() -> list[dict]:
    base = [{"scenario": "primary", "level": lvl, **PRIMARY} for lvl in LEVELS]
    grid = []
    for lvl in LEVELS:
        grid += [{"scenario": f"width_{w:g}", "level": lvl, **{**PRIMARY, "width_tolerance_pct": w}} for w in WIDTH_TOLERANCES]
        grid += [{"scenario": f"demand_{d:g}", "level": lvl, **{**PRIMARY, "demand_tolerance_pct": d}} for d in DEMAND_TOLERANCES]
        grid += [{"scenario": f"capacity_{g:+.2f}", "level": lvl, **{**PRIMARY, "capacity_growth": g}} for g in CAPACITY_GROWTH]
    seen, unique = set(), []
    for s in base + grid:  # primary duplicates one member of each sweep; keep one execution per setting
        key = (s["level"], s["capacity_growth"], s["demand_tolerance_pct"], s["width_tolerance_pct"])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def expand(runs: pd.DataFrame) -> pd.DataFrame:
    """Attach every scenario label to the matching execution (an execution can serve several sweeps)."""
    rows = []
    key = ["level", "capacity_growth", "demand_tolerance_pct", "width_tolerance_pct"]
    labels = []
    for lvl in LEVELS:
        labels.append({"scenario": "primary", "level": lvl, **PRIMARY})
        labels += [{"scenario": f"width_{w:g}", "level": lvl, **{**PRIMARY, "width_tolerance_pct": w}} for w in WIDTH_TOLERANCES]
        labels += [{"scenario": f"demand_{d:g}", "level": lvl, **{**PRIMARY, "demand_tolerance_pct": d}} for d in DEMAND_TOLERANCES]
        labels += [{"scenario": f"capacity_{g:+.2f}", "level": lvl, **{**PRIMARY, "capacity_growth": g}} for g in CAPACITY_GROWTH]
    lab = pd.DataFrame(labels)
    return runs.drop(columns=["scenario"]).merge(lab, on=key, how="inner")


def activation(runs: pd.DataFrame, by=()) -> pd.DataFrame:
    cols = ["experiment", "scenario", "level", *by]
    rows = []
    for keys, g in runs.groupby(cols, sort=True):
        row = {**dict(zip(cols, keys)), "executions": len(g)}
        for r in RULES:
            st = g[f"{r}_state"]
            row[f"{r}_triggered_pct"] = float(100 * st.eq("triggered").mean())
            row[f"{r}_unknown_pct"] = float(100 * st.eq("unknown").mean())
        row["status_review_incomplete_pct"] = float(100 * g.status.eq("review_incomplete").mean())
        row["status_advisory_pct"] = float(100 * g.status.eq("advisory").mean())
        row["status_blocked_pct"] = float(100 * g.status.eq("blocked").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def r05_usefulness(runs: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Does R05 firing identify forecasts that actually missed, beyond flagging small trusts?"""
    d = runs.loc[runs.scenario.str.startswith("width_")].merge(outcomes, on=["org_code", "target_period"], validate="many_to_one")
    d["missed"] = (d.actual < d.selected_lower) | (d.actual > d.selected_upper)
    d["abs_pct_error"] = 100 * (d.prediction - d.actual).abs() / d.actual
    rows = []
    for keys, g in d.groupby(["experiment", "level", "width_tolerance_pct"]):
        fired = g.R05_state.eq("triggered")
        row = dict(zip(["experiment", "level", "width_tolerance_pct"], keys))
        row.update(executions=len(g), r05_fired_pct=float(100 * fired.mean()),
                   miss_rate_fired_pct=float(100 * g.missed[fired].mean()) if fired.any() else np.nan,
                   miss_rate_not_fired_pct=float(100 * g.missed[~fired].mean()) if (~fired).any() else np.nan,
                   mape_fired=float(g.abs_pct_error[fired].mean()) if fired.any() else np.nan,
                   mape_not_fired=float(g.abs_pct_error[~fired].mean()) if (~fired).any() else np.nan)
        for q in range(1, 6):
            in_q = g.size_fifth.eq(q)
            row[f"fired_pct_size_fifth_{q}"] = float(100 * fired[in_q].mean()) if in_q.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def capacity_outcomes(runs: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Hypothetical-capacity hit rates for R11-R14 (actual vs assumed capacity, joined after inference)."""
    d = runs.loc[runs.scenario.str.startswith("capacity_") | runs.scenario.eq("primary")].drop_duplicates(
        ["experiment", "org_code", "target_period", "level", "capacity_growth", "demand_tolerance_pct", "width_tolerance_pct"])
    d = d.merge(outcomes, on=["org_code", "target_period"], validate="many_to_one")
    d["capacity_exceeded"] = d.actual > d.assumed_capacity
    d["capacity_rule"] = None
    for r in CAPACITY_RULES:
        d.loc[d[f"{r}_state"].eq("triggered"), "capacity_rule"] = r
    rows = []
    for keys, g in d.groupby(["experiment", "level", "capacity_growth", "capacity_rule"], dropna=False):
        rows.append({**dict(zip(["experiment", "level", "capacity_growth", "capacity_rule"], keys)),
                     "executions": len(g), "share_of_population_pct": np.nan,
                     "actual_exceeded_capacity_pct": float(100 * g.capacity_exceeded.mean()),
                     "mean_excess_pct_when_exceeded": float((100 * (g.actual - g.assumed_capacity) / g.assumed_capacity)[g.capacity_exceeded].mean())
                     if g.capacity_exceeded.any() else np.nan})
    out = pd.DataFrame(rows)
    totals = out.groupby(["experiment", "level", "capacity_growth"]).executions.transform("sum")
    out["share_of_population_pct"] = 100 * out.executions / totals
    out["false_reassurance"] = out.capacity_rule.eq("R14")
    return out


def false_reassurance_by_size(runs: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    d = runs.loc[runs.scenario.eq("primary")].merge(outcomes, on=["org_code", "target_period"], validate="many_to_one")
    d = d.loc[d.R14_state.eq("triggered")]
    if d.empty:
        return pd.DataFrame()
    d["exceeded"] = d.actual > d.assumed_capacity
    return (d.groupby(["experiment", "level", "size_fifth"])
             .agg(r14_executions=("exceeded", "size"), exceeded_pct=("exceeded", lambda s: float(100 * s.mean())))
             .reset_index())


def redundancy(runs: pd.DataFrame) -> pd.DataFrame:
    d = runs.loc[runs.scenario.eq("primary")]
    rows = []
    for (exp, lvl), g in d.groupby(["experiment", "level"]):
        trig = {r: g[f"{r}_state"].eq("triggered") for r in RULES}
        for a, b in combinations(RULES, 2):
            both = int((trig[a] & trig[b]).sum())
            either = int((trig[a] | trig[b]).sum())
            if both:
                rows.append({"experiment": exp, "level": lvl, "rule_a": a, "rule_b": b, "co_triggered": both,
                             "jaccard": both / either, "a_given_b_pct": 100 * both / int(trig[b].sum()),
                             "b_given_a_pct": 100 * both / int(trig[a].sum())})
    return pd.DataFrame(rows)


def action_summary(runs: pd.DataFrame) -> pd.DataFrame:
    d = runs.loc[runs.scenario.eq("primary")].copy()
    d["rules_triggered"] = d.triggered.str.split(",").apply(lambda x: len([v for v in x if v]))
    d["actions_shown"] = d.actions.str.split(",").apply(lambda x: len([v for v in x if v]))
    return (d.groupby(["experiment", "level"])
             .agg(executions=("rules_triggered", "size"), mean_rules=("rules_triggered", "mean"),
                  mean_actions=("actions_shown", "mean"),
                  consolidated_pct=("rules_triggered", lambda s: float(100 * (s > d.loc[s.index, "actions_shown"]).mean())))
             .reset_index())
