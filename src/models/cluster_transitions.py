"""N16: descriptive temporal transitions of the frozen N15 operational model."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json

import numpy as np
import pandas as pd

from src.models import cluster_selection as cs

N15_RUN = "20261129T211836Z_aef3e848"
N15_META_SHA = "e018c0b594248103e33a4ed2f090e71e576262adcf3ffedd6f1335c9a6f39edc"
N15_MODEL_SHA = "8c9564f517818702e0885a364a3a2e126734d6f3713391bfd4b72c94101524b8"
N15_FILES = {"candidate_review.csv", "eligible_profiles.csv", "selected_model.json"}
LABELS = {0: "Relatively stable demand", 1: "Higher demand variability"}
MONTHS = pd.date_range("2024-11-01", "2025-10-01", freq="MS")
KEY = ["org_code", "origin_period"]


def verify_selection(repo):
    """Verify pinned N15 and N14 bytes; never select the latest run."""
    root = Path(repo) / "outputs/unsupervised/selection" / N15_RUN
    path = root / "selection_metadata.json"
    if cs.sha256_file(path) != N15_META_SHA:
        raise ValueError("N15 metadata fingerprint mismatch")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (meta["schema_version"] != "1.0" or meta["decision_status"] != "research_selection_confirmed"
            or meta["test_used"] is not False or meta["source_n14_run"] != cs.N14_RUN
            or meta["source_n14_metadata_sha256"] != cs.N14_META_SHA
            or set(meta["sha256"]) != N15_FILES
            or meta["sha256"]["selected_model.json"] != N15_MODEL_SHA):
        raise ValueError("Unconfirmed or unexpected N15 handover")
    for name, digest in meta["sha256"].items():
        if cs.sha256_file(root / name) != digest:
            raise ValueError(f"N15 artefact fingerprint mismatch: {name}")
    decision = json.loads((root / "selected_model.json").read_text(encoding="utf-8"))
    if (decision["candidate"] != cs.LEAD or decision["decision_status"] != "research_selection_confirmed"
            or decision["test_used"] is not False or decision["scope"] != "development_and_2025_validation_only"
            or decision["source_n14_run"] != cs.N14_RUN
            or decision["source_n14_metadata_sha256"] != cs.N14_META_SHA
            or decision["labels"] != {str(k): v for k, v in LABELS.items()}):
        raise ValueError("Unexpected confirmed model")
    n14 = cs.verify_evaluation_run(repo)
    frozen = json.loads((n14["root"] / "frozen_candidates.json").read_text(encoding="utf-8"))
    if (decision["model"] != frozen[cs.LEAD]
            or decision["source_m06_sha256"] != n14["metadata"]["source_m06_sha256"]):
        raise ValueError("N15 frozen parameters or M06 provenance mismatch")
    review = pd.read_csv(root / "candidate_review.csv")
    if (review.candidate.duplicated().any() or set(review.candidate) != cs.CANDIDATES
            or not pd.api.types.is_bool_dtype(review.eligible_for_selection)
            or not review.loc[review.candidate.eq(cs.LEAD), "eligible_for_selection"].iloc[0]):
        raise ValueError("Selection review mismatch")
    return {"root": root, "metadata": meta, "decision": decision, "n14": n14}


def load_assignments(verified):
    root = verified["n14"]["root"]
    a = pd.read_csv(root / "validation_assignments.csv", dtype={"org_code": str})
    l = pd.read_csv(root / "validation_eligibility.csv", dtype={"org_code": str})
    return (a.loc[a.candidate.eq(cs.LEAD)].copy(), l.loc[l.candidate.eq(cs.LEAD)].copy())


def _normalise(frame):
    frame = frame.copy()
    frame["origin_period"] = pd.to_datetime(frame.origin_period, errors="raise")
    frame["target_period"] = pd.to_datetime(frame.target_period, errors="raise")
    if (frame.empty or frame[KEY].isna().any().any() or frame.duplicated(KEY).any()
            or not frame.origin_period.isin(MONTHS).all()
            or not frame.target_period.eq(frame.origin_period + pd.DateOffset(months=2)).all()):
        raise ValueError("Invalid or duplicate 2025 origin/target keys")
    if "candidate" in frame and not frame.candidate.eq(cs.LEAD).all():
        raise ValueError("Unexpected assignment candidate")
    return frame


def calendar_panel(assignments, eligibility, distance_p95):
    """Explicitly retain eligible, excluded and unlisted provider-months.

    The universe is codes appearing in the N14 eligibility ledger, not all
    NHS providers. Unlisted months are unknown, not inferred provider closure.
    """
    a, l = _normalise(assignments), _normalise(eligibility)
    if not pd.api.types.is_bool_dtype(l.included) or l.included.isna().any():
        raise ValueError("Invalid inclusion ledger")
    if set(map(tuple, a[KEY].to_numpy())) != set(map(tuple, l.loc[l.included, KEY].to_numpy())):
        raise ValueError("Assignment and inclusion ledger mismatch")
    if not a.cluster.isin([0, 1]).all():
        raise ValueError("Unexpected cluster ID")
    if (not np.isfinite(a[["distance", "margin"]].to_numpy(dtype=float)).all()
            or (a[["distance", "margin"]] < 0).any().any()
            or not pd.api.types.is_bool_dtype(a.outside_development_p95)):
        raise ValueError("Invalid distance diagnostics")
    limits = np.asarray(distance_p95, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Invalid frozen envelope")
    # CSV rounding can alter a comparison exactly at a threshold.
    diff = a.distance.to_numpy() - limits[a.cluster.to_numpy(dtype=int)]
    mismatch = (diff > 0) != a.outside_development_p95.to_numpy()
    if (mismatch & ~np.isclose(diff, 0, atol=1e-12, rtol=0)).any():
        raise ValueError("Distance-envelope diagnostic mismatch")
    grid = pd.MultiIndex.from_product([sorted(l.org_code.unique()), MONTHS], names=KEY).to_frame(index=False)
    grid = grid.merge(l[KEY + ["included"]], on=KEY, how="left", validate="one_to_one")
    grid = grid.merge(a[KEY + ["cluster", "distance", "margin", "outside_development_p95"]],
                      on=KEY, how="left", validate="one_to_one")
    grid["cluster"] = grid.cluster.astype("Int64")
    grid["outside_development_p95"] = grid.outside_development_p95.astype("boolean")
    grid["status"] = np.where(grid.cluster.notna(), "assigned",
                              np.where(grid.included.notna(), "excluded", "unlisted"))
    grid["target_period"] = grid.origin_period + pd.DateOffset(months=2)
    grid["operational_label"] = grid.cluster.map(LABELS)
    return grid.drop(columns="included").sort_values(KEY).reset_index(drop=True)


def transition_pairs(panel):
    """Use adjacent calendar months only; missing endpoints never become states."""
    p = panel.sort_values(KEY).copy()
    group = p.groupby("org_code", sort=False)
    for col in ("origin_period", "target_period", "cluster", "status", "margin", "outside_development_p95"):
        p[f"from_{col}"] = group[col].shift(1)
    p = p[p.from_origin_period.notna()].copy()
    if not p.origin_period.eq(p.from_origin_period + pd.DateOffset(months=1)).all():
        raise ValueError("Nonconsecutive calendar grid")
    p = p.rename(columns={c: f"to_{c}" for c in ("origin_period", "target_period", "cluster", "status", "margin", "outside_development_p95")})
    p["comparable"] = p.from_cluster.notna() & p.to_cluster.notna()
    p["changed"] = (p.from_cluster != p.to_cluster).where(p.comparable).astype("boolean")
    p["either_outside_envelope"] = (p.from_outside_development_p95 | p.to_outside_development_p95).where(p.comparable)
    p["min_endpoint_margin"] = p[["from_margin", "to_margin"]].min(axis=1).where(p.comparable)
    columns = ["org_code", "from_origin_period", "to_origin_period", "from_target_period", "to_target_period",
               "from_status", "to_status", "from_cluster", "to_cluster", "comparable", "changed",
               "from_margin", "to_margin", "min_endpoint_margin", "either_outside_envelope"]
    return p[columns].reset_index(drop=True)


def transition_matrix(pairs):
    observed = pairs[pairs.comparable]
    rows = []
    for start in LABELS:
        group = observed[observed.from_cluster.eq(start)]
        for end in LABELS:
            subset = group[group.to_cluster.eq(end)]
            rows.append({"from_cluster": start, "to_cluster": end,
                         "pairs": len(subset), "from_total": len(group),
                         "conditional_share": len(subset)/len(group) if len(group) else np.nan,
                         "providers": subset.org_code.nunique(),
                         "either_outside_share": subset.either_outside_envelope.mean() if len(subset) else np.nan,
                         "median_min_margin": subset.min_endpoint_margin.median() if len(subset) else np.nan})
    return pd.DataFrame(rows)


def residence_spells(panel):
    """Observed consecutive same-state spells; gaps and boundaries censor spells."""
    rows = []
    for code, group in panel.sort_values(KEY).groupby("org_code", sort=False):
        g = group.reset_index(drop=True)
        i = 0
        while i < len(g):
            if pd.isna(g.loc[i, "cluster"]):
                i += 1
                continue
            start = i
            state = int(g.loc[i, "cluster"])
            while i + 1 < len(g) and pd.notna(g.loc[i+1, "cluster"]) and int(g.loc[i+1, "cluster"]) == state:
                i += 1
            end = i
            left = "window_start" if start == 0 else ("gap" if pd.isna(g.loc[start-1, "cluster"]) else "observed_transition")
            right = "window_end" if end == len(g)-1 else ("gap" if pd.isna(g.loc[end+1, "cluster"]) else "observed_transition")
            rows.append({"org_code": code, "cluster": state,
                         "start_target_period": g.loc[start, "target_period"],
                         "end_target_period": g.loc[end, "target_period"],
                         "observed_months": end-start+1, "left_boundary": left, "right_boundary": right,
                         "complete_spell": left == right == "observed_transition"})
            i += 1
    return pd.DataFrame(rows)


def analyse(panel):
    pairs = transition_pairs(panel)
    matrix = transition_matrix(pairs)
    spells = residence_spells(panel)
    if int(spells.observed_months.sum()) != int(panel.cluster.notna().sum()):
        raise ValueError("Spell reconciliation failed")
    months = []
    for month, g in panel.groupby("target_period"):
        a = g[g.cluster.notna()]
        outgoing = pairs[pairs.to_target_period.eq(month)]
        comparable = outgoing[outgoing.comparable]
        months.append({"target_period": month, "ledger_providers": len(g),
                       "assigned": len(a), "excluded": int(g.status.eq("excluded").sum()),
                       "unlisted": int(g.status.eq("unlisted").sum()),
                       "stable": int(a.cluster.eq(0).sum()), "variable": int(a.cluster.eq(1).sum()),
                       "variable_share": float(a.cluster.eq(1).mean()) if len(a) else np.nan,
                       "possible_pairs": len(outgoing), "comparable_pairs": len(comparable),
                       "changed_pairs": int(comparable.changed.sum()),
                       "change_share": float(comparable.changed.mean()) if len(comparable) else np.nan})
    providers = []
    for code, g in panel.groupby("org_code"):
        q = pairs[pairs.org_code.eq(code)]
        comparable = q[q.comparable]
        providers.append({"org_code": code, "assigned_months": int(g.cluster.notna().sum()),
                          "stable_months": int(g.cluster.eq(0).sum()), "variable_months": int(g.cluster.eq(1).sum()),
                          "excluded_months": int(g.status.eq("excluded").sum()),
                          "unlisted_months": int(g.status.eq("unlisted").sum()),
                          "comparable_pairs": len(comparable), "changed_pairs": int(comparable.changed.sum()),
                          "stable_to_variable": int((comparable.from_cluster.eq(0)&comparable.to_cluster.eq(1)).sum()),
                          "variable_to_stable": int((comparable.from_cluster.eq(1)&comparable.to_cluster.eq(0)).sum())})
    monthly = pd.DataFrame(months)
    provider_summary = pd.DataFrame(providers)
    if int(matrix.pairs.sum()) != int(pairs.comparable.sum()) or int(provider_summary.changed_pairs.sum()) != int(pairs.changed.sum()):
        raise ValueError("Transition reconciliation failed")
    return {"calendar_panel": panel, "transition_pairs": pairs, "transition_matrix": matrix,
            "residence_spells": spells, "monthly_summary": monthly, "provider_summary": provider_summary}


def export_results(repo, tables):
    dest = Path(repo) / "outputs/unsupervised/transitions" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    dest.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(dest / f"{name}.csv", index=False)
    meta = {"schema_version": "1.0", "source_n15_run": N15_RUN,
            "source_n15_metadata_sha256": N15_META_SHA, "source_selected_model_sha256": N15_MODEL_SHA,
            "source_n14_run": cs.N14_RUN, "source_n14_metadata_sha256": cs.N14_META_SHA,
            "scope": "target_year_2025_only", "test_used": False,
            "transition_rule": "consecutive assigned provider-origin months only",
            "module_sha256": cs.sha256_file(__file__),
            "sha256": {p.name: cs.sha256_file(p) for p in sorted(dest.iterdir())}}
    (dest / "transition_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dest
