"""N15: audited model selection, raw-unit interpretation and frozen handover."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import hashlib
import json

import numpy as np
import pandas as pd

N14_RUN = "20261129T174106Z_3877866b"
N14_META_SHA = "4d485c0c0728d7f781a6d912d38ed5e2b6215be18822d1fd024901c5feb5e982"
LEAD = "FS03-R_native_P03__k2__kmeans"
ALTERNATIVE = "FS03-R_native_P02__k2__kmeans"
EXPECTED = {f"{name}.csv" for name in (
    "balance", "candidate_summary", "individual_silhouettes", "monthly_clusters",
    "monthly_coverage", "profiles", "stability", "validation_assignments",
    "validation_eligibility")} | {"frozen_candidates.json"}
CANDIDATES = {f"FS03-R_native_{method}__k{k}__{algorithm}"
              for method, k in (("P03", 2), ("P03", 3), ("P01", 2), ("P02", 2))
              for algorithm in ("kmeans", "ward", "average")}
FEATURES = ("mean_daily_attendance_12m", "attendance_cv_12m",
            "recent_demand_ratio", "admission_rate_12m")
GATES = ("coverage", "stability", "repeats", "agreement", "distance",
         "development_size", "validation_size")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_evaluation_run(repo):
    root = Path(repo) / "outputs/unsupervised/evaluation" / N14_RUN
    path = root / "evaluation_metadata.json"
    if sha256_file(path) != N14_META_SHA:
        raise ValueError("N14 metadata fingerprint mismatch")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (meta["scope"] != "development_and_2025_validation_only"
            or meta["test_used"] is not False or meta["target_year"] != 2025
            or meta["development_end"] != "2024-09-01"
            or meta["validation_origin_start"] != "2024-11-01"
            or meta["validation_origin_end"] != "2025-10-01"
            or meta["selection_status"] != "human_review_pending"
            or meta["provisional_lead"] != LEAD):
        raise ValueError("Unexpected N14 scope or status")
    if set(meta["sha256"]) != EXPECTED:
        raise ValueError("N14 artefact inventory mismatch")
    for name, digest in meta["sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"N14 evidence fingerprint mismatch: {name}")
    return {"root": root, "run_id": N14_RUN, "metadata": meta,
            "verified_files": len(EXPECTED)}


def reconstruct_review_gates(verified):
    """Recompute balance, omitted-block ARI, coverage and envelope rates.

    Proxy agreement comes from the verified N14 summary; this is an audit,
    not a refit or independent replication of N14.
    """
    root, meta = verified["root"], verified["metadata"]
    g = meta["review_gates"]
    s = pd.read_csv(root / "candidate_summary.csv")
    b = pd.read_csv(root / "balance.csv")
    t = pd.read_csv(root / "stability.csv")
    a = pd.read_csv(root / "validation_assignments.csv", dtype={"org_code": str})
    l = pd.read_csv(root / "validation_eligibility.csv", dtype={"org_code": str})
    if s.candidate.duplicated().any() or set(s.candidate) != CANDIDATES:
        raise ValueError("Candidate inventory mismatch")
    for frame in (b, t, a, l):
        if set(frame.candidate) != CANDIDATES:
            raise ValueError("Candidate evidence mismatch")
    for frame in (a, l):
        keys = ["candidate", "org_code", "origin_period"]
        origin = pd.to_datetime(frame.origin_period, errors="raise")
        target = pd.to_datetime(frame.target_period, errors="raise")
        if (frame[keys].isna().any().any() or frame.duplicated(keys).any()
                or not origin.between("2024-11-01", "2025-10-01").all()
                or not target.eq(origin + pd.DateOffset(months=2)).all()
                or not target.dt.year.eq(2025).all()):
            raise ValueError("Invalid 2025 assignment or eligibility keys")
    if b.duplicated(["candidate", "split", "cluster"]).any() or t.duplicated(["candidate", "repeat"]).any():
        raise ValueError("Duplicate balance or stability keys")
    if set(b.split) != {"development", "validation"}:
        raise ValueError("Invalid split inventory")
    for frame, col in ((l, "included"), (a, "outside_development_p95"),
                       (t, "omitted_informative"), (s, "passes_review_gate")):
        if not pd.api.types.is_bool_dtype(frame[col]) or frame[col].isna().any():
            raise ValueError(f"Invalid Boolean evidence: {col}")
    records = []
    for row in s.itertuples(index=False):
        cid = row.candidate
        k = int(row.k)
        if cid != f"{row.configuration}__k{k}__{row.algorithm}":
            raise ValueError("Candidate identity mismatch")
        bal = b[b.candidate.eq(cid)]
        ar = t[t.candidate.eq(cid)]
        ass = a[a.candidate.eq(cid)]
        led = l[l.candidate.eq(cid)]
        if set(ar.repeat) != set(range(1, meta["stability_repeats"] + 1)):
            raise ValueError("Stability repetition inventory mismatch")
        informative = ar.omitted_proxy_ari.notna()
        if (not informative.eq(ar.omitted_informative).all()
                or not ar.loc[informative, "omitted_proxy_ari"].between(-1, 1).all()):
            raise ValueError("Invalid omitted-provider ARI evidence")
        median = ar.omitted_proxy_ari.median()
        count = int(informative.sum())
        key = ["org_code", "origin_period"]
        if set(map(tuple, ass[key].to_numpy())) != set(map(tuple, led.loc[led.included, key].to_numpy())):
            raise ValueError("Assignment and eligibility mismatch")
        if not set(ass.cluster).issubset(set(range(k))):
            raise ValueError("Unknown cluster ID")
        if not len(ass) or not len(led):
            raise ValueError("Empty validation evidence")
        coverage = len(ass) / len(led)
        tail = ass.outside_development_p95.mean()
        checks = {}
        for split in ("development", "validation"):
            group = bal[bal.split.eq(split)].sort_values("cluster")
            if list(group.cluster) != list(range(k)):
                raise ValueError("Cluster balance inventory mismatch")
            n = group.rows.sum()
            if n <= 0 or (group.rows < 0).any() or (group.providers < 0).any() or (group.providers > group.rows).any():
                raise ValueError("Invalid cluster counts")
            np.testing.assert_allclose(group.share, group.rows / n, atol=1e-10)
            if split == "validation":
                actual = ass.groupby("cluster").agg(rows=("cluster", "size"), providers=("org_code", "nunique")).reindex(range(k), fill_value=0)
                np.testing.assert_array_equal(group[["rows", "providers"]].to_numpy(), actual.to_numpy())
            checks[split] = bool(((group.rows >= np.ceil(g["min_cluster_share"] * n)) &
                                  (group.providers >= g["min_providers"])).all())
        np.testing.assert_allclose([coverage, tail, median], [row.coverage, row.tail_share, row.omitted_ari_median], equal_nan=True)
        if (count != row.informative_repeats or len(ass) != row.assigned
                or len(led) != row.eligible or ass.org_code.nunique() != row.providers
                or checks["development"] != row.development_size_pass
                or checks["validation"] != row.validation_size_pass
                or not 0 <= row.development_proxy_agreement <= 1):
            raise ValueError("Reconstructed metrics disagree with N14")
        flags = dict(zip(GATES, (coverage >= g["min_coverage"],
            median >= g["min_omitted_ari"], count == meta["stability_repeats"],
            row.development_proxy_agreement >= g["min_proxy"], tail <= g["max_tail"],
            checks["development"], checks["validation"])))
        passed = all(flags.values())
        if passed != row.passes_review_gate:
            raise ValueError("Reconstructed review gates disagree with N14")
        records.append({"candidate": cid, **{f"gate_{n}": bool(v) for n, v in flags.items()},
                        "ari_recheck": median, "repeats_recheck": count,
                        "eligible_for_selection": passed,
                        "failed_gate_count": sum(not v for v in flags.values()),
                        "failed_gates": ", ".join(n for n, v in flags.items() if not v)})
    return s.merge(pd.DataFrame(records), on="candidate", validate="one_to_one")


def operational_profiles(verified, review):
    """Preserve native IDs, label relative variability using development only."""
    eligible = set(review.loc[review.eligible_for_selection, "candidate"])
    if LEAD not in eligible:
        raise ValueError("Predeclared lead failed; human review required")
    profiles = pd.read_csv(verified["root"] / "profiles.csv")
    selected = profiles.loc[profiles.candidate.isin(eligible) & profiles.feature.isin(FEATURES)].copy()
    if selected.duplicated(["candidate", "split", "cluster", "feature"]).any():
        raise ValueError("Duplicate profile keys")
    balance = pd.read_csv(verified["root"] / "balance.csv")
    for cid in eligible:
        k = int(review.loc[review.candidate.eq(cid), "k"].iloc[0])
        expected = {(s, c, f) for s in ("development", "validation") for c in range(k) for f in FEATURES}
        p = selected[selected.candidate.eq(cid)]
        if set(zip(p.split, p.cluster, p.feature)) != expected:
            raise ValueError("Missing raw-unit profiles")
        joined = p.merge(balance[["candidate", "split", "cluster", "rows", "providers"]],
                         on=["candidate", "split", "cluster"], suffixes=("", "_balance"), validate="many_to_one")
        if (not joined.rows.eq(joined.rows_balance).all() or not joined.providers.eq(joined.providers_balance).all()
                or not joined.valid_n.eq(joined.rows).all()
                or not np.isfinite(joined[["median", "q25", "q75"]]).all().all()
                or not ((joined.q25 <= joined["median"]) & (joined["median"] <= joined.q75)).all()):
            raise ValueError("Invalid raw profile evidence")
    lead = selected[selected.candidate.eq(LEAD)]
    cv = lead[lead.feature.eq("attendance_cv_12m")].pivot(index="cluster", columns="split", values="median")
    if list(cv.index) != [0, 1] or cv.development.nunique() != 2:
        raise ValueError("Cannot distinguish development variability")
    high = int(cv.development.idxmax())
    low = 1 - high
    if not cv.loc[high, "validation"] > cv.loc[low, "validation"]:
        raise ValueError("Development variability ordering not retained in validation")
    labels = {str(low): "Relatively stable demand", str(high): "Higher demand variability"}
    return selected, labels


def frozen_candidate(verified, review, labels, *, confirm_selection=False):
    """Choose the predeclared passing lead; no fit and no clinical risk labels."""
    if LEAD not in set(review.loc[review.eligible_for_selection, "candidate"]):
        raise ValueError("Lead not eligible")
    if set(labels) != {"0", "1"} or set(labels.values()) != {"Relatively stable demand", "Higher demand variability"}:
        raise ValueError("Unexpected operational labels")
    frozen = json.loads((verified["root"] / "frozen_candidates.json").read_text(encoding="utf-8"))
    if set(frozen) != CANDIDATES:
        raise ValueError("Frozen candidate inventory mismatch")
    model = frozen[LEAD]
    cfg = model["preprocessing"]
    if (model["configuration"] != "FS03-R_native_P03" or model["algorithm"] != "kmeans" or model["k"] != 2
            or cfg["method"] != "P03" or cfg["feature_set"] != "FS03-R" or cfg["population"] != "native"
            or len(cfg["columns"]) != 4 or set(cfg["columns"]) != set(FEATURES)):
        raise ValueError("Frozen model identity mismatch")
    for value, shape, positive in ((cfg["centre"], (4,), False), (cfg["scale"], (4,), True),
                                    (model["centres"], (2, 4), False), (model["distance_p95"], (2,), False)):
        x = np.asarray(value, dtype=float)
        if x.shape != shape or not np.isfinite(x).all() or (positive and (x <= 0).any()):
            raise ValueError("Invalid frozen numeric parameters")
    if (np.asarray(model["distance_p95"]) < 0).any():
        raise ValueError("Negative distance envelope")
    return {"schema_version": "1.0", "candidate": LEAD, "model": model, "labels": labels,
            "decision_status": "research_selection_confirmed" if confirm_selection else "owner_review_pending",
            "selection_rule": "Predeclared passing lead; development variability contrast retained in 2025",
            "alternative": ALTERNATIVE if ALTERNATIVE in set(review.loc[review.eligible_for_selection, "candidate"]) else None,
            "scope": "development_and_2025_validation_only", "test_used": False,
            "source_n14_run": verified["run_id"], "source_n14_metadata_sha256": N14_META_SHA,
            "source_m06_sha256": verified["metadata"]["source_m06_sha256"],
            "assignment_rule": "frozen nearest centroid for both families",
            "limitations": ["Minority profile; provider codes may change and origins overlap.",
                            "Distance envelope is descriptive, not a clinical threshold.",
                            "Silhouette across preprocessing geometries is not directly comparable.",
                            "Forecasting benefit and resource requirements are not established."]}


def export_selection(repo, verified, review, profiles, decision):
    """Write a new immutable run directory, preserving all earlier evidence."""
    if decision["source_n14_run"] != verified["run_id"] or decision["test_used"] is not False:
        raise ValueError("Selection provenance mismatch")
    dest = Path(repo) / "outputs/unsupervised/selection" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    dest.mkdir(parents=True, exist_ok=False)
    review.to_csv(dest / "candidate_review.csv", index=False)
    profiles.to_csv(dest / "eligible_profiles.csv", index=False)
    (dest / "selected_model.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    meta = {"schema_version": "1.0", "source_n14_run": verified["run_id"],
            "source_n14_metadata_sha256": N14_META_SHA, "decision_status": decision["decision_status"],
            "test_used": False, "module_sha256": sha256_file(__file__),
            "sha256": {p.name: sha256_file(p) for p in sorted(dest.iterdir())}}
    (dest / "selection_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dest
