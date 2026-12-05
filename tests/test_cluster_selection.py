"""Synthetic selection tests; real evidence is optional and separately reported."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import cluster_selection as cs


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path / "fixture"
    root.mkdir()
    summary, balance, stability, assignments, eligibility, profiles = [], [], [], [], [], []
    for cid in sorted(cs.CANDIDATES):
        config, ktext, alg = cid.split("__")
        k = int(ktext[1:])
        good = cid in {cs.LEAD, cs.ALTERNATIVE}
        n = k*5
        for c in range(k):
            for split in ("development", "validation"):
                balance.append(dict(candidate=cid, split=split, cluster=c, rows=5, providers=5, share=5/n))
                for feature in cs.FEATURES:
                    median = .1 + .1*c
                    profiles.append(dict(candidate=cid, split=split, cluster=c, feature=feature,
                                         rows=5, providers=5, valid_n=5, median=median, q25=median-.01, q75=median+.01))
            for i in range(5):
                key = dict(candidate=cid, org_code=f"P{c}_{i}", origin_period="2024-11-01", target_period="2025-01-01")
                assignments.append(dict(**key, cluster=c, outside_development_p95=False))
                eligibility.append(dict(**key, included=True))
        ari = .8 if good else .2
        for repeat in range(1,6):
            stability.append(dict(candidate=cid, repeat=repeat, omitted_proxy_ari=ari, omitted_informative=True))
        summary.append(dict(candidate=cid, configuration=config, k=k, algorithm=alg, assigned=n,
                            eligible=n, providers=n, coverage=1., tail_share=0.,
                            omitted_ari_median=ari, informative_repeats=5,
                            development_size_pass=True, validation_size_pass=True,
                            development_proxy_agreement=1., passes_review_gate=good,
                            development_silhouette=.5, validation_silhouette=.4))
    for name, rows in (("candidate_summary", summary), ("balance", balance), ("stability", stability),
                       ("validation_assignments", assignments), ("validation_eligibility", eligibility), ("profiles", profiles)):
        pd.DataFrame(rows).to_csv(root / f"{name}.csv", index=False)
    frozen = {cid: {} for cid in cs.CANDIDATES}
    frozen[cs.LEAD] = dict(configuration="FS03-R_native_P03", algorithm="kmeans", k=2,
                          preprocessing=dict(method="P03", feature_set="FS03-R", population="native",
                                             columns=list(cs.FEATURES), centre=[0]*4, scale=[1]*4),
                          centres=[[0]*4, [1]*4], distance_p95=[1, 2])
    (root / "frozen_candidates.json").write_text(json.dumps(frozen), encoding="utf-8")
    meta = dict(review_gates=dict(min_cluster_share=.01,min_providers=5,min_coverage=.95,min_omitted_ari=.7,min_proxy=.95,max_tail=.2),
                stability_repeats=5, source_m06_sha256="synthetic")
    return dict(root=root, metadata=meta, run_id="synthetic")


def test_selection_and_export(tmp_path, evidence):
    review = cs.reconstruct_review_gates(evidence)
    assert set(review.loc[review.eligible_for_selection, "candidate"]) == {cs.LEAD, cs.ALTERNATIVE}
    profiles, labels = cs.operational_profiles(evidence, review)
    assert labels["1"] == "Higher demand variability"
    decision = cs.frozen_candidate(evidence, review, labels)
    assert decision["decision_status"] == "owner_review_pending"
    assert not decision["test_used"]
    assert cs.frozen_candidate(evidence, review, labels, confirm_selection=True)["decision_status"] == "research_selection_confirmed"
    dest = cs.export_selection(tmp_path, evidence, review, profiles, decision)
    meta = json.loads((dest / "selection_metadata.json").read_text())
    for name, digest in meta["sha256"].items():
        assert cs.sha256_file(dest / name) == digest
    assert cs.export_selection(tmp_path, evidence, review, profiles, decision) != dest


@pytest.mark.parametrize("filename,column,value", [
    ("validation_assignments.csv", "target_period", "2026-01-01"),
    ("balance.csv", "share", .99),
    ("stability.csv", "omitted_proxy_ari", 1.5),
    ("validation_eligibility.csv", "included", False)])
def test_reject_inconsistent_evidence(evidence, filename, column, value):
    path = evidence["root"] / filename
    frame = pd.read_csv(path)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)
    with pytest.raises((ValueError, AssertionError)):
        cs.reconstruct_review_gates(evidence)


def test_no_forced_winner(evidence):
    review = cs.reconstruct_review_gates(evidence)
    review.loc[review.candidate.eq(cs.LEAD), "eligible_for_selection"] = False
    with pytest.raises(ValueError, match="human review"):
        cs.operational_profiles(evidence, review)


def test_invalid_frozen_scale(evidence):
    review = cs.reconstruct_review_gates(evidence)
    _, labels = cs.operational_profiles(evidence, review)
    path = evidence["root"] / "frozen_candidates.json"
    frozen = json.loads(path.read_text())
    frozen[cs.LEAD]["preprocessing"]["scale"][0] = 0
    path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="numeric"):
        cs.frozen_candidate(evidence, review, labels)


def test_audited_inputs_if_present():
    repo = Path(__file__).resolve().parents[1]
    root = repo / "outputs/unsupervised/evaluation" / cs.N14_RUN
    if not root.exists():
        pytest.skip("Original N14 output folder unavailable")
    verified = cs.verify_evaluation_run(repo)
    review = cs.reconstruct_review_gates(verified)
    profiles, labels = cs.operational_profiles(verified, review)
    assert set(review.loc[review.eligible_for_selection, "candidate"]) == {cs.LEAD, cs.ALTERNATIVE}
    assert cs.frozen_candidate(verified, review, labels)["candidate"] == cs.LEAD
