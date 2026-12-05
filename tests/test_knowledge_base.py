"""Static contract tests; N22 will test executed inference and scenario outcomes."""
from pathlib import Path
import copy
import json
import pytest
from jsonschema import ValidationError
from src.models import knowledge_base as kb

ROOT = Path(__file__).resolve().parents[1]

def documents():
    return {name:json.loads((ROOT/"knowledge_base"/name).read_text(encoding="utf-8")) for name in kb.FILES}

def test_canonical_inventory():
    result=kb.load_knowledge_base(ROOT)
    assert len(result["rules"])==15
    assert len(result["evidence"])==15
    assert len(result["policy"]["conflicts"])==10
    assert len(result["sha256"])==5
    assert all(len(v)==64 for v in result["sha256"].values())
    assert all(r["action"]["human_review_required"] for r in result["rules"])

@pytest.mark.parametrize("mutation,error",[
    ("duplicate_rule",ValueError),("unknown_evidence",ValueError),("unknown_fact",ValueError),
    ("executable_expression",ValidationError),("wrong_literal_type",ValueError),
    ("wrong_units",ValueError),("approved_rule",ValidationError),("automatic_action",ValidationError),
    ("wrong_priority",ValueError),("wrong_block",ValueError),("missing_conflict",ValueError),
    ("early_fallback",ValueError),("unsupported_evidence_claim",ValueError)])
def test_reject_invalid_contracts(mutation,error):
    d=documents()
    r=d["operational_rules.json"]["rules"]
    if mutation=="duplicate_rule": r[1]["rule_id"]="R01"
    elif mutation=="unknown_evidence": r[3]["evidence_refs"]=["MISSING"]
    elif mutation=="unknown_fact": r[3]["conditions"]["all"][0]["fact"]="not_a_fact"
    elif mutation=="executable_expression": r[3]["conditions"]={"expression":"eval('x')"}
    elif mutation=="wrong_literal_type": r[3]["conditions"]["all"][0]["value"]=1
    elif mutation=="wrong_units": r[10]["conditions"]["all"][1]["rhs_fact"]="demand_tolerance_pct"
    elif mutation=="approved_rule": r[3]["approval_status"]="nhs_approved"
    elif mutation=="automatic_action": r[3]["action"]["human_review_required"]=False
    elif mutation=="wrong_priority": r[3]["priority"]="P3"
    elif mutation=="wrong_block": r[5]["blocks"]=["all_non_global"]
    elif mutation=="missing_conflict": d["conflict_policy.json"]["conflicts"].pop()
    elif mutation=="early_fallback": r[3]["conditions"]["all"][0]["fact"]="no_other_recommendations"
    elif mutation=="unsupported_evidence_claim": d["evidence_registry.json"]["entries"][0]["rule_validation"]=True
    with pytest.raises(error):
        kb.validate_knowledge_base(d)

def test_exact_capacity_boundary_contract():
    r=documents()["operational_rules.json"]["rules"]
    def comparisons(rule):
        return [(c["operator"],c["rhs_fact"]) for c in rule["conditions"]["all"] if "rhs_fact" in c]
    assert [comparisons(x) for x in r[10:14]]==[
        [("lt","lower")],[("gte","lower"),("lt","prediction")],
        [("gte","prediction"),("lt","upper")],[("gte","upper")]]
    for rule in r[10:14]:
        assert rule["conditions"]["all"][0]=={"fact":"capacity_context_valid","operator":"eq","value":True}

def test_direction_and_fallback_contract():
    r=documents()["operational_rules.json"]["rules"]
    assert r[8]["conditions"]["all"][1]=={"fact":"demand_change_pct","operator":"gt","rhs_fact":"demand_tolerance_pct"}
    assert r[9]["conditions"]["all"][1]=={"fact":"demand_change_pct","operator":"lt","rhs_fact":"negative_demand_tolerance_pct"}
    assert r[-1]["conditions"]=={"all":[{"fact":"review_facts_complete","operator":"eq","value":True},
                                       {"fact":"no_other_recommendations","operator":"eq","value":True}]}

def test_duplicate_json_key_rejected(tmp_path):
    directory=tmp_path/"knowledge_base"
    directory.mkdir()
    for name in kb.FILES:
        (directory/name).write_bytes((ROOT/"knowledge_base"/name).read_bytes())
    (directory/"fact_dictionary.json").write_text('{"version":"1.0.0","version":"1.0.0"}')
    with pytest.raises(ValueError,match="Duplicate JSON key"):
        kb.load_knowledge_base(tmp_path)
