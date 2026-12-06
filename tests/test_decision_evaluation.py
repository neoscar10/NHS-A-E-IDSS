"""N23 fixed oracle, independent trace checks and sensitivity acceptance."""
from pathlib import Path
import copy
import json
import pytest
from src.models import decision_evaluation as ev

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope="module")
def results():
    return ev.evaluate(ROOT)

def test_independent_expected_scenarios(results):
    assert len(results["scenarios"])==47
    failed=[r for r in results["scenarios"] if not r["passed"]]
    assert not failed,failed

def test_coverage_and_conflicts(results):
    assert len(results["rule_coverage"])==15
    assert len(results["conflicts"])==10
    assert all(r["covered"] for r in results["rule_coverage"])
    assert all(r["covered"] for r in results["conflicts"])

def test_sensitivity(results):
    assert len(results["sensitivity"])==58
    assert all(r["passed"] for r in results["sensitivity"])

def test_acceptance_and_scope(results):
    assert results["synthetic_passed"]
    assert all(v==1 for v in results["metrics"].values())
    assert results["human_evaluation_status"]=="not_conducted"
    assert results["real_status"]=="not_requested"

def test_oracle_detects_wrong_action(results):
    original=results["traces"][0]
    bad=copy.deepcopy(original["result"])
    bad["recommendations"][0]["action_id"]="WRONG"
    assert not ev.compare_expected(bad,original["expected"])["actions"]

def test_trace_detects_corruption(results):
    from src.models import knowledge_base as kb
    knowledge=kb.load_knowledge_base(ROOT)
    bad=copy.deepcopy(results["traces"][0]["result"])
    bad["inference_trace"][0]["condition_trace"]["children"][0]["left_value"]=False
    assert not ev.trace_assessment(bad,knowledge)

def test_exports(tmp_path,results):
    path=ev.export(tmp_path,results)
    meta=json.loads((path/"evaluation_metadata.json").read_text())
    import hashlib
    assert meta["scenario_count"]==47 and meta["sensitivity_count"]==58
    assert all(hashlib.sha256((path/name).read_bytes()).hexdigest()==digest for name,digest in meta["sha256"].items())
    assert (path/"capacity_sensitivity.png").stat().st_size>0

def test_optional_real_evidence():
    if not (ROOT/"outputs/models/reliability/20261129T224835Z_d6e32cfb").exists():
        pytest.skip("Original local evidence unavailable")
    rows,status=ev.real_demonstrations(ROOT)
    assert status=="passed" and rows
