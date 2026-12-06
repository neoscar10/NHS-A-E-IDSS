"""N22 executable rule, boundary, missing-data and conflict tests."""
from pathlib import Path
import copy
import json
import itertools
import pytest
from src.models import inference_engine as ie
from src.models import knowledge_base as kb
from src.models.scenario_engine import PlanningAssumptions as A

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def knowledge():
    return kb.load_knowledge_base(ROOT)

def record(**updates):
    r={"org_code":"SYNTHETIC","target_period":"2026-10-01","origin_period":"2026-08-01",
       "decision_date":"2026-09-30","mode":"snapshot","experiment":"E02","status":"available","prediction":100.,
       "prediction_intervals":[{"nominal_level":.8,"lower":80.,"upper":120.},
                               {"nominal_level":.95,"lower":60.,"upper":140.}],
       "operational_profile":{"cluster_id":0,"centroid_distance":1.,"development_distance_p95":3.,
          "outside_development_envelope":False,"previous_state_known":True,"changed_from_previous":False,
          "elapsed_observed_state_months":3},
       "training_context":{"latest_permitted_label":"2026-08-01","training_max_target":"2026-08-01",
                           "target_observed_in_snapshot":False}}
    r.update(updates)
    return r

def run(k,r=None,a=None,verified=True,**kw):
    f,i,s=ie._build_facts(record() if r is None else r,A() if a is None else a,verified=verified,**kw)
    out=ie._infer(k,f,i,s)
    assert len(out["inference_trace"])==15
    assert all(x["condition_trace"] for x in out["inference_trace"])
    assert all(x["human_review_required"] for x in out["recommendations"])
    json.dumps(out,allow_nan=False)
    return out

@pytest.mark.parametrize("a,b",list(itertools.product([True,False,None],repeat=2)))
def test_three_valued_logic(a,b):
    expected_and=False if a is False or b is False else True if a is True and b is True else None
    expected_or=True if a is True or b is True else False if a is False and b is False else None
    assert ie.truth_all([a,b]) is expected_and
    assert ie.truth_any([a,b]) is expected_or
    val,trace=ie.evaluate_condition({"all":[{"fact":"x","operator":"eq","value":True},
                                            {"fact":"y","operator":"eq","value":True}]},{"x":a,"y":b})
    assert val is expected_and and len(trace["children"])==2

@pytest.mark.parametrize("capacity,expected",[(0,"R11"),(79.9,"R11"),(80,"R12"),(99.9,"R12"),(100,"R13"),(119.9,"R13"),(120,"R14"),(150,"R14")])
def test_capacity_boundaries(knowledge,capacity,expected):
    r=run(knowledge,a=A(capacity_review_requested=True,assumed_capacity=capacity,capacity_comparable=True))
    assert set(r["triggered_rule_ids"])=={expected}
    assert r["scenario_arithmetic"]["capacity"]["forecast_minus_assumption"]==100-capacity

def test_degenerate_interval(knowledge):
    r=record(prediction_intervals=[{"nominal_level":.8,"lower":100.,"upper":100.}])
    out=run(knowledge,r,A(capacity_review_requested=True,assumed_capacity=100.,capacity_comparable=True))
    assert out["triggered_rule_ids"]==["R14"]

@pytest.mark.parametrize("prediction,expected",[(110.,"R09"),(90.,"R10"),(105.,None),(95.,None),(100.,None)])
def test_demand_boundaries(knowledge,prediction,expected):
    out=run(knowledge,record(prediction=prediction),A(demand_review_requested=True,historical_reference=100.,
            reference_comparable=True,demand_tolerance_pct=5.))
    assert set(out["triggered_rule_ids"])==({expected} if expected else {"R15"})

def test_global_fail_closed(knowledge):
    a=A(capacity_review_requested=True,assumed_capacity=0,capacity_comparable=True)
    r=run(knowledge,a=a,verified=False)
    assert r["status"]=="blocked" and r["triggered_rule_ids"]==["R01"]
    assert r["scenario_arithmetic"]=={} and r["facts"]["prediction"] is None
    assert all(t["status"]=="suppressed" for t in r["inference_trace"][2:])
    bad=record(origin_period="2026-09-01")
    assert run(knowledge,bad)["triggered_rule_ids"]==["R02"]
    bad=record(training_context={"latest_permitted_label":"2026-08-01","training_max_target":"2026-09-01","target_observed_in_snapshot":False})
    assert run(knowledge,bad)["triggered_rule_ids"]==["R02"]
    assert set(run(knowledge,record(status="unavailable"),verified=False)["triggered_rule_ids"])=={"R01"}

def test_scoped_blocks(knowledge):
    a=A(demand_review_requested=True,historical_reference=0,reference_comparable=True,demand_tolerance_pct=5,
        capacity_review_requested=True,assumed_capacity=50,capacity_comparable=True)
    out=run(knowledge,a=a)
    assert set(out["triggered_rule_ids"])=={"R03","R11"}
    assert out["facts"]["demand_change_pct"] is None
    assert out["inference_trace"][8]["blocked_by"]==["R03"]
    invalid=record(prediction_intervals=[])
    b=A(demand_review_requested=True,historical_reference=80,reference_comparable=True,demand_tolerance_pct=5,
        capacity_review_requested=True,assumed_capacity=50,capacity_comparable=True)
    out=run(knowledge,invalid,b)
    assert set(out["triggered_rule_ids"])=={"R06","R09"}
    assert "capacity" not in out["scenario_arithmetic"]

def test_consolidation_and_order(knowledge):
    r=record()
    r["operational_profile"].update(cluster_id=1,centroid_distance=4.,outside_development_envelope=True,
                                    changed_from_previous=True)
    a=A(width_review_requested=True,width_tolerance_pct=20,capacity_review_requested=True,
        assumed_capacity=110,capacity_comparable=True)
    out=run(knowledge,r,a)
    assert out["triggered_rule_ids"]==["R04","R08","R05","R07","R13"]
    contingency=out["recommendations"][-1]
    assert contingency["rule_ids"]==["R05","R07","R13"]
    assert len(contingency["triggers"])==3 and "S01" in contingency["evidence_refs"]
    assert run(knowledge,r,a)==out
    a=A(capacity_review_requested=True,assumed_capacity=150,capacity_comparable=True)
    out=run(knowledge,r,a)
    assert {"R04","R07","R14"}<=set(out["triggered_rule_ids"])
    assert "R15" not in out["triggered_rule_ids"]

def test_decreasing_and_capacity_conflict(knowledge):
    a=A(demand_review_requested=True,historical_reference=125,reference_comparable=True,demand_tolerance_pct=5,
        capacity_review_requested=True,assumed_capacity=50,capacity_comparable=True)
    assert run(knowledge,a=a)["triggered_rule_ids"]==["R11","R10"]

def test_unknown_and_fallback(knowledge):
    assert run(knowledge)["triggered_rule_ids"]==["R15"]
    r=record()
    r["operational_profile"].update(previous_state_known=False,changed_from_previous=True)
    out=run(knowledge,r)
    assert not out["triggered_rule_ids"] and out["facts"]["profile_changed"] is None
    assert out["status"]=="review_incomplete"
    out=run(knowledge,a=A(capacity_review_requested=True))
    assert not out["triggered_rule_ids"] and out["unresolved_inputs"]
    out=run(knowledge,a=A(width_review_requested=True))
    assert not out["triggered_rule_ids"] and out["unresolved_inputs"]
    out=run(knowledge,a=A(demand_review_requested=True,historical_reference=100,reference_comparable=True))
    assert not out["triggered_rule_ids"] and out["unresolved_inputs"]
    r=record()
    r["operational_profile"]["outside_development_envelope"]=True
    out=run(knowledge,r)
    assert out["facts"]["outside_development_envelope"] is None
    assert not out["triggered_rule_ids"]

def test_retrospective_adjacency_and_no_outcome(knowledge):
    r=record(mode="retrospective",target_period="2026-02-01",origin_period="2025-12-01",decision_date="2026-01-31")
    a=run(knowledge,r,archived_cutoff_verified=True,archived_previous=1)
    assert "R08" in a["triggered_rule_ids"]
    r["retrospective_outcome"]={"observed":99999}
    assert run(knowledge,r,archived_cutoff_verified=True,archived_previous=1)==a
    gap=run(knowledge,r,archived_cutoff_verified=True)
    assert "R08" not in gap["triggered_rule_ids"] and "R15" not in gap["triggered_rule_ids"]
    assert run(knowledge,r)["status"]=="blocked"

@pytest.mark.parametrize("value",[float("nan"),float("inf"),-1,True,"100"])
def test_invalid_assumptions(value):
    with pytest.raises(ValueError):
        A(assumed_capacity=value)

def test_public_adapter_fail_closed(monkeypatch):
    engine=ie.InferenceEngine(ROOT)
    def fail():
        raise FileNotFoundError("private/path")
    monkeypatch.setattr(engine,"_get_engine",fail)
    result=engine.recommend("SYNTHETIC","2026-10-01",mode="snapshot")
    assert result["status"]=="blocked" and {"R01","R02"}==set(result["triggered_rule_ids"])
    assert "private/path" not in json.dumps(result)

def test_selected_model_not_replaced(monkeypatch):
    engine=ie.InferenceEngine(ROOT)
    class SyntheticEngine:
        def get_snapshot_forecast(self,provider,target,experiment):
            return record(org_code=provider,experiment=experiment,prediction=100. if experiment=="E02" else 105.)
    monkeypatch.setattr(engine,"_get_engine",lambda:SyntheticEngine())
    result=engine.compare_models("SYNTHETIC","2026-10-01",selected="E05",mode="snapshot")
    assert result["selected_experiment"]=="E05" and result["automatic_reselection"] is False
    assert len(result["comparisons"])==4
    assert result["selected_recommendations"]["experiment"]=="E05"

def test_real_evidence_if_present():
    if not (ROOT/"outputs/models/reliability/20261129T224835Z_d6e32cfb").exists():
        pytest.skip("Original N19 evidence unavailable")
    engine=ie.InferenceEngine(ROOT)
    n20=engine._get_engine()
    row=n20.available_cases("retrospective").iloc[0]
    out=engine.recommend(str(row.org_code),row.target_period.date().isoformat())
    assert out["status"]!="blocked" and out["facts"]["evidence_verified"]
    assert len(out["inference_trace"])==15
    json.dumps(out,allow_nan=False)
