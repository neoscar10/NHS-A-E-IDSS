"""Synthetic UI smoke tests and optional real-evidence app check."""
from pathlib import Path
import copy
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from app import ui_data as d
from src.models import decision_support as ds, forecast_reliability as fr

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/"app/streamlit_app.py"

class FakeEngine(ds.DecisionSupportEngine):
    """Synthetic fixture only; never used by the running application."""
    def __init__(self):
        self.lock={"configurations":[{"experiment":e,"model":"latest_published" if e=="E01" else "hist_gradient_boosting",
             "features":["type1_origin"],"role":e,"validation_mae":30.+i} for i,e in enumerate(d.EXPERIMENT_LABELS)]}
        self.specs={s["experiment"]:s for s in self.lock["configurations"]}
        rows=[]; calibration=[]; shap=[]
        for i,s in enumerate(self.lock["configurations"]):
            exp,model=s["experiment"],s["model"]
            for level,width in [(.8,15.),(.95,25.)]:
                calibration.append(dict(experiment=exp,model=model,level=level,half_width=width,
                      calibration_rows=100,calibration_end=pd.Timestamp("2025-11-01")))
            for code,months,cluster in [("PA",["2026-01-01","2026-03-01"],0),("PB",["2026-01-01","2026-02-01"],1)]:
                for date in months:
                    target=pd.Timestamp(date); origin=target-pd.DateOffset(months=2)
                    pred=100.+i
                    row=dict(org_code=code,target_period=target,origin_period=origin,experiment=exp,model=model,
                             cluster_variable=cluster,cluster_distance=4. if cluster else 1.,cluster_margin=.5,
                             cluster_outside_envelope=cluster,prediction=pred,raw_prediction=pred,**{d.TARGET:110.})
                    rows.append(row)
                    if exp!="E01":
                        shap.append(dict(org_code=code,target_period=target,origin_period=origin,experiment=exp,model=model,
                              cluster_variable=cluster,feature="type1_origin",feature_value=100.,
                              base_value=90.,shap_value=pred-90,raw_prediction=pred,prediction=pred))
        p=pd.DataFrame(rows); cal=pd.DataFrame(calibration)
        ints=fr.prediction_intervals(p,cal)
        self.evidence={"test":p,"calibration":cal,"intervals":ints,"shap_values":pd.DataFrame(shap),
                       "cluster_model":{"distance_p95":[3.,3.]},
                       "envelope":fr.reliability(ints,("cluster_outside_envelope",)),
                       "provenance":{"n19_verified_files":11,"n19_run":"synthetic"}}

    def available_cases(self,mode="retrospective"):
        if mode=="retrospective":
            return super().available_cases(mode)
        return pd.DataFrame({"org_code":["PA","PB"],"target_period":pd.to_datetime(["2026-10-01"]*2),"common_complete":[True,False]})

    def get_snapshot_forecast(self,org_code,target,experiment="E02"):
        if org_code!="PA":
            return self._unavailable(org_code,pd.Timestamp(target),experiment,"snapshot","Incomplete")
        record=copy.deepcopy(self.get_retrospective("PA","2026-01-01",experiment))
        record.update(mode="snapshot",target_period="2026-10-01",origin_period="2026-08-01",decision_date="2026-09-30")
        record["training_context"]={"target_observed_in_snapshot":False,"training_max_target":"2026-08-01","latest_permitted_label":"2026-08-01"}
        record["operational_profile"].update(previous_state_known=True,changed_from_previous=False,elapsed_observed_state_months=3)
        return record


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(d,"load_engine",lambda repo:FakeEngine())
    from app import neural_evidence
    monkeypatch.setattr(neural_evidence,"candidates",lambda *a,**k:[])
    return AppTest.from_file(str(APP),default_timeout=30).run()


def test_all_pages(app):
    assert not app.exception
    for label in list(app.radio(key="page").options):
        app.radio(key="page").set_value(label).run()
        assert not app.exception, label
        assert not app.error, label
        assert app.header, label


def test_forecast_mode_and_observed(app):
    app.radio(key="page").set_value("02 · Demand forecasting").run()
    assert not app.exception and not app.error
    assert not any(m.label=="Observed attendance" for m in app.metric)
    app.checkbox(key="forecast_actual").check().run()
    assert any(m.label=="Observed attendance" for m in app.metric)
    app.selectbox(key="forecast_mode").set_value("snapshot").run()
    assert not app.exception and not app.error
    assert not app.checkbox
    assert not any(m.label=="Observed attendance" for m in app.metric)
    assert app.selectbox(key="forecast_provider_snapshot_2026-10-01").options==["PA"]


def test_baseline_explanation(app):
    app.radio(key="page").set_value("04 · Explainable AI").run()
    app.selectbox(key="local_model").set_value("E01").run()
    assert not app.exception and not app.error
    assert any("statistical benchmark" in x.value for x in app.info)


def test_missing_evidence(monkeypatch):
    def fail(repo):
        raise FileNotFoundError("Missing original evidence")
    monkeypatch.setattr(d,"load_engine",fail)
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not at.exception and not at.error
    at.radio(key="page").set_value("02 · Demand forecasting").run()
    at.radio(key="v17_forecast_route").set_value("Classical forecasting and rules").run()
    assert at.error and "unavailable" in at.error[0].value
    assert not at.metric


def test_trajectory_and_no_outcomes():
    engine=FakeEngine()
    timeline=d.trajectory(engine,"PA")
    assert timeline.loc[timeline.month_label.eq("Feb"),"profile"].iloc[0]=="Not scored"
    assert timeline.transition.isna().all()
    assert d.TARGET not in d.provider_intervals(engine,"PA","E02")
    assert d.TARGET in d.provider_intervals(engine,"PA","E02",True)
    assert d.case_options(engine,"snapshot","2026-10-01")==["PA"]
    with pytest.raises(ValueError,match="Observed"):
        d.get_record(engine,"snapshot","PA","2026-10-01","E02",True)


def test_real_evidence_if_present():
    if not (ROOT/"outputs/models/reliability"/ds.N19_RUN).exists():
        pytest.skip("Original local N19 evidence unavailable")
    at=AppTest.from_file(str(APP),default_timeout=180).run()
    assert not at.exception and not at.error
    at.radio(key="page").set_value("02 · Demand forecasting").run()
    assert not at.exception and not at.error

def submit_decision(app):
    next(b for b in app.button if b.label=="Generate recommendations").click().run()

def test_decision_workspace(app):
    app.radio(key="page").set_value("07 · Decision recommendations").run()
    assert not app.exception and not app.error
    app.selectbox(key="decision_mode").set_value("snapshot").run()
    app.checkbox(key="decision_capacity_request").check()
    app.text_input(key="decision_capacity").set_value("100")
    app.checkbox(key="decision_capacity_comparable").check()
    submit_decision(app)
    assert not app.exception and not app.error
    assumptions,result=app.session_state["_decision_result"]
    assert result["status"]=="advisory"
    assert result["triggered_rule_ids"]==["R12"]
    assert len(result["inference_trace"])==15
    assert "retrospective_outcome" not in result
    assert any(m.label=="Predicted attendance" for m in app.metric)
    app.button(key="decision_compare").click().run()
    assert not app.exception and not app.error
    assert app.session_state["_decision_comparison"]["selected_experiment"]=="E02"
    app.selectbox(key="decision_model").set_value("E05").run()
    assert "_decision_result" not in app.session_state
    assert "_decision_comparison" not in app.session_state
    assert not app.checkbox(key="decision_capacity_comparable").value
    assert app.text_input(key="decision_capacity").value==""

def test_decision_missing_and_invalid_inputs(app):
    app.radio(key="page").set_value("07 · Decision recommendations").run()
    app.selectbox(key="decision_mode").set_value("snapshot").run()
    app.checkbox(key="decision_capacity_request").check()
    submit_decision(app)
    assert not app.exception and not app.error
    _,result=app.session_state["_decision_result"]
    assert result["status"]=="review_incomplete" and not result["triggered_rule_ids"]
    app.text_input(key="decision_capacity").set_value("-1")
    submit_decision(app)
    assert app.error and "_decision_result" not in app.session_state

def test_human_review_export():
    from app.decision_workspace import review_export,load_inference
    from src.models.scenario_engine import PlanningAssumptions
    a=PlanningAssumptions(capacity_review_requested=True,assumed_capacity=100,capacity_comparable=True)
    r=load_inference(ROOT,FakeEngine()).recommend("PA","2026-10-01","E02","snapshot",a)
    assert r["triggered_rule_ids"]==["R12"]
    aid=r["recommendations"][0]["action_id"]
    with pytest.raises(ValueError,match="modification"):
        review_export(r,a,{aid:{"disposition":"Modify","notes":""}})
    result=review_export(r,a,{aid:{"disposition":"Modify","notes":"Review the scenario assumption."}})
    assert result["all_reviewed"] and len(result["recommendation_sha256"])==64
    assert result["inference"]==r

def test_n23_missing_or_tampered_archive(tmp_path):
    from app import evaluation_evidence as e
    with pytest.raises(FileNotFoundError):
        e.load_evaluation(tmp_path)
    folder=tmp_path/"outputs/models/decision_evaluation"/e.RUN
    folder.mkdir(parents=True)
    (folder/"evaluation_metadata.json").write_text("{}")
    with pytest.raises(ValueError,match="fingerprint"):
        e.load_evaluation(tmp_path)

def test_n23_original_archive_if_present():
    from app import evaluation_evidence as e
    if not (ROOT/"outputs/models/decision_evaluation"/e.RUN).exists():
        pytest.skip("Accepted local N23 archive unavailable")
    result=e.load_evaluation(ROOT)
    assert result["verified_files"]==10
    assert result["metadata"]["real_count"]==5

def test_decision_blocked_ui(monkeypatch):
    from app import decision_workspace as ws
    class BrokenSnapshot(FakeEngine):
        def get_snapshot_forecast(self,org_code,target,experiment="E02"):
            record=super().get_snapshot_forecast(org_code,target,experiment)
            record["training_context"]["training_max_target"]="2026-09-01"
            return record
    monkeypatch.setattr(d,"load_engine",lambda repo:BrokenSnapshot())
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key="page").set_value("07 · Decision recommendations").run()
    at.radio(key="v17_decision_route").set_value("Classical forecasting and rules").run()
    at.selectbox(key="decision_mode").set_value("snapshot").run()
    submit_decision(at)
    assert not at.exception
    assert any("Evidence blocked" in x.value for x in at.error)
    _,result=at.session_state["_decision_result"]
    assert result["triggered_rule_ids"]==["R02"]
    assert not at.metric and not result["scenario_arithmetic"]

def test_n23_verified_archive_and_render(tmp_path,monkeypatch):
    # Synthetic fixture only: exercise full positive path, not the actual NHS archive.
    import hashlib
    import shutil
    from app import evaluation_evidence as e
    from src.models import decision_evaluation as ev
    for name in ("knowledge_base","evaluation"):
        shutil.copytree(ROOT/name,tmp_path/name)
    result=ev.evaluate(ROOT)
    result["real_status"]="passed"
    result["real_demonstrations"]=[
        {"selection":"synthetic fixture","provider":f"S{i}","target":"2026-01-01",
         "mode":"retrospective","prediction":100.,"assumed_capacity":100.,
         "capacity_rule_expected":"R13","actual_rules":"R13","outside_envelope":False,"passed":True}
        for i in range(5)]
    folder=ev.export(tmp_path,result)
    monkeypatch.setattr(e,"RUN",folder.name)
    monkeypatch.setattr(e,"METADATA_SHA256",hashlib.sha256((folder/"evaluation_metadata.json").read_bytes()).hexdigest())
    checked=e.load_evaluation(tmp_path)
    assert checked["verified_files"]==10
    assert checked["metadata"]["metrics"]["scenario_exact_match"]==1
    original=e.load_evaluation
    monkeypatch.setattr(e,"load_evaluation",lambda repo:original(tmp_path))
    monkeypatch.setattr(d,"load_engine",lambda repo:FakeEngine())
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not at.exception and not at.error
    assert any(m.label=="Specification conformance" and m.value=="100%" for m in at.metric)
    at.radio(key="page").set_value("05 · Reliability and evaluation").run()
    assert not at.exception and not at.error
    assert any(m.label=="Sensitivity agreement" for m in at.metric)
    (folder/"scenarios.csv").write_text("tampered")
    with pytest.raises(ValueError,match="fingerprint"):
        original(tmp_path)
    at.button(key="reload").click().run()
    assert not at.exception
    assert not any(m.label=="Specification conformance" for m in at.metric)
    assert any("N23 evidence unavailable" in i.value for i in at.info)
