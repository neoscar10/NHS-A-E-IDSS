"""V1.5 independent archived pages and fingerprint rejection."""
import json
import hashlib
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from app import neural_evidence as ev
from app import ui_data

ROOT=Path(__file__).resolve().parents[1]

def test_new_pages_independent_when_evidence_absent(monkeypatch):
    def blocked(repo): raise FileNotFoundError("original engine absent")
    monkeypatch.setattr(ui_data,"load_engine",blocked)
    monkeypatch.setattr(ev,"candidates",lambda *a,**k:[])
    at=AppTest.from_file(str(ROOT/"app/streamlit_app.py"),default_timeout=60).run()
    assert len(at.radio(key="page").options)==13
    for page in ("09 · Neural forecasting laboratory","10 · Neural explainability","11 · Neural uncertainty and reliability"):
        at.radio(key="page").set_value(page).run()
        assert not at.exception and not at.error
        assert any("Archived neural evidence unavailable" in i.value for i in at.info)
        assert not at.metric

def test_bundle_hash_and_provenance(tmp_path):
    path=ev.run_path(tmp_path,"N26","fixture")
    path.mkdir(parents=True)
    hashes={}
    for name in ev.REQUIRED["N26"]:
        f=path/(name+".csv");f.write_text("x\n1\n")
        hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    meta={"stage":"N26","sha256":hashes,"provenance":{"m06_csv_sha256":ev.M06_SHA,"feature_csv_sha256":ev.FEATURE_SHA}}
    (path/"metadata.json").write_text(json.dumps(meta))
    assert set(ev.read_bundle(tmp_path,"N26","fixture")["tables"])==ev.REQUIRED["N26"]
    (path/"metrics.csv").write_text("x\n2\n")
    with pytest.raises(ValueError,match="Fingerprint mismatch"):ev.read_bundle(tmp_path,"N26","fixture")
    with pytest.raises(ValueError):ev.run_path(tmp_path,"N26","../outside")

def test_pages_render_synthetic_evidence(monkeypatch):
    # Existing app regression tests exercise the original eight pages; here the new
    # page loader is replaced with a deterministic one-row display fixture.
    monkeypatch.setattr(ev,"candidates",lambda *a,**k:["fixture"])
    m=pd.DataFrame([dict(model="residual_lstm",rows=1,mae=10.,rmse=10.,wape_pct=10.,bias=-10.)])
    p=pd.DataFrame([dict(model="residual_lstm",seed=42,org_code="PA",target_period="2025-01-01",origin_period="2024-11-01",decision_date="2024-12-31",baseline=95.,correction=-5.,prediction=90.,actual=100.)])
    tables=dict(metrics=m,monthly_metrics=m.assign(target_period="2025-01-01"),seed_metrics=m.assign(seed=42),paired_provider_bootstrap=pd.DataFrame([dict(candidate="residual_lstm",reference="E01c",mae_difference=-1.)]),training_curves=pd.DataFrame([dict(model="residual_lstm",seed=42,epoch=1,scaled_train_mae=.1)]),predictions=p)
    monkeypatch.setattr(ev,"load_forecasts",lambda *a,**k:dict(tables=tables,run="fixture",metadata_sha256="0"*64))
    at=AppTest.from_file(str(ROOT/"app/streamlit_app.py"),default_timeout=60).run()
    at.radio(key="page").set_value("09 · Neural forecasting laboratory").run()
    assert not at.exception and not at.error
    assert any(x.label=="Final forecast" for x in at.metric)
