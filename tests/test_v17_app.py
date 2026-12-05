"""V1.7 matched aggregate comparison and neural route regression checks."""
from pathlib import Path
import hashlib

import pytest
from streamlit.testing.v1 import AppTest
from app import integrated_research as ir, ui_data

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize("year,rows",[(2025,1452),(2026,1086)])
def test_matched_comparison(year,rows):
    data,actual=ir.comparison(ROOT,year)
    assert data.Cases.eq(rows).all()
    assert actual>0
    assert data.model.is_unique
    assert {"residual_lstm","residual_mlp","E01c","E01b"} <= set(data.model)
    assert ((data.MAE*100/actual-data.WAPE).abs()<.001).all()
    if year==2026:
        assert not data.Model.str.contains("Random Forest|Ridge regression").any()
    else:
        assert data.Model.str.contains("Random Forest").any()
    fixed,_=ir.comparison(ROOT,year,seed_mean=False)
    assert set(fixed.model)==set(data.model)
    assert fixed.loc[fixed.model.eq("residual_mlp"),"MAE"].iloc[0] != data.loc[data.model.eq("residual_mlp"),"MAE"].iloc[0]

def test_fingerprint(tmp_path):
    raw=b"x\n1\n"
    digest=hashlib.sha256(raw).hexdigest()
    path=tmp_path/"test.csv"
    path.write_bytes(raw.replace(b"\n",b"\r\n"))
    assert ir.verified_csv(path,digest).x.iloc[0]==1
    path.write_bytes(b"x\n2\n")
    with pytest.raises(ValueError,match="Fingerprint"):
        ir.verified_csv(path,digest)

def test_overview_and_missing_neural_route(monkeypatch):
    monkeypatch.setattr(ui_data,"load_engine",lambda repo: (_ for _ in ()).throw(FileNotFoundError("N20 absent")))
    monkeypatch.setattr(ir.ne,"candidates",lambda *a,**k:[])
    app=AppTest.from_file(str(ROOT/"app/streamlit_app.py"),default_timeout=60).run()
    assert not app.exception and not app.error
    assert any(m.label=="Mean actual monthly demand" for m in app.metric)
    app.radio(key="v17_period").set_value(2026).run()
    assert not app.exception and not app.error
    for page,key in [("02 · Demand forecasting","v17_forecast_route"),("07 · Decision recommendations","v17_decision_route")]:
        app.radio(key="page").set_value(page).run()
        app.radio(key=key).set_value("Neural / calendar research").run()
        assert not app.exception and not app.error
        assert any("Archived neural evidence unavailable" in item.value for item in app.info)
