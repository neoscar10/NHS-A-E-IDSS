import hashlib
import json
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from app import decision_evidence as de, ui_data
from scripts.repair_v14_evidence import repair
ROOT=Path(__file__).resolve().parents[1]

def test_repair_exact_only(tmp_path):
    for stage in ("benchmarks","n24_reliability","n25_decision_population"):
        p=tmp_path/"results/v14"/stage;p.mkdir(parents=True)
        (p/"metrics.csv").write_bytes(b"a\r\n1\r\n")
        (p/"metadata.json").write_text(json.dumps({"sha256":{"metrics.csv":hashlib.sha256(b"a\n1\n").hexdigest()}}))
    p=tmp_path/"results/v14/benchmarks/metrics.csv"
    repair(tmp_path)
    assert p.read_bytes()==b"a\r\n1\r\n"
    repair(tmp_path,True)
    assert p.read_bytes()==b"a\n1\n"
    assert list((tmp_path/".work").rglob("metrics.csv"))
    p.write_bytes(b"a\n2\n")
    with pytest.raises(ValueError,match="Unresolved"):repair(tmp_path,True)
    assert p.read_bytes()==b"a\n2\n"

def test_manual_decision_and_missing_probability(monkeypatch):
    monkeypatch.setattr(de,"runs",lambda repo:[])
    def absent(repo):raise FileNotFoundError("N20 missing")
    monkeypatch.setattr(ui_data,"load_engine",absent)
    at=AppTest.from_file(str(ROOT/"app/streamlit_app.py"),default_timeout=60).run()
    at.radio(key="page").set_value("12 · Decision network and expected utility").run()
    assert not at.exception and not at.error
    assert any(m.label=="EU · routine" and m.value=="-40.00" for m in at.metric)
    at.slider(key="v16_manual_p").set_value(20).run()
    assert not at.exception and any(m.label=="EU · routine" and m.value=="-20.00" for m in at.metric)
    at.radio(key="page").set_value("13 · Probability and decision evaluation").run()
    assert not at.exception and not at.error and not at.metric
    assert any("N31 evidence unavailable" in x.value for x in at.info)

def test_recomputed_evidence_mismatch():
    a=pd.DataFrame({"id":["A"],"prob":[.3]})
    de.compare_frames(a,a,["id"])
    with pytest.raises(ValueError,match="calculation mismatch"):
        de.compare_frames(a,a.assign(prob=.4),["id"])

def test_n31_replay_and_render(tmp_path,monkeypatch):
    # Synthetic full-size cohort; not NHS evidence. Real N31 generation and UI
    # recomputation use identical source interfaces; no hard-coded result table.
    import numpy as np
    from app import neural_evidence as ev, decision_panel
    from src.models import decision_probability as dp
    def frame(year,months):
        rows=[]
        for month in pd.date_range(f"{year}-01-01",periods=months,freq="MS"):
            for i in range(121):
                baseline=100.+i
                actual=baseline+(i%9-4)*2
                for model,seed,correction in (("E01c",-1,0),("residual_lstm",42,2),("residual_mlp",42,-2)):
                    rows.append({"org_code":f"P{i:03d}","target_period":str(month.date()),
                        "origin_period":str((month-pd.DateOffset(months=2)).date()),
                        "decision_date":str((month-pd.Timedelta(days=1)).date()),
                        "actual":actual,"prediction":baseline+correction,"baseline":baseline,
                        "model":model,"seed":seed})
        return pd.DataFrame(rows)
    val=frame(2025,12)
    test=frame(2026,9)
    # Use three omissions from 1089 = 121 x 9 to match the fixed gate.
    test=test.loc[~(test.org_code.eq("P120")&test.target_period.isin(["2026-07-01","2026-08-01","2026-09-01"]))]
    v={"run":"validation","metadata_sha256":"1"*64,"tables":{"predictions":val}}
    t={"run":"test","metadata_sha256":"2"*64,"tables":{"predictions":test}}
    b={"run":"reliability","metadata_sha256":"3"*64,"metadata":{"validation_run":"validation","test_run":"test","validation_metadata_sha256":"1"*64,"test_metadata_sha256":"2"*64}}
    monkeypatch.setattr(ev,"load_reliability",lambda *a,**k:b)
    monkeypatch.setattr(ev,"load_forecasts",lambda repo,stage,run,partition:v if partition=="validation" else t)
    dest,_=dp.run(tmp_path,reliability_run="reliability")
    loaded=de.load_probability(tmp_path,dest.name)
    assert len(loaded["tables"]["probability_predictions"])==1086*4*3
    monkeypatch.setattr(decision_panel,"ROOT",tmp_path)
    monkeypatch.setattr(ui_data,"load_engine",lambda repo: (_ for _ in ()).throw(FileNotFoundError("N20 absent")))
    at=AppTest.from_file(str(ROOT/"app/streamlit_app.py"),default_timeout=120).run()
    at.radio(key="page").set_value("13 · Probability and decision evaluation").run()
    assert not at.exception and not at.error and not at.warning
    assert at.dataframe
    for ratio in (.95,1.05,1.0):
        at.radio(key="v16_probability_ratio").set_value(ratio).run()
        assert not at.exception and not at.error and not at.warning
    monkeypatch.setattr(ev,"candidates",lambda *a,**k:["reliability"])
    at.radio(key="page").set_value("12 · Decision network and expected utility").run()
    at.radio(key="v16_mode").set_value("Archived forecast residual scenarios").run()
    assert not at.exception and not at.error and not at.warning
    assert not any(m.label=="EU · routine" for m in at.metric)
    at.number_input(key="v16_threshold").set_value(100.0)
    at.checkbox(key="v16_threshold_confirm").check().run()
    assert not at.exception and not at.error and not at.warning
    from src.models import expected_utility as eu
    p=eu.empirical_probability(102.,100.,100.,eu.residual_pool(val,"residual_lstm"))
    expected=eu.evaluate(p,dp.U)
    assert any(m.label=="Above-threshold probability" and m.value==f"{p:.2%}" for m in at.metric)
    assert any(m.label=="EU · routine" and m.value==f'{expected["eu_routine"]:.2f}' for m in at.metric)
    # A checksum alone is not enough: replay must reject internally inconsistent data.
    p=dest/"probability_metrics.csv"
    altered=pd.read_csv(p);altered.loc[0,"brier"]+=.01;altered.to_csv(p,index=False)
    m=json.loads((dest/"metadata.json").read_text());m["sha256"][p.name]=ev.sha(p)
    (dest/"metadata.json").write_text(json.dumps(m))
    with pytest.raises(ValueError,match="calculation mismatch"):
        de.load_probability(tmp_path,dest.name)

def test_n31_metadata_writer_contract():
    # Exact settings from the original N31 archive; no relaxed aliases.
    m={"stage":"N31","seed":42,"calibration_end":"2025-11-01",
       "calibration_rows_per_model":1331,"test_rows_per_model_threshold":1086,
       "primary_ratio":1.0,"threshold_ratios":[1.0,.95,1.05],
       "utilities":{"routine_within":0,"routine_above":-100,"review_within":-20,"review_above":-40},
       "threshold_definition":"ratio * max(E01c, 1); strict exceedance",
       "tie_accounting":"routine; ties remain visible"}
    de.validate_settings(m)
    for key,value in (("tie_accounting","review"),("threshold_ratios",[1.0]),("seed",43),
                      ("threshold_definition","actual capacity"),("calibration_end","2025-12-01")):
        with pytest.raises(ValueError,match=key):de.validate_settings({**m,key:value})
