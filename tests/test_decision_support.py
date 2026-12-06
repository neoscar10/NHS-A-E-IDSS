"""N20 unit tests and optional audited integration tests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.models import decision_support as ds

def calibration():
    return pd.DataFrame({"experiment":["E02","E02"],"model":["hgb","hgb"],"level":[.8,.95],
                         "half_width":[10.,20.],"calibration_rows":[100,100],
                         "calibration_end":[pd.Timestamp("2025-11-01")]*2})

def test_intervals():
    result=ds.interval_bounds(5,calibration(),"E02","hgb")
    assert [(i["lower"],i["upper"]) for i in result]==[(0.,15.),(0.,25.)]
    with pytest.raises(ValueError):
        ds.interval_bounds(-1,calibration(),"E02","hgb")
    with pytest.raises(ValueError):
        ds.interval_bounds(5,calibration().iloc[:1],"E02","hgb")

def test_profile_and_descriptive_warning():
    row={"cluster_variable":0,"cluster_distance":4.,"cluster_margin":.2,"cluster_outside_envelope":1}
    model={"distance_p95":[3.,8.]}
    p=ds.profile_context(row,model)
    assert p["outside_development_envelope"] is True
    envelope=pd.DataFrame({"experiment":["E02"],"model":["hgb"],"level":[.8],
            "cluster_outside_envelope":[1],"coverage":[.7],"mae":[500.],"rows":[10],"providers":[3]})
    context=ds.reliability_context(p,envelope,"E02","hgb")
    assert context["diagnostic_only"] is True
    assert context["historical_group"][0]["rows"]==10
    row["cluster_outside_envelope"]=0
    with pytest.raises(ValueError,match="indicator"):
        ds.profile_context(row,model)

def test_explanation_additivity_and_clipping():
    result=ds.explanation_payload(-5,0,10,["a","b"],[1,2],[-20,5])
    assert result["clipping_adjustment"]==5
    assert result["contributions"][0]["feature"]=="a"
    json.dumps(result,allow_nan=False)
    with pytest.raises(AssertionError):
        ds.explanation_payload(-5,0,10,["a","b"],[1,2],[-2,5])

def synthetic():
    rows=[]
    for t in pd.date_range("2025-08-01","2026-11-01",freq="MS"):
        for i in range(2):
            future=t>=pd.Timestamp("2026-10-01")
            rows.append(dict(org_code=f"P{i}",target_period=t,origin_period=t-pd.DateOffset(months=2),
                decision_date=t-pd.Timedelta(days=1),split="future_unlabelled" if future else "test",
                evaluation_eligible=not future,target_observed=not future,common_complete=True,
                has_complete_all_features=True,**{ds.TARGET_COLUMN:np.nan if future else 100.}))
    return pd.DataFrame(rows)

def test_snapshot_cutoff_and_unlabelled_inference():
    df=synthetic()
    train,forecast,cutoff=ds.snapshot_fold(df,"2026-10-01")
    assert cutoff==pd.Timestamp("2026-08-01")
    assert train.target_period.max()==cutoff
    assert len(forecast)==2 and forecast[ds.TARGET_COLUMN].isna().all()
    assert not forecast.evaluation_eligible.any()
    df.loc[df.target_period.eq("2026-10-01")&df.org_code.eq("P1"),"common_complete"]=False
    assert len(ds.snapshot_fold(df,"2026-10-01")[1])==1
    df.loc[df.target_period.eq("2026-10-01"),ds.TARGET_COLUMN]=100
    with pytest.raises(ValueError,match="violation"):
        ds.snapshot_fold(df,"2026-10-01")

def test_scope_rejected():
    with pytest.raises(ValueError):
        ds.snapshot_fold(synthetic(),"2026-12-01")
    with pytest.raises(ValueError):
        ds.month_start("2026-10-15")

def test_unavailable_no_zero():
    engine=ds.DecisionSupportEngine.__new__(ds.DecisionSupportEngine)
    result=engine._unavailable("unknown",pd.Timestamp("2026-10-01"),"E02","snapshot","not eligible")
    assert result["status"]=="unavailable" and result["prediction"] is None
    json.dumps(result,allow_nan=False)

def test_audited_integration_if_present():
    repo=Path(__file__).resolve().parents[1]
    if not (repo/"outputs/models/reliability"/ds.N19_RUN).exists():
        pytest.skip("Original N19 evidence unavailable")
    engine=ds.DecisionSupportEngine(repo)
    case=engine.available_cases().iloc[0]
    r=engine.get_retrospective(case.org_code,case.target_period)
    assert "retrospective_outcome" not in r and len(r["prediction_intervals"])==2
    with_actual=engine.get_retrospective(case.org_code,case.target_period,include_observed=True)
    assert with_actual["prediction"]==r["prediction"]
    assert "retrospective_outcome" in with_actual
    assert engine.get_retrospective("NOT_A_PROVIDER",case.target_period)["prediction"] is None
    candidates=engine.available_cases("snapshot").loc[lambda d:d.common_complete]
    assert not candidates.empty
    first=candidates.iloc[0]
    forecast=engine.get_snapshot_forecast(first.org_code,first.target_period,"E01")
    assert forecast["mode"]=="snapshot" and forecast["status"]=="available"
    assert "retrospective_outcome" not in forecast
    json.dumps(forecast,allow_nan=False)
