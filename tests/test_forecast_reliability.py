"""Synthetic reliability/SHAP checks and optional audited input verification."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.models import forecast_reliability as fr
from src.models import retrospective_evaluation as re
from src.models import supervised_models as sm


def lock():
    return {"configurations":[{"experiment":e,"model":"latest_published" if e=="E01" else "hist_gradient_boosting"}
                              for e in fr.EXPERIMENTS]}


def validation():
    rows=[]
    for e in fr.EXPERIMENTS:
        for month in pd.date_range("2025-01-01","2025-12-01",freq="MS"):
            for i in range(4):
                rows.append({"org_code":f"P{i}","target_period":month,"experiment":e,
                             "model":"latest_published" if e=="E01" else "hist_gradient_boosting",
                             fr.TARGET_COLUMN:100.,"prediction":100.+i+month.month})
    return pd.DataFrame(rows)


def test_calibration_fixed_pool():
    val=validation()
    c=fr.calibrate(val,lock())
    assert len(c)==8 and c.calibration_rows.eq(44).all()
    assert c.calibration_end.eq(pd.Timestamp("2025-11-01")).all()
    assert set(c.order_statistic_rank)=={36,43}
    changed=val.copy()
    changed.loc[changed.target_period.dt.month.eq(12),fr.TARGET_COLUMN]=999999.
    pd.testing.assert_frame_equal(c,fr.calibrate(changed,lock()))
    changed.loc[0,"target_period"]=pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError,match="2025"):
        fr.calibrate(changed,lock())


def test_bounds_independent_of_outcomes():
    cal=fr.calibrate(validation(),lock())
    t=validation().loc[lambda d:d.target_period.eq("2025-01-01")].copy()
    t["target_period"]=pd.Timestamp("2026-01-01")
    t["prediction"]=3.
    t[fr.TARGET_COLUMN]=100.
    first=fr.prediction_intervals(t,cal)
    t[fr.TARGET_COLUMN]=4.
    second=fr.prediction_intervals(t,cal)
    pd.testing.assert_frame_equal(first[["lower","upper"]],second[["lower","upper"]])
    assert first.lower.eq(0).all()
    assert not first.covered.any() and second.covered.all()
    assert first.interval_score.ge(first.width).all()
    assert fr.reliability(second).coverage.eq(1.).all()


def test_calibration_missing_population():
    val=validation().iloc[1:]
    with pytest.raises(ValueError,match="Unmatched"):
        fr.calibrate(val,lock())


def test_shap_additivity_and_replay():
    rng=np.random.default_rng(42)
    cols=list(fr.hf.CORE)
    x=pd.DataFrame(rng.normal(size=(160,len(cols))),columns=cols)
    x[fr.TARGET_COLUMN]=100+20*x[cols[0]]+10*x[cols[1]]**2
    train=x.iloc[:120].copy()
    test=x.iloc[120:].copy()
    with threadpool_limits(limits=1):
        model=sm.fit_model("hist_gradient_boosting",train,feature_columns=cols)
        archive=pd.DataFrame({"raw_prediction":model.predict(test[cols])})
        _,values,base,raw,reconstructed=fr.explain_fold(model,test,cols,archive)
        assert values.shape==(40,13)
        np.testing.assert_allclose(base+values.sum(axis=1),raw,atol=1e-5,rtol=1e-7)
        archive["raw_prediction"]+=10
        with pytest.raises(ValueError,match="replay failed"):
            fr.explain_fold(model,test,cols,archive)


def test_audited_inputs_if_present():
    repo=Path(__file__).resolve().parents[1]
    if not (repo/"outputs/models/retrospective_test"/fr.N18_RUN).exists():
        pytest.skip("Original N18 evidence unavailable")
    val,test,lock,provenance=fr.verify_inputs(repo)
    cal=fr.calibrate(val,lock)
    assert provenance["verified_n18_files"]==8
    assert len(test)==4344
    assert len(fr.prediction_intervals(test,cal))==8688
    assert cal.calibration_end.max()<pd.Timestamp("2025-12-01")
