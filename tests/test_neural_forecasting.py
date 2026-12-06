import numpy as np
import pandas as pd
import pytest
torch = pytest.importorskip("torch")
from src.models.neural_forecasting import make_model, fit_predict, history_matrix, metrics, calendar_baseline, MODELS

@pytest.mark.parametrize("name", MODELS)
def test_architecture_and_training(name):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24,13))
    y = 1000 + 20*x[:,0]
    h = rng.uniform(800,1200,size=(24,12))
    raw, loss, params = fit_predict(name,x[:18],y[:18],x[18:],h[:18],h[18:],epochs=2)
    assert raw.shape == (6,) and np.isfinite(raw).all()
    assert len(loss)==2 and params>0
    repeat, _, _ = fit_predict(name,x[:18],y[:18],x[18:],h[:18],h[18:],epochs=2)
    np.testing.assert_allclose(raw,repeat,rtol=0,atol=1e-6)

def fixture():
    dates = pd.date_range("2024-01-01",periods=14,freq="MS")
    cal = pd.DataFrame({"org_code":"A","period":dates,"is_observed":True,"type1_attendances":np.arange(100,114)})
    rows = pd.DataFrame({"org_code":["A"],"origin_period":[dates[11]],"target_period":[dates[13]],"type1_origin":[111]})
    return cal, rows

def test_sequence_and_future_invariance():
    cal,rows = fixture()
    seq = history_matrix(cal,rows)
    np.testing.assert_array_equal(seq,[np.arange(100,112)])
    cal.loc[cal.period>rows.origin_period.iloc[0],"type1_attendances"]=999999
    np.testing.assert_array_equal(history_matrix(cal,rows),seq)

def test_missing_month_rejected():
    cal,rows = fixture()
    cal.loc[4,"is_observed"]=False
    with pytest.raises(ValueError,match="Missing"):
        history_matrix(cal,rows)

def test_cutoff_rejected():
    cal,rows = fixture()
    rows["target_period"]=pd.Timestamp("2025-01-01")
    with pytest.raises(ValueError,match="cutoff"):
        history_matrix(cal,rows)

def test_metrics_and_calendar():
    assert metrics([100,200],[90,220])["mae"]==15
    assert metrics([100,200],[90,220])["bias"]==5
    cal,rows=fixture()
    assert np.isfinite(calendar_baseline(rows,history_matrix(cal,rows))).all()
