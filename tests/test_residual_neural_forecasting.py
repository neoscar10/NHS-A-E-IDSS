import numpy as np
import pandas as pd
import pytest
pytest.importorskip("torch")
from src.models.residual_neural_forecasting import residual_targets, combine_forecast, paired_bootstrap

def test_residual_identity_and_clipping():
    b=np.array([100.,200.,300.])
    y=np.array([80.,250.,300.])
    r=residual_targets(y,b)
    np.testing.assert_array_equal(r,[-20,50,0])
    raw,p=combine_forecast(b,r)
    np.testing.assert_array_equal(p,y)
    np.testing.assert_array_equal(combine_forecast([100],[-120])[1],[0])

def test_invalid_inputs():
    with pytest.raises(ValueError):
        residual_targets([100],[np.nan])
    with pytest.raises(ValueError):
        combine_forecast([100,200],[5])

def test_bootstrap_matched_blocks():
    a=pd.DataFrame({"org_code":["A","A","B"],"target_period":["1","2","1"],"actual":[100,110,120],"prediction":[100,110,120],"model":"residual_mlp"})
    b=a.assign(prediction=a.actual+10,model="E01c")
    p=pd.concat([a,b])
    result=paired_bootstrap(p,"residual_mlp",draws=100)
    assert result["mae_difference"]==result["ci95_low"]==result["ci95_high"]==-10
    assert result["providers"]==2
    with pytest.raises(ValueError):
        paired_bootstrap(pd.concat([a,b.iloc[:2]]),"residual_mlp",draws=10)
