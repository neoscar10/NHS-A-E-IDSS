import numpy as np
import pandas as pd
import pytest
torch=pytest.importorskip("torch")
from src.models.neural_reliability import quantile_rank,integrated_gradients,evaluate_intervals,MODELS

def test_rank():
    assert quantile_rank(np.arange(1,21),.8)==17
    with pytest.raises(ValueError): quantile_rank([1],.95)

def test_linear_integrated_gradients():
    class Linear(torch.nn.Module):
        def forward(self,x,h): return 2*x[:,0]-3*x[:,1]+5
    x=torch.tensor([[2.,4.],[-1.,3.]])
    a,h=integrated_gradients(Linear(),x,steps=8)
    torch.testing.assert_close(a,x*torch.tensor([2.,-3.]))
    assert h is None

def test_fixed_calibration_and_scale():
    c=pd.DataFrame({"model":np.repeat(MODELS,20),"target_period":pd.Timestamp("2025-11-01"),"origin_period":pd.Timestamp("2025-09-01"),
                    "actual":110.,"prediction":100.,"baseline":100.,"historical_daily_mean":10.,"historical_daily_cv":.1})
    t=c.iloc[[0,20,40]].assign(target_period=pd.Timestamp("2026-01-01"),origin_period=pd.Timestamp("2025-11-01"),baseline=200.,prediction=200.,actual=220.)
    p,params,_=evaluate_intervals(c,t)
    assert len(p)==12
    assert p.loc[p.method.eq("relative_baseline"),"covered"].all()
    assert not p.loc[p.method.eq("absolute"),"covered"].any()
    with pytest.raises(ValueError): evaluate_intervals(c,t.assign(origin_period=pd.Timestamp("2025-10-01")))
