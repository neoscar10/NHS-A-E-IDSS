import numpy as np
import pandas as pd
import pytest
from src.models.expected_utility import Utilities,evaluate,decision_threshold,sensitivity,empirical_probability,residual_pool

U=Utilities(0,-100,-20,-40)

def test_lecture_style_arithmetic():
    assert evaluate(.4,U)["eu_routine"]==pytest.approx(-40)
    assert evaluate(.4,U)["eu_review"]==pytest.approx(-28)
    assert evaluate(.2,U)["preferred_action"]=="routine_planning"
    assert evaluate(.8,U)["preferred_action"]=="contingency_review"
    assert decision_threshold(U)["p_equal"]==pytest.approx(.25)
    assert evaluate(.25,U)["preferred_action"]=="tie"

def test_threshold_edges():
    assert decision_threshold(Utilities(0,0,0,0))["status"]=="all_tie"
    assert decision_threshold(Utilities(0,0,-1,-1))["status"]=="no_crossover"
    assert decision_threshold(Utilities(0,0,-1,-2))["status"]=="no_crossover"
    assert decision_threshold(Utilities(0,-1,0,0))["p_equal"]==0
    assert decision_threshold(Utilities(0,-1,-1,-1))["p_equal"]==1
    assert evaluate(0,U)["eu_routine"]==0
    assert evaluate(1,U)["eu_review"]==-40
    for p in [-.1,1.1,float("nan")]:
        with pytest.raises(ValueError):evaluate(p,U)
    with pytest.raises(ValueError):evaluate(.5,Utilities(0,float("inf"),0,0))

def test_empirical_strict_exceedance():
    r=np.array([-.1,0,.1])
    assert empirical_probability(100,100,100,r)==pytest.approx(1/3)
    assert empirical_probability(100,100,90,r)==pytest.approx(2/3)
    assert empirical_probability(100,100,200,r)==0
    assert empirical_probability(100,100,1,r)==1
    with pytest.raises(ValueError):empirical_probability(100,100,0,r)

def test_sensitivity_contains_crossover():
    s=sensitivity(Utilities(0,-101,-20,-40))
    root=20/81
    assert np.isclose(s.p_above,root).any()
    assert s.p_above.is_monotonic_increasing

def test_calibration_excludes_december_and_future():
    p=pd.DataFrame({"model":"residual_lstm","seed":42,"org_code":np.tile([f"P{i}" for i in range(121)],11),
        "target_period":np.repeat(pd.date_range("2025-01-01",periods=11,freq="MS"),121),
        "actual":110.,"prediction":100.,"baseline":100.})
    future=p.iloc[:1].assign(target_period=pd.Timestamp("2025-12-01"),actual=999999.)
    np.testing.assert_allclose(residual_pool(pd.concat([p,future]),"residual_lstm"),.1)
    with pytest.raises(ValueError):residual_pool(p.iloc[:-1],"residual_lstm")
