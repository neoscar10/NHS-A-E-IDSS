import numpy as np
import pytest
from src.models.decision_probability import probability_summary,reliability_bins,policy_record,threshold_for

def test_brier():
    assert probability_summary([0,1],[0,1])["brier"]==0
    assert probability_summary([1,0],[0,1])["brier"]==1
    assert probability_summary([.5,.5],[0,1])["brier"]==.25
    with pytest.raises(ValueError):probability_summary([1.1],[1])
    with pytest.raises(ValueError):probability_summary([.2],[2])

def test_bins():
    b=reliability_bins([0,.1,.99,1],[0,0,1,1])
    assert b.rows.sum()==4 and b.iloc[0].rows==1 and b.iloc[1].rows==1 and b.iloc[9].rows==2
    assert np.isnan(b.iloc[5].event_rate)

def test_utility_accounting():
    assert policy_record(.25,1)["preferred_action"]=="tie"
    assert policy_record(.25,1)["accounting_action"]=="routine"
    assert policy_record(.25,1)["oracle_regret"]==60
    assert policy_record(.4,0)["hypothetical_utility"]==-20
    assert policy_record(.4,1)["oracle_regret"]==0

def test_threshold():
    np.testing.assert_allclose(threshold_for([0,100],1.05),[1.05,105])
    with pytest.raises(ValueError):threshold_for([-1],1)
