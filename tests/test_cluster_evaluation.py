"""Synthetic tests for frozen evaluation and temporal guards."""
import numpy as np
import pandas as pd
import pytest
from src.models import cluster_evaluation as e
from src.data import unsupervised_features as u


def raw_fixture():
    dates=pd.date_range("2024-11-01",periods=12,freq="MS")
    raw=pd.DataFrame({"org_code":np.repeat(["P1","P2"],12),"origin_period":np.tile(dates,2)})
    for i,col in enumerate(u.FEATURES):
        raw[col]=np.arange(len(raw),dtype=float)+i+1
    raw["target_period"]=raw.origin_period+pd.DateOffset(months=2)
    raw["history_start"]=raw.origin_period-pd.DateOffset(months=11)
    return raw


def config(method):
    cols=list(u.FEATURE_SETS["FS03-R"])
    return {"columns":cols,"feature_set":"FS03-R","population":"native","method":method,
        "centre":[1.,2.,3.,4.],"scale":[2.,3.,4.,5.]}


def test_shortlist_matched():
    assert len(e.CANDIDATES)==12
    assert len(set(e.CANDIDATES))==12
    for method,k in e.GROUPS:
        assert {a for c,kk,a in e.CANDIDATES if c.endswith(method) and kk==k}==set(e.ALGORITHMS)


def test_target_year_guard():
    raw=raw_fixture()
    e.validate_period(raw)
    with pytest.raises(ValueError,match="2025"):
        e.validate_period(raw.assign(origin_period=raw.origin_period+pd.DateOffset(years=1)))
    with pytest.raises(ValueError,match="2025"):
        e.validate_period(raw.assign(origin_period=pd.Timestamp("2024-10-01"),org_code=[str(i) for i in range(len(raw))]))
    with pytest.raises(ValueError,match="Target period"):
        e.validate_period(raw.assign(target_period=pd.Timestamp("2025-01-01")))


@pytest.mark.parametrize("method",["P01","P02","P03"])
def test_frozen_transform(method):
    raw=raw_fixture()
    cfg=config(method)
    keys,x,mask=e.frozen_transform(raw,cfg)
    values=raw[cfg["columns"]]
    if method=="P02":
        values=u.log_demand(values)
    np.testing.assert_allclose(x,(values.to_numpy()-cfg["centre"])/cfg["scale"])
    assert len(keys)==len(raw) and mask.all()
    assert cfg["centre"]==[1.,2.,3.,4.]


def test_missing_feature_not_imputed():
    raw=raw_fixture()
    raw.loc[0,u.FEATURES[0]]=np.nan
    keys,x,mask=e.frozen_transform(raw,config("P03"))
    assert len(keys)==len(raw)-1 and not mask.iloc[0]


def test_nearest_centroid_margin_and_balance():
    x=np.array([[0.],[1.],[10.],[11.]])
    labels,distance,margin=e.assign(x,np.array([[0.],[10.]]))
    np.testing.assert_array_equal(labels,[0,0,1,1])
    np.testing.assert_allclose(distance,[0,1,0,1])
    assert (margin>=0).all()
    bal=e.cluster_balance(pd.DataFrame({"org_code":["A","A","B","C"]}),labels,2)
    assert bal[0]["providers"]==1
    assert not e.size_pass(bal,4)


def test_temporal_uses_frozen_centres():
    raw=raw_fixture()
    cfg=config("P03")
    _,x,_=e.frozen_transform(raw,cfg)
    model={"id":"test","cfg":cfg,"centres":np.vstack([x[0],x[-1]]),"limits":np.array([1.,1.]),"k":2}
    before=model["centres"].copy()
    result,a,ledger,bal,monthly,shares=e.temporal_evaluate(raw,model)
    assert result["coverage"]==1
    assert a.target_period.dt.year.eq(2025).all()
    assert len(ledger)==len(raw) and len(monthly)==12
    assert sum(r["rows"] for r in bal)==len(raw)
    np.testing.assert_array_equal(model["centres"],before)
    with pytest.raises(ValueError,match="2025"):
        e.temporal_evaluate(raw.assign(origin_period=raw.origin_period+pd.DateOffset(years=1)),model)


def test_full_pipeline_provider_blocks():
    raw=raw_fixture()
    # Ten synthetic providers, three development origins each.
    raw=pd.DataFrame({"org_code":np.repeat([f"P{i}" for i in range(10)],3),
        "origin_period":np.tile(pd.date_range("2024-01-01",periods=3,freq="MS"),10)})
    for i,col in enumerate(u.FEATURES):
        raw[col]=np.r_[np.linspace(1,2,15),np.linspace(10,11,15)]+i
    fitted=u.fit_preprocessor(raw,"FS03-R","P03")
    matrix,_=u.transform_profiles(raw,fitted)
    x=matrix[list(fitted["columns"])].to_numpy()
    labels=np.repeat([0,1],15)
    model={"id":"test","matrix":matrix,"k":2,"algorithm":"ward","cfg":fitted,"labels":labels,"proxy":labels}
    result=e.full_pipeline_stability(raw,model,repeats=2)
    assert len(result)==2
    assert all(r["sample_providers"]==8 and r["omitted_providers"]==2 and r["omitted_rows"]==6 for r in result)


def test_audited_inputs_if_present():
    from pathlib import Path
    from src.models import kmeans_clustering as km
    repo=Path(__file__).resolve().parents[1]
    if not (repo/"outputs/unsupervised/hierarchical"/e.N13_RUN/"hierarchical_metadata.json").is_file():
        pytest.skip("Audited N13 run unavailable locally")
    verified=km.verify_run(repo)
    evidence=e.load_evidence(repo,verified)
    assert len(evidence["comparison"])==588
    raw=e.validation_profiles(repo,verified)
    assert raw.target_period.dt.year.eq(2025).all()
