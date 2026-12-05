"""Synthetic tests and optional audited N11/N12 local integration."""
import numpy as np
import pandas as pd
import pytest
from src.data import unsupervised_features as u
from src.models import hierarchical_clustering as h
from src.models import kmeans_clustering as km


def fixture():
    n=30
    codes=np.repeat([f"P{i}" for i in range(10)],3)
    dates=np.tile(pd.date_range("2024-01-01",periods=3,freq="MS"),10)
    x=np.r_[np.linspace(-4,-3,15),np.linspace(3,4,15)]
    raw=pd.DataFrame({"org_code":codes,"origin_period":dates})
    for i,col in enumerate(u.FEATURES):
        raw[col]=x+10+i
    cols=list(u.FEATURE_SETS["FS03-R"])
    matrix=raw[h.KEY+cols].copy()
    key="FS03-R_native_P01"
    alias="FS03-R_common_P01"
    cfg={"feature_set":"FS03-R","population":"native","method":"P01"}
    return {"profiles":raw,"matrices":{key:matrix,alias:matrix.copy()},
        "meta":{"configurations":{key:cfg,alias:{**cfg,"population":"common"}},
                "sha256":{f"{key}/matrix.csv":"same",f"{alias}/matrix.csv":"same"}}}


@pytest.mark.parametrize("method",h.LINKAGES)
def test_tree_exact_cuts_and_determinism(method):
    x=np.arange(30,dtype=float).reshape(15,2)
    tree=h.make_tree(x,method)
    assert tree.shape==(14,4)
    np.testing.assert_array_equal(tree,h.make_tree(x,method))
    for k in h.KS:
        assert len(np.unique(h.labels_at(tree,k)))==k


def test_invalid_input_and_k():
    with pytest.raises(ValueError):
        h.make_tree([[0],[np.nan]],"ward")
    with pytest.raises(ValueError):
        h.make_tree([[0],[1]],"unknown")
    with pytest.raises(ValueError):
        h.labels_at(h.make_tree([[0],[1],[2]],"ward"),8)


def test_centroid_proxy():
    x=np.array([[0.],[1.],[10.],[11.]])
    labels=np.array([0,0,1,1])
    centres=h.centres_for(x,labels,2)
    np.testing.assert_allclose(centres,[[.5],[10.5]])
    np.testing.assert_array_equal(h.nearest_centroid(x,centres),labels)


def test_grid_aliases_profiles_and_stability():
    v=fixture()
    tables,trees=h.run_experiments(v,ks=(2,),repeats=2)
    assert len(tables["metrics"])==4
    assert len(tables["assignments"])==60
    assert len(tables["profiles"])==2*2*8
    assert len(tables["stability"])==4
    assert len(trees)==2
    assert tables["metrics"].silhouette.gt(.8).all()
    assert tables["stability"].sample_providers.eq(8).all()
    assert tables["stability"].sample_rows.eq(24).all()
    assert tables["stability"].ari.between(-1,1).all()
    assert tables["metrics"].centroid_proxy_agreement.between(0,1).all()
    assert tables["profiles"].valid_n.eq(tables["profiles"].rows).all()
    again,_=h.run_experiments(v,ks=(2,),repeats=2)
    for name in tables:
        pd.testing.assert_frame_equal(tables[name],again[name])


def test_matched_comparison_and_unmatched_rejected():
    v=fixture()
    tables,_=h.run_experiments(v,ks=(2,),repeats=1)
    baseline=km.run_experiments(v,ks=(2,),stability_repeats=1)["metrics"]
    result=h.compare_kmeans(tables["metrics"],baseline)
    assert len(result)==4
    assert result.delta_silhouette.notna().all()
    with pytest.raises(ValueError,match="Unmatched"):
        h.compare_kmeans(tables["metrics"],baseline.assign(matrix_sha256="different"))


def test_future_origins_rejected():
    v=fixture()
    for frame in v["matrices"].values():
        frame["origin_period"]+=pd.DateOffset(years=2)
    with pytest.raises(ValueError,match="Non-development"):
        h.run_experiments(v,ks=(2,),repeats=1)


def test_missing_n12_evidence(tmp_path):
    with pytest.raises(ValueError,match="exactly one"):
        h.verify_kmeans(tmp_path,{})
    with pytest.raises(ValueError,match="Invalid N12"):
        h.verify_kmeans(tmp_path,{},"../bad")


def test_real_audited_inputs_if_present():
    from pathlib import Path
    repo=Path(__file__).resolve().parents[1]
    if not (repo/"outputs/unsupervised/features"/km.AUDITED_RUN/"feature_contract.json").is_file():
        pytest.skip("Audited N11 run absent")
    if not list((repo/"outputs/unsupervised/kmeans").glob("*/kmeans_metadata.json")):
        pytest.skip("N12 run absent")
    verified=km.verify_run(repo)
    baseline=h.verify_kmeans(repo,verified)
    assert len(baseline["metrics"])==294
    assert len(km.experiment_plan(verified))==36
