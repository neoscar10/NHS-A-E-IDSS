"""Synthetic unit checks and optional real notebook 11 integration test."""
import json
import numpy as np
import pandas as pd
import pytest
from src.data import unsupervised_features as u
from src.models import kmeans_clustering as k


def fake_verified():
    codes=np.repeat([f"P{i}" for i in range(6)],3)
    dates=np.tile(pd.date_range("2024-01-01",periods=3,freq="MS"),6)
    vals=np.r_[np.linspace(-3,-2,9),np.linspace(2,3,9)]
    key="FS03-R_native_P01"
    alias="FS03-R_common_P01"
    frame=pd.DataFrame({"org_code":codes,"origin_period":dates})
    for i,col in enumerate(u.FEATURE_SETS["FS03-R"]):
        frame[col]=vals+i*.1
    cfg={"feature_set":"FS03-R","population":"native","method":"P01"}
    return {"matrices":{key:frame,alias:frame.copy()},
            "meta":{"configurations":{key:cfg,alias:{**cfg,"population":"common"}},
                    "sha256":{f"{key}/matrix.csv":"same",f"{alias}/matrix.csv":"same"}}}


def test_checksum_and_path_guard(tmp_path):
    file=tmp_path/"ok.csv"
    file.write_text("abc")
    assert k.checked_file(tmp_path,"ok.csv",k.sha(file))==file
    with pytest.raises(ValueError,match="checksum"):
        k.checked_file(tmp_path,"ok.csv","wrong")
    with pytest.raises(ValueError,match="Unsafe"):
        k.checked_file(tmp_path,"../outside","bad")


def test_future_origin_and_duplicate_rejected():
    frame=fake_verified()["matrices"]["FS03-R_native_P01"]
    with pytest.raises(ValueError,match="Non-development"):
        k.read_keys(frame.assign(origin_period=frame.origin_period+pd.DateOffset(years=2)))
    with pytest.raises(ValueError,match="Duplicate"):
        k.read_keys(pd.concat([frame,frame.iloc[[0]]],ignore_index=True))


def test_aliases_reuse_fit_and_determinism():
    v=fake_verified()
    first=k.run_experiments(v,ks=(2,),stability_repeats=2)
    second=k.run_experiments(v,ks=(2,),stability_repeats=2)
    assert len(first["metrics"])==2
    assert first["metrics"].representative.nunique()==1
    assert len(first["assignments"])==18
    assert len(first["stability"])==2
    assert first["metrics"].silhouette.gt(.8).all()
    assert first["metrics"].actual_clusters.eq(2).all()
    for name in first:
        pd.testing.assert_frame_equal(first[name],second[name])


def test_provider_block_stability():
    frame=fake_verified()["matrices"]["FS03-R_native_P01"]
    x=frame[list(u.FEATURE_SETS["FS03-R"])].to_numpy()
    model=k.fit_model(x,2)
    rows=k.provider_stability(x,frame.org_code.to_numpy(),model.labels_,2,2)
    assert all(r["sample_providers"]==5 and r["sample_rows"]==15 for r in rows)
    assert all(-1<=r["ari"]<=1 for r in rows)


def test_degenerate_metrics_and_invalid_k():
    x=np.array([[0.],[1.],[2.]])
    assert np.isnan(k.score_fit(x,np.zeros(3),np.zeros((3,3)))["silhouette"])
    with pytest.raises(ValueError,match="Invalid k"):
        k.run_experiments(fake_verified(),ks=(9,),stability_repeats=1)


def test_bad_contract_digest_fails_before_reading(tmp_path):
    root=tmp_path/"outputs/unsupervised/features/run"
    root.mkdir(parents=True)
    (root/"feature_contract.json").write_text(json.dumps({}))
    with pytest.raises(ValueError,match="checksum"):
        k.verify_run(tmp_path,"run","wrong")


def test_real_audited_run_if_present():
    from pathlib import Path
    repo=Path(__file__).resolve().parents[1]
    if not (repo/"outputs/unsupervised/features"/k.AUDITED_RUN/"feature_contract.json").is_file():
        pytest.skip("Audited notebook 11 run not available locally")
    v=k.verify_run(repo)
    assert len(v["matrices"])==42
    assert len(k.experiment_plan(v))==36
    assert len(v["profiles"])==2695


def test_synthetic_full_contract_and_tamper(tmp_path):
    from pathlib import Path
    import shutil
    # Exercise real N11 exporter and N12 verifier, without any NHS records.
    repo=tmp_path
    (repo/"docs").mkdir()
    (repo/"src/data").mkdir(parents=True)
    for module in (u,u.exploration):
        shutil.copyfile(module.__file__,repo/"src/data"/Path(module.__file__).name)
    source=repo/"synthetic_m06.csv"
    source.write_text("synthetic fixture only")
    manifest={"dataset":{"sha256":k.sha(source),"repository_relative_path":source.name},
              "provenance":{"m06_run_id":"synthetic"}}
    (repo/"docs/model_input_manifest.json").write_text(json.dumps(manifest))
    profiles=pd.DataFrame({"org_code":np.repeat([f"P{i}" for i in range(6)],3),
                           "origin_period":np.tile(pd.date_range("2024-01-01",periods=3,freq="MS"),6)})
    for i,col in enumerate(u.FEATURES):
        profiles[col]=np.linspace(.01,1.,len(profiles))*(i+1)
    profiles.loc[0,list(u.FEATURES[5:])]=np.nan
    summary,results=u.run_preprocessing(profiles)
    dest=u.export_preprocessing(repo,profiles,summary,results,manifest)
    digest=k.sha(dest/"feature_contract.json")
    verified=k.verify_run(repo,dest.name,digest)
    assert len(verified["matrices"])==42
    assert len(verified["meta"]["sha256"])==128
    assert len(k.experiment_plan(verified))==36
    assert len(verified["profiles"])==18
    changed=dest/"FS03-R_native_P01/matrix.csv"
    changed.write_bytes(changed.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="checksum"):
        k.verify_run(repo,dest.name,digest)
