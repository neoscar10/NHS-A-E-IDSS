"""Synthetic leakage, matched cohort and ablation checks; optional real-data preparation."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.models import hybrid_forecasting as hf


def test_temporal_gaps_and_prefix_invariance():
    raw=pd.DataFrame({"org_code":["A"]*5+["B"],"origin_period":pd.to_datetime(
        ["2024-01-01","2024-02-01","2024-04-01","2024-05-01","2024-06-01","2024-06-01"]),
        "cluster_variable":[0,0,1,1,0,1]})
    full=hf.causal_temporal_features(raw)
    assert full.elapsed_state_months.tolist()==[1,2,1,2,1,1]
    assert full.previous_state_known.tolist()==[0,1,0,1,1,0]
    assert full.cluster_changed.tolist()==[0,0,0,0,1,0]
    prefix=raw[raw.origin_period.le("2024-05-01")]
    pd.testing.assert_frame_equal(hf.causal_temporal_features(prefix),
        full[full.origin_period.le("2024-05-01")].reset_index(drop=True))


def test_feature_contract():
    assert len(hf.CORE)==13
    assert [len(v) for v in hf.FEATURE_SETS.values()]==[13,17,18,21,24]
    for cols in hf.FEATURE_SETS.values():
        assert len(cols)==len(set(cols))
        assert not set(cols)&{"org_code","origin_period","target_period",hf.TARGET_COLUMN,"complete_spell"}
    assert set(hf.RAW).issubset(hf.FEATURE_SETS["E03"])


def synthetic():
    rows=[]
    for t in pd.date_range("2024-01-01","2025-02-01",freq="MS"):
        for i in range(3):
            row={c:float(i+1+t.month) for c in hf.FEATURE_SETS["E06"]}
            row.update(org_code=f"P{i}",origin_period=t-pd.DateOffset(months=2),
                       target_period=t,decision_date=t-pd.Timedelta(days=1),split="validation" if t.year==2025 else "train",
                       evaluation_eligible=True,has_complete_all_features=True,common_complete=True,
                       cluster_variable=i%2)
            row[hf.TARGET_COLUMN]=float(100+i*20+t.month)
            rows.append(row)
    return pd.DataFrame(rows)


def test_cutoff_and_common_cohort():
    df=synthetic()
    df.loc[df.target_period.eq("2025-01-01")&df.org_code.eq("P0"),"common_complete"]=False
    train,test,record=next(hf.monthly_folds(df,[pd.Timestamp("2025-01-01")]))
    assert train.target_period.max()==pd.Timestamp("2024-11-01")
    assert len(test)==2 and record["excluded_incomplete_rows"]==1
    with pytest.raises(ValueError,match="2025"):
        next(hf.monthly_folds(df,[pd.Timestamp("2026-01-01")]))


def test_paired_ridge_run():
    predictions,folds,cohort=hf.run_validation(synthetic(),months=[pd.Timestamp("2025-01-01")],models=["ridge"])
    assert len(predictions)==21
    assert predictions.groupby(["experiment","model"]).size().eq(3).all()
    assert int(cohort.scored.sum())==3
    metrics=hf.metric_table(predictions)
    assert len(metrics)==7
    assert len(hf.paired_ablations(predictions))==6
    assert hf.validation_decision(metrics)["test_used"] is False
    corrupted=predictions.drop(predictions[(predictions.experiment=="E04")].index[0])
    with pytest.raises(ValueError,match="Unpaired"):
        hf.paired_ablations(corrupted)


def test_test_rows_rejected():
    df=synthetic()
    df.loc[0,"target_period"]=pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError,match="2026"):
        next(hf.monthly_folds(df))


def test_audited_inputs_if_present():
    repo=Path(__file__).resolve().parents[1]
    if not (repo/"outputs/features/feature_metadata.json").exists() or not (repo/"outputs/unsupervised/selection"/hf.ct.N15_RUN).exists():
        pytest.skip("Original forecast feature or confirmed selection outputs unavailable")
    df,provenance=hf.prepare_validation(repo)
    assert provenance["matched_n14_validation_assignments"]==1454
    assert df.target_period.max()==pd.Timestamp("2025-12-01")
    assert df.loc[df.target_period.dt.year.eq(2025)&df.evaluation_eligible,"common_complete"].all()
