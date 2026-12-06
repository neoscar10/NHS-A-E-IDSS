"""Synthetic lock, publication cutoff, paired evaluation and optional real-data audit."""
from pathlib import Path
import copy
import json
import numpy as np
import pandas as pd
import pytest

from src.models import retrospective_evaluation as re

REPO=Path(__file__).resolve().parents[1]


def lock():
    return json.loads((REPO/re.LOCK_PATH).read_text(encoding="utf-8"))


def synthetic():
    rows=[]
    for t in pd.date_range("2024-01-01","2026-02-01",freq="MS"):
        for i in range(4):
            row={c:float(i+1+t.month) for c in re.hf.FEATURE_SETS["E06"]}
            row.update(org_code=f"P{i}",origin_period=t-pd.DateOffset(months=2),
                       target_period=t,decision_date=t-pd.Timedelta(days=1),
                       split="test" if t.year==2026 else ("validation" if t.year==2025 else "train"),
                       evaluation_eligible=True,has_complete_all_features=True,common_complete=True,
                       cluster_variable=i%2,cluster_outside_envelope=0)
            row[re.TARGET_COLUMN]=float(100+i*20+t.month)
            rows.append(row)
    return pd.DataFrame(rows)


def test_lock():
    spec=re.validate_lock(lock())
    assert [s["experiment"] for s in spec["configurations"]]==["E01","E02","E03","E05"]
    assert [len(s["features"]) for s in spec["configurations"]]==[1,13,17,21]
    for change in ("features","params","scope"):
        bad=copy.deepcopy(spec)
        if change=="features":
            bad["configurations"][-1]["features"].append("cluster_changed")
        elif change=="params":
            bad["model_params"]["max_iter"]=201
        else:
            bad["target_end"]="2026-10-01"
        with pytest.raises(ValueError,match="Frozen"):
            re.validate_lock(bad)


def test_publication_cutoff():
    df=synthetic()
    train,test,record=next(re.monthly_folds(df,[pd.Timestamp("2026-01-01")]))
    assert train.target_period.max()==pd.Timestamp("2025-11-01")
    assert test.origin_period.eq("2025-11-01").all()
    train,test,record=next(re.monthly_folds(df,[pd.Timestamp("2026-02-01")]))
    assert train.target_period.max()==pd.Timestamp("2025-12-01")
    with pytest.raises(ValueError,match="2026"):
        next(re.monthly_folds(df,[pd.Timestamp("2025-12-01")]))


def test_common_cohort_and_unlabelled():
    df=synthetic()
    mask=df.target_period.eq("2026-01-01")
    df.loc[mask & df.org_code.eq("P0"),"common_complete"]=False
    df.loc[mask & df.org_code.eq("P1"),"evaluation_eligible"]=False
    df.loc[mask & df.org_code.eq("P1"),re.TARGET_COLUMN]=np.nan
    train,test,record=next(re.monthly_folds(df,[pd.Timestamp("2026-01-01")]))
    assert len(test)==2
    assert record["excluded_incomplete_rows"]==1
    assert record["unobserved_target_rows"]==1


def test_run_and_paired_comparison():
    spec=lock()
    p,f,c=re.run_test(synthetic(),spec,months=[pd.Timestamp("2026-01-01")])
    assert len(p)==16 and p.groupby("experiment").size().eq(4).all()
    assert c.scored.sum()==4
    tables=re.summary_tables(p,f,c,spec)
    assert len(tables["metrics"])==4
    assert len(tables["cluster_metrics"])==8
    assert len(tables["paired_comparisons"])==9
    q=tables["paired_comparisons"]
    row=q.loc[q.reference.eq("E03") & q.group.eq("overall")].iloc[0]
    assert np.isclose(row.mae_improvement,row.reference_mae-row.hybrid_mae)
    corrupted=p.drop(p[p.experiment.eq("E05")].index[0])
    with pytest.raises(ValueError,match="Unpaired"):
        re.paired_comparisons(corrupted)


def test_no_future_targets():
    df=synthetic()
    df.loc[0,"target_period"]=pd.Timestamp("2026-10-01")
    with pytest.raises(ValueError,match="September"):
        next(re.monthly_folds(df))


def test_export(tmp_path):
    spec=lock()
    p,f,c=re.run_test(synthetic(),spec,months=[pd.Timestamp("2026-01-01")])
    path=tmp_path/re.LOCK_PATH
    path.parent.mkdir()
    path.write_text(json.dumps(spec))
    dest=re.export_results(tmp_path,re.summary_tables(p,f,c,spec),spec,{"synthetic":True})
    meta=json.loads((dest/"retrospective_metadata.json").read_text())
    assert meta["test_based_reselection"] is False
    assert all(re.cs.sha256_file(dest/name)==digest for name,digest in meta["sha256"].items())
    assert json.loads((dest/"frozen_spec.json").read_text())==spec


def test_audited_inputs_if_present():
    if not (REPO/"outputs/models/hybrid_validation"/re.N17_RUN).exists():
        pytest.skip("Original N17 run unavailable")
    df,spec,provenance=re.prepare_test(REPO)
    assert provenance["matched_n14_validation_assignments"]==1454
    assert df.target_period.max()==pd.Timestamp("2026-09-01")
    assert df.origin_period.max()==pd.Timestamp("2026-07-01")
    assert len(list(re.monthly_folds(df)))==9
