"""Synthetic transition tests and optional real-data audit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import cluster_transitions as ct
from src.models import cluster_selection as cs


def fixture():
    assigned, ledger = [], []
    for code, states in {"A": [0, 1, 1, None, 0], "B": [0, 0, 1, 0, 0]}.items():
        for i, state in enumerate(states):
            if code == "A" and i == 3:
                continue  # unlisted gap
            key = {"org_code": code, "origin_period": ct.MONTHS[i],
                   "target_period": ct.MONTHS[i] + pd.DateOffset(months=2)}
            ledger.append(dict(**key, included=state is not None))
            if state is not None:
                assigned.append(dict(**key, cluster=state, distance=.5, margin=.2,
                                     outside_development_p95=False))
    return pd.DataFrame(assigned), pd.DataFrame(ledger)


def test_calendar_and_gaps():
    a, l = fixture()
    panel = ct.calendar_panel(a, l, [1,1])
    assert len(panel)==24
    assert panel.cluster.notna().sum()==9
    pairs = ct.transition_pairs(panel)
    assert len(pairs)==22
    assert pairs.comparable.sum()==6
    assert pairs.changed.sum()==3
    # A's gap must not be interpreted as a 1 -> 0 transition.
    assert not pairs.loc[pairs.org_code.eq("A") & pairs.from_cluster.eq(1).fillna(False) & pairs.to_cluster.eq(0).fillna(False)].shape[0]
    assert pairs.loc[~pairs.comparable,"changed"].isna().all()


def test_matrix_and_spells():
    a,l=fixture()
    tables=ct.analyse(ct.calendar_panel(a,l,[1,1]))
    m=tables["transition_matrix"].set_index(["from_cluster","to_cluster"])
    assert m.loc[(0,1),"pairs"]==2
    assert m.loc[(1,0),"pairs"]==1
    assert m.loc[(1,1),"pairs"]==1
    assert m.loc[(0,0),"pairs"]==2
    assert m.groupby(level=0).conditional_share.sum().eq(1).all()
    spells=tables["residence_spells"]
    assert spells.observed_months.sum()==9
    assert spells.loc[(spells.org_code=="A") & (spells.cluster==1),"right_boundary"].iloc[0]=="gap"
    assert spells.loc[(spells.org_code=="B") & (spells.cluster==1),"complete_spell"].iloc[0]


def test_undefined_denominator_and_excluded():
    a,l=fixture()
    l.loc[l.org_code.eq("B"),"included"]=False
    a=a[a.org_code.eq("A")].copy()
    a["cluster"]=0
    p=ct.calendar_panel(a,l,[1,1])
    assert p.status.eq("excluded").sum()==5
    m=ct.transition_matrix(ct.transition_pairs(p))
    assert m.loc[m.from_cluster.eq(1),"conditional_share"].isna().all()


@pytest.mark.parametrize("column,value", [("target_period",pd.Timestamp("2026-01-01")),("cluster",2),("margin",-1.),("distance",10.)])
def test_invalid_assignments(column,value):
    a,l=fixture()
    a.loc[0,column]=value
    with pytest.raises(ValueError):
        ct.calendar_panel(a,l,[1,1])


def test_duplicate_and_missing_assignment():
    a,l=fixture()
    with pytest.raises(ValueError,match="duplicate"):
        ct.calendar_panel(pd.concat([a,a.iloc[[0]]]),l,[1,1])
    with pytest.raises(ValueError,match="ledger mismatch"):
        ct.calendar_panel(a.iloc[1:],l,[1,1])


def test_export(tmp_path):
    a,l=fixture()
    tables=ct.analyse(ct.calendar_panel(a,l,[1,1]))
    root=ct.export_results(tmp_path,tables)
    meta=json.loads((root/"transition_metadata.json").read_text())
    assert meta["test_used"] is False
    assert set(meta["sha256"])=={name+".csv" for name in tables}
    assert all(cs.sha256_file(root/name)==digest for name,digest in meta["sha256"].items())


def test_audited_inputs_if_present():
    repo=Path(__file__).resolve().parents[1]
    root=repo/"outputs/unsupervised/selection"/ct.N15_RUN
    if not root.exists():
        pytest.skip("Confirmed N15 output folder unavailable")
    v=ct.verify_selection(repo)
    a,l=ct.load_assignments(v)
    panel=ct.calendar_panel(a,l,v["decision"]["model"]["distance_p95"])
    assert panel.cluster.notna().sum()==1454
    assert panel.cluster.eq(1).sum()==57
    assert panel.target_period.dt.year.eq(2025).all()
    tables=ct.analyse(panel)
    assert tables["transition_matrix"].pairs.sum()==tables["transition_pairs"].comparable.sum()
