"""N25: population-level rule evaluation keeps outcomes out of inference and rules unchanged."""
from pathlib import Path

import pandas as pd
import pytest

from src.models import decision_evaluation as n23
from src.models import decision_population_evaluation as dp
from src.models import knowledge_base as kb

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def knowledge():
    return kb.load_knowledge_base(ROOT)


def intervals():
    rows = []
    for code, pred, ref, fifth in (("A", 1000., 900., 1), ("B", 20000., 19900., 5)):
        for level, hw in ((0.8, 300.), (0.95, 600.)):
            rows.append({"experiment": "E01", "org_code": code, "origin_period": pd.Timestamp("2026-01-01"),
                         "target_period": pd.Timestamp("2026-03-01"), "prediction": pred, "reference_t12": ref,
                         "size_fifth": fifth, "level": level, "lower": pred - hw, "upper": pred + hw})
    return pd.DataFrame(rows)


def test_records_contain_no_outcome():
    rec = dp.decision_records(intervals())
    assert "actual" not in rec.columns and {"lower_80", "upper_95"} <= set(rec.columns)
    assert "actual" not in dp._record(next(rec.itertuples(index=False)))


def test_engine_results_equal_direct_n23_invocation(knowledge):
    rec = dp.decision_records(intervals())
    setting = {"scenario": "primary", "level": 0.8, **dp.PRIMARY}
    runs = dp.run_engine(knowledge, rec, [setting])
    for row, run in zip(rec.itertuples(index=False), runs.itertuples(index=False)):
        a = dp.scenario(0.8, row, dp.PRIMARY["capacity_growth"], dp.PRIMARY["demand_tolerance_pct"],
                        dp.PRIMARY["width_tolerance_pct"])
        direct = n23.invoke(knowledge, dp._record(row), a.__dict__,
                            {"archived_cutoff_verified": True, "archived_previous": None})
        assert run.triggered == ",".join(direct["triggered_rule_ids"])
    # small trust: 600/1000 = 60% relative width -> R05; large trust 600/20000 = 3% -> no R05
    assert runs.loc[runs.org_code.eq("A"), "R05_state"].item() == "triggered"
    assert runs.loc[runs.org_code.eq("B"), "R05_state"].item() == "false"
    # profile facts unknown, not imputed
    assert set(runs.R04_state) == {"unknown"} and set(runs.R07_state) == {"unknown"}
    assert set(runs.status) == {"review_incomplete"} and "R15" not in ",".join(runs.triggered)


def test_capacity_outcomes_joined_after_inference(knowledge):
    rec = dp.decision_records(intervals())
    runs = dp.expand(dp.run_engine(knowledge, rec, dp.settings_grid()))
    outcomes = pd.DataFrame({"org_code": ["A", "B"], "target_period": [pd.Timestamp("2026-03-01")] * 2,
                             "actual": [2000., 10000.]})
    cap = dp.capacity_outcomes(runs, outcomes)
    assert set(cap.capacity_rule.dropna()) <= set(dp.CAPACITY_RULES)
    assert (cap.groupby(["experiment", "level", "capacity_growth"]).share_of_population_pct.sum().round(6) == 100).all()
    usefulness = dp.r05_usefulness(runs, outcomes)
    assert set(usefulness.width_tolerance_pct) == set(dp.WIDTH_TOLERANCES)


def test_settings_grid_is_deduplicated():
    grid = dp.settings_grid()
    keys = {(s["level"], s["capacity_growth"], s["demand_tolerance_pct"], s["width_tolerance_pct"]) for s in grid}
    assert len(keys) == len(grid) == 26
