"""V1.4 application corrections: January previous state, engine-free evidence page, wording."""
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import ui_data as d
from app import v14_evidence as ev
from src.models import decision_support as ds
from src.models import inference_engine as ie

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app/streamlit_app.py"


class HistoryEngine(ds.DecisionSupportEngine):
    """Synthetic: archived 2026 rows plus the N17 December-2025 validation row."""
    def __init__(self, december_cluster=1):
        test = pd.DataFrame([{"org_code": "PA", "target_period": pd.Timestamp("2026-01-01"),
                              "origin_period": pd.Timestamp("2025-11-01"), "cluster_variable": 0}])
        val = pd.DataFrame([{"org_code": "PA", "target_period": pd.Timestamp("2025-12-01"),
                             "origin_period": pd.Timestamp("2025-10-01"), "cluster_variable": december_cluster}])
        self.evidence = {"test": test, "validation": val}

    def get_retrospective(self, org_code, target, experiment="E02", include_observed=False):
        return {"org_code": org_code, "target_period": target, "experiment": experiment, "mode": "retrospective",
                "status": "available", "origin_period": "2025-11-01", "decision_date": "2025-12-31",
                "prediction": 100., "prediction_intervals": [{"nominal_level": .8, "lower": 80., "upper": 120.},
                                                             {"nominal_level": .95, "lower": 60., "upper": 140.}],
                "operational_profile": {"cluster_id": 0, "centroid_distance": 1., "development_distance_p95": 3.,
                                        "outside_development_envelope": False}}


def test_previous_assignment_uses_verified_december_row():
    engine = HistoryEngine()
    assert engine.previous_assignment("PA", "2026-01-01") == (1, "validation")
    assert engine.previous_assignment("PB", "2026-01-01") == (None, None)
    assert engine.previous_assignment("PA", "2026-02-01") == (0, "test")


@pytest.mark.parametrize("december,changed", [(0, False), (1, True)])
def test_january_previous_state_is_now_known(monkeypatch, december, changed):
    engine = ie.InferenceEngine(ROOT)
    monkeypatch.setattr(engine, "_get_engine", lambda: HistoryEngine(december))
    result = engine.recommend("PA", "2026-01-01", "E02", "retrospective")
    assert result["facts"]["previous_state_known"] is True
    assert result["facts"]["profile_changed"] is changed
    assert ("R08" in result["triggered_rule_ids"]) is changed
    assert not any(i["context"] == "transition" for i in result["unresolved_inputs"])


def test_inconsistent_history_fails_closed():
    engine = HistoryEngine()
    engine.evidence["validation"].loc[0, "origin_period"] = pd.Timestamp("2025-09-01")
    with pytest.raises(ValueError, match="Inconsistent"):
        engine.previous_assignment("PA", "2026-01-01")


def test_v14_page_renders_without_archived_outputs(monkeypatch):
    def unavailable(repo):
        raise FileNotFoundError("outputs absent")
    monkeypatch.setattr(d, "load_engine", unavailable)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception and not at.error
    at.radio(key="page").set_value("02 · Demand forecasting").run()
    at.radio(key="v17_forecast_route").set_value("Classical forecasting and rules").run()
    assert any("evidence is unavailable" in e.value for e in at.error)
    at.radio(key="page").set_value("08 · V1.4 corrective evidence").run()
    assert not at.exception and not at.error
    labels = {m.label for m in at.metric}
    assert {"M06 reproduction", "Identical columns"} <= labels


def test_v14_results_are_hash_verified(tmp_path):
    shutil.copytree(ROOT / "results", tmp_path / "results")
    loaded = ev.load_stage(tmp_path, "benchmarks")
    assert {"metrics", "paired_provider_bootstrap"} <= set(loaded["tables"])
    path = tmp_path / "results/v14/benchmarks/metrics.csv"
    path.write_text(path.read_text().replace("E01c", "E01x", 1))
    with pytest.raises(ValueError, match="fingerprint"):
        ev.load_stage(tmp_path, "benchmarks")


def test_committed_v14_metrics_label_retrospective_benchmarks():
    m = ev.load_stage(ROOT, "benchmarks")["tables"]["metrics"]
    flags = m.drop_duplicates("experiment").set_index("experiment").retrospectively_introduced.to_dict()
    assert flags["E01"] is False or flags["E01"] == False  # noqa: E712
    assert flags["E01b"] == True and flags["E01c"] == True  # noqa: E712
