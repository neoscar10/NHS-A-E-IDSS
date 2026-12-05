"""Synthetic checks for N32 stage B. These test the method, not the NHS results."""
import json

import numpy as np
import pandas as pd
import pytest

from src.models import hyperparameter_assessment as ha


def synthetic_errors():
    rows = []
    rng = np.random.default_rng(1)
    months = pd.date_range("2024-01-01", "2024-11-01", freq="MS").strftime("%Y-%m-%d")
    base = {"ridge_control": 10.0, "ridge_a": 9.0, "ridge_b": 9.0, "ridge_c": 15.0}
    for m in months:
        shock = rng.normal(0, 5)  # shared by every configuration in the month
        for p in range(6):
            for cid, level in base.items():
                offset = (0.05 if p % 2 else -0.05) if cid == "ridge_b" else 0.0  # zero-mean row differences
                rows.append({"config_id": cid, "org_code": f"P{p}", "target_period": m,
                             "abs_error": level + shock + offset})
    return pd.DataFrame(rows)


CONFIGS = [{"config_id": "ridge_control", "family": "ridge", "is_control": True, "params": {"alpha": 10.0}},
           {"config_id": "ridge_a", "family": "ridge", "is_control": False, "params": {"alpha": 1.0}},
           {"config_id": "ridge_b", "family": "ridge", "is_control": False, "params": {"alpha": 100.0}},
           {"config_id": "ridge_c", "family": "ridge", "is_control": False, "params": {"alpha": 1000.0}}]


def test_paired_rule_ignores_shared_monthly_shocks():
    months = pd.date_range("2024-01-01", "2024-11-01", freq="MS")
    out = ha.paired_difference_selection(synthetic_errors(), CONFIGS, "ridge", months)
    # Shared shocks inflate an unpaired standard error, but paired differences are tight:
    # ridge_a and ridge_b tie within noise, the control (1 worse) is excluded, and the simpler of the two wins.
    assert out["best_config_id"] == "ridge_a"  # exact tie broken by config_id
    assert out["within_paired_se"] == 2
    assert out["selected_config_id"] == "ridge_b"


def test_register_freeze_detects_changes(tmp_path):
    register = {"statement": "frozen", "candidates": [{"candidate_id": "x", "kind": "model"}]}
    digest = ha.freeze_register(register, tmp_path)
    assert ha.check_register(tmp_path, digest)["candidates"][0]["candidate_id"] == "x"
    freeze = json.loads((tmp_path / "register_freeze.json").read_text())
    assert freeze["candidate_register_sha256"] == digest
    (tmp_path / "candidate_register.json").write_text(json.dumps({**register, "candidates": []}))
    with pytest.raises(ValueError, match="changed"):
        ha.check_register(tmp_path, digest)


def test_archive_comparison_is_exact():
    keys = pd.DataFrame({"org_code": ["A", "B"], "target_period": ["2025-01-01", "2025-01-01"]})
    archived = keys.assign(raw_prediction=[1.0, 2.0], prediction=[1.0, 2.0])
    same = ha.compare_with_archive(archived.iloc[::-1], archived)
    assert same["keys_match"] and same["prediction_identical"] and same["raw_prediction_max_abs_diff"] == 0
    nudged = archived.assign(prediction=[1.0, 2.0 + 1e-12])
    assert not ha.compare_with_archive(nudged, archived)["prediction_identical"]
    other = keys.assign(org_code=["A", "C"], raw_prediction=[1.0, 2.0], prediction=[1.0, 2.0])
    assert not ha.compare_with_archive(other, archived)["keys_match"]


def test_paired_comparison_reports_direction_and_consistency():
    rows = []
    for m in ["2025-01-01", "2025-02-01", "2025-03-01"]:
        for p in range(6):
            actual = 100.0 + p
            rows += [{"candidate_id": "good", "seed": 42, "org_code": f"P{p}", "target_period": m, "actual": actual, "prediction": actual + 1},
                     {"candidate_id": "ref", "seed": 42, "org_code": f"P{p}", "target_period": m, "actual": actual, "prediction": actual + 3}]
    frame = pd.DataFrame(rows)
    out = ha.compare(frame, "good", "ref", ["2025-01-01", "2025-02-01", "2025-03-01"])
    assert out["mae_difference"] == pytest.approx(-2.0)
    assert out["mae_change_pct"] == pytest.approx(-200 / 3)
    assert out["months_better"] == 3 and out["providers_better"] == 6
    assert out["mae_diff_ci_high"] < 0 and out["mae_ci_excludes_zero"]


def test_windows():
    assert len(ha.PRIMARY_WINDOW) == 12 and ha.PRIMARY_WINDOW[0] == pd.Timestamp("2025-01-01")
    assert len(ha.SECONDARY_WINDOW) == 11 and ha.SECONDARY_WINDOW[0] == pd.Timestamp("2025-02-01")
    assert all(m.year == 2025 for m in ha.PRIMARY_WINDOW + ha.SECONDARY_WINDOW)
