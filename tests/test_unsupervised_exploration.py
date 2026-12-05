"""Synthetic unit checks and optional accepted-M06 integration check."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from src.data.unsupervised_exploration import (
    ATT, ADM, BREACH, DEVELOPMENT_END, FEATURES, build_profiles,
    explore, prepare_development, load_exploration,
)


def fixture(code="R0D", start="2022-01-01", periods=34):
    dates = pd.date_range(start, periods=periods, freq="MS")
    return pd.DataFrame({
        "org_code": code, "period": dates, "is_observed": True,
        "type1_candidate": np.arange(periods) >= 11,
        ATT: dates.days_in_month * 100, ADM: dates.days_in_month * 20,
        BREACH: dates.days_in_month * 10,
    })


def test_constant_daily_demand_and_calendar_length():
    p = explore(fixture("ZZ1"))["profiles"]
    assert p["mean_daily_attendance_12m"].eq(100).all()
    assert p["attendance_cv_12m"].eq(0).all()
    assert p["recent_demand_ratio"].eq(1).all()
    assert np.allclose(p["demand_trend_12m"], 0)
    assert np.allclose(p["admission_rate_12m"], .2)
    assert np.allclose(p["breach_rate_12m"], .1)
    assert np.allclose(p["breach_rate_change"], 0)
    assert p["origin_period"].max() == DEVELOPMENT_END


def test_crs_window_propagation_and_valid_zero():
    raw = fixture()
    raw.loc[raw["period"].le("2023-05-01"), BREACH] = 0
    raw.loc[raw["period"].gt("2023-05-01"), BREACH] = 0
    p = explore(raw)["profiles"].set_index("origin_period")
    assert np.isnan(p.loc["2024-04-01", "breach_rate_12m"])
    assert p.loc["2024-04-01", "crs_exempt_months"] == 1
    assert p.loc["2024-05-01", "crs_exempt_months"] == 0
    assert p.loc["2024-05-01", "breach_rate_12m"] == 0


def test_future_perturbation_cannot_change_development_outputs():
    raw = fixture("ZZ1", periods=40)
    original = explore(raw)
    future = raw["period"].gt(DEVELOPMENT_END)
    raw.loc[future, [ATT, ADM, BREACH]] = [999999, 900000, 800000]
    changed = explore(raw)
    for key in original:
        pd.testing.assert_frame_equal(original[key], changed[key])


def test_absent_month_is_not_zero_and_breaks_eligibility():
    raw = fixture("ZZ1")
    raw.loc[12, "is_observed"] = False
    raw.loc[12, [ATT, ADM, BREACH]] = np.nan
    raw.loc[12:23, "type1_candidate"] = False
    p = explore(raw)["profiles"]
    assert not p["origin_period"].between("2023-01-01", "2023-12-01").any()
    assert pd.Timestamp("2024-01-01") in p["origin_period"].values


def test_zero_denominator_and_invalid_numerator_are_missing():
    raw = fixture("ZZ1")
    raw.loc[5, [ATT, ADM, BREACH]] = 0
    raw.loc[6, ADM] = raw.loc[6, ATT] + 1
    raw.loc[7, BREACH] = raw.loc[7, ATT] + 1
    p = explore(raw)["profiles"].iloc[0]
    assert np.isnan(p["admission_rate_12m"])
    assert np.isnan(p["breach_rate_12m"])
    assert p["admission_valid_months"] == 10
    assert p["pressure_valid_months"] == 10


def test_duplicate_gap_total_and_cutoff_rejected():
    raw = fixture("ZZ1")
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_development(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="Non-contiguous"):
        prepare_development(raw.drop(index=5))
    with pytest.raises(ValueError, match="National totals"):
        prepare_development(raw.assign(org_code="TOTAL"))
    with pytest.raises(ValueError, match="Cutoff"):
        prepare_development(raw, "2025-01-01")


def test_eligibility_mismatch_rejected():
    raw = fixture("ZZ1")
    raw.loc[11, "type1_candidate"] = False
    with pytest.raises(ValueError, match="Eligibility mismatch"):
        build_profiles(prepare_development(raw))


def test_real_m06_exploration_preserves_input():
    repo = Path(__file__).resolve().parents[1]
    path = repo / "docs/model_input_manifest.json"
    if not path.is_file():
        pytest.skip("M06 manifest missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    csv = repo / manifest["dataset"]["repository_relative_path"]
    if not csv.is_file():
        pytest.skip("Locally rebuilt accepted M06 not available")
    import hashlib
    before = hashlib.sha256(csv.read_bytes()).hexdigest()
    tables, accepted = load_exploration(repo)
    profiles = tables["profiles"]
    assert len(profiles) == 2695
    assert profiles["org_code"].nunique() == 124
    assert profiles["origin_period"].max() == DEVELOPMENT_END
    assert not profiles.duplicated(["org_code", "origin_period"]).any()
    assert not profiles[list(FEATURES[:4])].isna().any().any()
    assert profiles.loc[profiles["crs_exempt_months"].gt(0), "breach_rate_12m"].isna().all()
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == before == accepted["dataset"]["sha256"]
