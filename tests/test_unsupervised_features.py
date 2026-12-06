"""Unit and optional real-M06 integration tests for notebook 11."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import unsupervised_features as u
from src.data import unsupervised_exploration as e


def profiles():
    dates = pd.date_range("2024-05-01", periods=5, freq="MS")
    data = pd.DataFrame({"org_code": ["A"]*5, "origin_period": dates})
    for i, name in enumerate(u.FEATURES):
        data[name] = np.arange(1., 6.) * (i + 1)
    data.loc[0, list(u.FEATURES[5:])] = np.nan
    data["target_type1_attendances"] = 9999
    return data


def calendar():
    dates = pd.date_range("2022-01-01", periods=36, freq="MS")
    return pd.DataFrame({"org_code": "R0D", "period": dates, "is_observed": True,
                         "type1_candidate": np.arange(len(dates)) >= 11,
                         e.ATT: dates.days_in_month * 100, e.ADM: dates.days_in_month * 20,
                         e.BREACH: dates.days_in_month * 10})


def test_reduced_contract_preserves_order_and_excludes_target():
    assert len(u.FEATURE_SETS) == 7
    assert [len(u.FEATURE_SETS[x]) for x in ("FS02-R", "FS03-R", "FS04-R")] == [3,4,7]
    assert all(u.FEATURES[3] not in u.FEATURE_SETS[x] for x in ("FS02-R","FS03-R","FS04-R"))
    assert set(u.FEATURE_SETS["FS03-R"]).issubset(u.FEATURE_SETS["FS03"])


def test_profile_parity_and_explicit_future_cutoff():
    raw = calendar()
    expected = e.explore(raw)["profiles"]
    actual = u.build_operational_profiles(raw)
    pd.testing.assert_frame_equal(actual[expected.columns], expected)
    extended = u.build_operational_profiles(raw, cutoff="2024-12-01")
    assert extended.origin_period.max() == pd.Timestamp("2024-12-01")
    pd.testing.assert_frame_equal(extended.loc[extended.origin_period.le(u.DEVELOPMENT_END),
                                             expected.columns].reset_index(drop=True), expected)
    assert extended.target_period.eq(extended.origin_period + pd.DateOffset(months=2)).all()
    assert extended.decision_date.eq(extended.target_period - pd.Timedelta(days=1)).all()
    with pytest.raises(ValueError, match="Cutoff"):
        e.prepare_development(raw, "2024-12-01")


def test_future_counts_do_not_change_earlier_profiles():
    raw = calendar()
    baseline = u.build_operational_profiles(raw)
    raw.loc[raw.period.gt(u.DEVELOPMENT_END), [e.ATT,e.ADM,e.BREACH]] = [100000,30000,20000]
    pd.testing.assert_frame_equal(baseline, u.build_operational_profiles(raw))


def test_fit_refuses_future_even_if_features_missing():
    raw = profiles()
    extra = raw.iloc[[0]].assign(origin_period=pd.Timestamp("2024-10-01"))
    with pytest.raises(ValueError, match="development-only"):
        u.fit_preprocessor(pd.concat([raw,extra], ignore_index=True), "FS04", "P01")


@pytest.mark.parametrize("method", u.PREPROCESSORS)
def test_transform_is_frozen_and_keys_preserved(method):
    raw = profiles()
    fitted = u.fit_preprocessor(raw, "FS03-R", method)
    centre, scale = fitted["centre"][:], fitted["scale"][:]
    before = u.transform_profiles(raw, fitted)[0]
    future = raw.assign(origin_period=raw.origin_period + pd.DateOffset(years=2))
    future.loc[:, u.FEATURES[0]] = 100000.
    transformed, ledger = u.transform_profiles(future, fitted)
    assert list(transformed.columns) == [*u.KEY, *u.FEATURE_SETS["FS03-R"]]
    assert len(transformed) == len(future) == int(ledger.included.sum())
    assert transformed.origin_period.eq(future.origin_period).all()
    pd.testing.assert_frame_equal(before, u.transform_profiles(raw, fitted)[0])
    assert centre == fitted["centre"] and scale == fitted["scale"]
    scaler = fitted["pipeline"].named_steps["scale"]
    np.testing.assert_allclose(scaler.scale_, scale)


def test_common_comparisons_identical_keys():
    raw = profiles()
    for fs in u.FEATURE_SETS:
        fit = u.fit_preprocessor(raw, fs, "P01", population="common")
        matrix, ledger = u.transform_profiles(raw, fit)
        assert len(matrix) == 4 and ledger.included.sum() == 4
        assert list(matrix.origin_period) == list(raw.origin_period.iloc[1:])
    fit = u.fit_preprocessor(raw, "FS03-R", "P01")
    assert fit["fit_rows"] == 5


def test_log_domain_and_signed_features():
    raw = profiles()[list(u.FEATURES)].fillna(0)
    raw.loc[0, u.FEATURES[1]] = 0
    raw.loc[0, u.FEATURES[3]] = -1
    transformed = u.log_demand(raw)
    assert transformed.loc[0, u.FEATURES[1]] == 0
    assert transformed.loc[0, u.FEATURES[3]] == -1
    np.testing.assert_allclose(transformed[u.FEATURES[1]], np.log1p(100*raw[u.FEATURES[1]]))
    with pytest.raises(ValueError, match="Negative"):
        u.log_demand(raw.assign(mean_daily_attendance_12m=-1))


def test_standard_and_robust_math():
    raw = profiles()
    for method in ("P01","P02","P03"):
        fitted = u.fit_preprocessor(raw, "FS03-R", method)
        x = u.transform_profiles(raw, fitted)[0][list(fitted["columns"])]
        if method == "P03":
            np.testing.assert_allclose(x.median(), 0, atol=1e-12)
        else:
            np.testing.assert_allclose(x.mean(), 0, atol=1e-12)
            np.testing.assert_allclose(x.std(ddof=0), 1, atol=1e-12)


def test_invalid_keys_and_infinite_rejected():
    raw = profiles()
    with pytest.raises(ValueError, match="Duplicate"):
        u.fit_preprocessor(pd.concat([raw,raw.iloc[[0]]]), "FS01", "P01")
    with pytest.raises(ValueError, match="Infinite"):
        u.fit_preprocessor(raw.assign(mean_daily_attendance_12m=np.inf), "FS01", "P01")


def test_run_and_export(tmp_path):
    raw = profiles()
    summary, results = u.run_preprocessing(raw)
    assert len(summary) == len(results) == 42
    dest = u.export_preprocessing(tmp_path, raw, summary, results,
        {"dataset":{"sha256":"synthetic"}, "provenance":{"m06_run_id":"synthetic"}})
    meta = json.loads((dest/"feature_contract.json").read_text())
    assert len(meta["configurations"]) == 42 and not meta["cluster_fitted"]
    for rel, sha in meta["sha256"].items():
        assert hashlib.sha256((dest/rel).read_bytes()).hexdigest() == sha
    import joblib
    fitted = joblib.load(dest/"FS03-R_native_P02/preprocessor.joblib")
    pd.testing.assert_frame_equal(u.transform_profiles(raw,fitted)[0],
                                  results["FS03-R_native_P02"]["matrix"])


def test_real_m06_parity_and_frozen_hash():
    repo = Path(__file__).resolve().parents[1]
    manifest_path = repo/"docs/model_input_manifest.json"
    if not manifest_path.exists():
        pytest.skip("M06 manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv = repo/manifest["dataset"]["repository_relative_path"]
    if not csv.is_file():
        pytest.skip("Locally rebuilt M06 missing")
    before = hashlib.sha256(csv.read_bytes()).hexdigest()
    raw, _ = u.build_development(repo)
    assert len(raw) == 2695 and raw.org_code.nunique() == 124
    assert u.complete_mask(raw,"FS03-R").sum() == 2695
    assert u.complete_mask(raw,"FS04-R").sum() == 2457
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == before
