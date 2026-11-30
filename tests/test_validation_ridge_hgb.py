"""Automated tests for Phase B Step 9: Ridge and HistGradientBoosting
publication-aware expanding-window validation, tuning, and 13-vs-19 ablation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cohort_selection import MANIFEST_REL_PATH, sha256_file
from src.data.data_preprocessing import TARGET
from src.models.baselines import compute_regression_metrics, evaluate_validation_baselines
from src.models.evaluation_splits import (
    FEATURE_METADATA_REL_PATH,
    assign_chronological_splits,
    load_verified_features,
)
from src.models.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    CORE_FEATURE_COLUMNS,
    PROHIBITED_PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    build_feature_dataset,
)
from src.models.supervised_models import RANDOM_SEED, fit_model, predict_with_model
from src.models.validation_ridge_hgb import (
    ASSIGNED_MODELS,
    PREDEFINED_MODEL_CONFIGS,
    PREDICTION_OUTPUT_COLUMNS,
    export_step9_validation,
    get_feature_columns,
    make_configuration_id,
    prepare_fold_training_data,
    run_expanding_window_validation,
    run_full_step9_validation,
    select_best_configuration_for_model,
)


def _make_synthetic_split_df(
    *,
    include_zero_actual: bool = False,
    include_absent_val_target: bool = False,
    seed: int = 123,
) -> pd.DataFrame:
    """Build a synthetic 2022-01..2026-09 calendar -> features -> chronological splits."""
    months = pd.date_range("2022-01-01", "2026-09-01", freq="MS")
    rng = np.random.default_rng(seed)
    rows = []
    for c_idx, code in enumerate(("R01", "R02", "R03", "R04")):
        base = 5000 + 2500 * c_idx
        for m_idx, m in enumerate(months):
            seasonal = int(400 * np.sin(2 * np.pi * m.month / 12.0))
            val = int(max(100, base + 20 * m_idx + seasonal + rng.integers(-150, 151)))
            is_obs = True
            if include_absent_val_target and code == "R04" and m >= pd.Timestamp("2025-01-01"):
                is_obs = False
            if include_zero_actual and code == "R01" and m == pd.Timestamp("2025-06-01"):
                val = 0
            rows.append(
                {
                    "period": m,
                    "org_code": code,
                    "parent_org": "TEST REGION",
                    "org_name": f"TRUST {code}",
                    TARGET: pd.NA if not is_obs else val,
                    "type1_emergency_admissions": pd.NA if not is_obs else int(val // 4),
                    "type1_over_4hrs": pd.NA if not is_obs else int(val // 5),
                    "is_observed": is_obs,
                }
            )
    cal = pd.DataFrame(rows)
    feat = build_feature_dataset(cal, verify_existing_eligibility=False)
    return assign_chronological_splits(feat)


def test_feature_selection_13_core_and_19_full_and_prohibited_guards():
    core = get_feature_columns("core_13")
    full = get_feature_columns("full_19")
    assert len(core) == 13
    assert len(full) == 19
    assert core == list(CORE_FEATURE_COLUMNS)
    assert full == list(ALL_FEATURE_COLUMNS)
    assert full[:13] == core
    assert not (set(full) & PROHIBITED_PREDICTOR_COLUMNS)
    assert "org_code" not in full
    assert "target_year" not in full
    assert TARGET_COLUMN not in full

    with pytest.raises(ValueError, match="Unknown feature_set"):
        get_feature_columns("invalid_set")


def test_forbidden_models_and_test_partition_rejected():
    split_df = _make_synthetic_split_df()
    # Random Forest is outside Step 9 Ridge/HGB scope
    with pytest.raises(ValueError, match="outside Step 9"):
        run_expanding_window_validation(
            split_df,
            model_name="random_forest",
            feature_set="core_13",
            config_code="rf_default",
            params={},
        )
    # 2026 final test partition strictly prohibited
    with pytest.raises(ValueError, match="forbids evaluating"):
        run_expanding_window_validation(
            split_df,
            model_name="ridge",
            feature_set="core_13",
            config_code="ridge_alpha_10",
            params={"alpha": 10.0},
            partition="test",
        )
    # HGB must enforce early_stopping=False and fixed seed
    with pytest.raises(ValueError, match="early_stopping=False"):
        run_expanding_window_validation(
            split_df,
            model_name="hist_gradient_boosting",
            feature_set="core_13",
            config_code="hgb_bad",
            params={"early_stopping": True, "random_state": RANDOM_SEED},
        )
    with pytest.raises(ValueError, match="random_state"):
        run_expanding_window_validation(
            split_df,
            model_name="hist_gradient_boosting",
            feature_set="core_13",
            config_code="hgb_bad_seed",
            params={"early_stopping": False, "random_state": 99},
        )


def test_publication_cutoffs_expanding_window_and_legitimate_2025_entry():
    split_df = _make_synthetic_split_df()

    # Check Jan, Mar, Oct, Dec 2025 cutoffs explicitly
    expected_cutoffs = {
        "2025-01-01": ("2024-12-31", "2024-11", "2024-12"),
        "2025-03-01": ("2025-02-28", "2025-01", "2025-02"),
        "2025-10-01": ("2025-09-30", "2025-08", "2025-09"),
        "2025-12-01": ("2025-11-30", "2025-10", "2025-11"),
    }
    prev_rows = 0
    for target_m, (exp_dec, exp_pub, exp_unpub) in expected_cutoffs.items():
        train_df, info = prepare_fold_training_data(split_df, target_m, "core_13")
        assert info["decision_date"] == exp_dec
        assert info["latest_published_period"] == exp_pub
        assert info["unpublished_prior_period"] == exp_unpub
        assert info["train_target_end"] == exp_pub
        assert (train_df["target_period"] <= pd.Timestamp(f"{exp_pub}-01")).all()
        assert not (train_df["target_period"] == pd.Timestamp(f"{exp_unpub}-01")).any()
        assert not (train_df["target_period"] == pd.Timestamp(target_m)).any()
        assert len(train_df) > prev_rows
        prev_rows = len(train_df)

    # Confirm legitimate entry of published 2025 labels into later 2025 folds
    mar_train, _ = prepare_fold_training_data(split_df, "2025-03-01", "core_13")
    assert (mar_train["target_period"] == pd.Timestamp("2025-01-01")).any()
    assert not (mar_train["target_period"] == pd.Timestamp("2025-02-01")).any()

    oct_train, _ = prepare_fold_training_data(split_df, "2025-10-01", "core_13")
    assert (oct_train["target_period"] == pd.Timestamp("2025-08-01")).any()
    assert not (oct_train["target_period"] == pd.Timestamp("2025-09-01")).any()


def test_future_data_mutation_invariance_no_leakage_across_folds():
    """Mutating unpublished T-1, target T, and later labels must NOT alter earlier forecasts."""
    split_df = _make_synthetic_split_df()

    ridge_orig = run_expanding_window_validation(
        split_df,
        model_name="ridge",
        feature_set="core_13",
        config_code="ridge_alpha_10",
        params={"alpha": 10.0},
    )
    hgb_orig = run_expanding_window_validation(
        split_df,
        model_name="hist_gradient_boosting",
        feature_set="core_13",
        config_code="hgb_a_default",
        params={
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_SEED,
        },
    )

    # Wildly mutate target values from 2025-06 onward (including unpublished T-1=2025-06 for 2025-07 and all 2026 test)
    mutated = split_df.copy()
    future_target_mask = mutated["target_period"] >= pd.Timestamp("2025-06-01")
    mutated.loc[future_target_mask & mutated["target_observed"], TARGET_COLUMN] = 9_999_999

    ridge_mut = run_expanding_window_validation(
        mutated,
        model_name="ridge",
        feature_set="core_13",
        config_code="ridge_alpha_10",
        params={"alpha": 10.0},
    )
    hgb_mut = run_expanding_window_validation(
        mutated,
        model_name="hist_gradient_boosting",
        feature_set="core_13",
        config_code="hgb_a_default",
        params={
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_SEED,
        },
    )

    # Predictions for target_period <= 2025-07 depend only on training targets <= 2025-05
    for orig_res, mut_res in ((ridge_orig, ridge_mut), (hgb_orig, hgb_mut)):
        p_orig = orig_res["predictions_df"]
        p_mut = mut_res["predictions_df"]
        early_orig = p_orig.loc[p_orig["target_period"] <= pd.Timestamp("2025-07-01")].reset_index(drop=True)
        early_mut = p_mut.loc[p_mut["target_period"] <= pd.Timestamp("2025-07-01")].reset_index(drop=True)
        np.testing.assert_array_equal(early_orig["raw_prediction"].to_numpy(), early_mut["raw_prediction"].to_numpy())
        np.testing.assert_array_equal(early_orig["prediction"].to_numpy(), early_mut["prediction"].to_numpy())

        # Scaler isolation verified on every Ridge fold
        if orig_res["summary"]["model_name"] == "ridge":
            audit = orig_res["fold_audit_df"]
            assert (audit["scaler_n_samples_seen"] == audit["fitted_training_rows"]).all()


def test_missing_observations_and_genuine_zero_actuals_and_metrics():
    # Genuine zero actuals preserved; absent targets excluded without zeroing
    split_df = _make_synthetic_split_df(include_zero_actual=True, include_absent_val_target=True)
    res = run_expanding_window_validation(
        split_df,
        model_name="ridge",
        feature_set="core_13",
        config_code="ridge_alpha_10",
        params={"alpha": 10.0},
    )
    preds = res["predictions_df"]
    # R04 ceased reporting in 2025-01, so R04 is absent in 2025-01 and 2025-02 (excluded)
    assert not ((preds["org_code"] == "R04") & (preds["target_period"] == pd.Timestamp("2025-01-01"))).any()
    assert not ((preds["org_code"] == "R04") & (preds["target_period"] == pd.Timestamp("2025-02-01"))).any()
    # R01 genuine zero in 2025-06 is retained untouched
    zero_rows = preds.loc[(preds["org_code"] == "R01") & (preds["target_period"] == pd.Timestamp("2025-06-01"))]
    assert len(zero_rows) == 1
    assert int(zero_rows["actual_type1_attendances"].iloc[0]) == 0

    # Verify exact MAE, RMSE, and overall WAPE formula (not average of monthly WAPE or MAPE)
    y_true = np.array([100.0, 900.0, 0.0])
    y_pred = np.array([110.0, 810.0, 20.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx((10.0 + 90.0 + 20.0) / 3.0)
    assert m["rmse"] == pytest.approx(np.sqrt((10.0**2 + 90.0**2 + 20.0**2) / 3.0))
    assert m["wape_pct"] == pytest.approx(100.0 * (10.0 + 90.0 + 20.0) / 1000.0)
    # Explicit zero denominator -> NaN rather than ZeroDivisionError
    m_zero = compute_regression_metrics(np.array([0.0, 0.0]), np.array([1.0, 2.0]))
    assert np.isnan(m_zero["wape_pct"])


def test_determinism_clipping_and_configuration_ids_on_synthetic_full_run():
    split_df = _make_synthetic_split_df()
    res_a = run_full_step9_validation(split_df)
    res_b = run_full_step9_validation(split_df)

    # Bit-identical reproducibility across repeated full Step 9 runs
    pd.testing.assert_frame_equal(res_a["predictions_df"], res_b["predictions_df"])
    pd.testing.assert_frame_equal(res_a["configuration_scores_df"], res_b["configuration_scores_df"])

    scores = res_a["configuration_scores_df"]
    # 6 predefined configs x 2 feature sets = 12 unique configuration IDs
    assert len(scores) == len(PREDEFINED_MODEL_CONFIGS) * 2
    assert scores["configuration_id"].nunique() == len(scores)
    assert set(scores["model_name"].unique()) == set(ASSIGNED_MODELS)
    assert (scores["test_evaluated"] == False).all()  # noqa: E712

    # Exact output prediction schema
    assert list(res_a["predictions_df"].columns) == PREDICTION_OUTPUT_COLUMNS

    # Baseline keys match every supervised configuration
    base_keys = res_a["baseline_results"]["predictions_df"][["org_code", "target_period"]].sort_values(
        ["target_period", "org_code"]
    ).reset_index(drop=True)
    for cid, g in res_a["predictions_df"].groupby("configuration_id"):
        g_keys = g[["org_code", "target_period"]].sort_values(["target_period", "org_code"]).reset_index(drop=True)
        assert g_keys.equals(base_keys), f"Key mismatch for {cid}"
        assert (g["target_period"] < pd.Timestamp("2026-01-01")).all()

    # Non-negative clipping preserves raw predictions
    cols = get_feature_columns("core_13")
    train = pd.DataFrame({c: np.linspace(1.0, 20.0, 20) for c in cols})
    train[TARGET_COLUMN] = pd.array([int(10 * i) for i in range(1, 21)], dtype="Int64")
    pipe = fit_model("ridge", train, alpha=0.01)
    extreme = pd.DataFrame({c: [-500.0] for c in cols})
    out = predict_with_model(pipe, extreme, clip_non_negative=True)
    assert out["raw_prediction"].iloc[0] < 0.0
    assert out["prediction"].iloc[0] == 0.0
    assert bool(out["was_clipped"].iloc[0]) is True


def test_selection_rule_prefers_simpler_when_within_tolerance():
    mock_scores = pd.DataFrame(
        [
            {
                "model_name": "ridge",
                "feature_set": "full_19",
                "config_code": "ridge_alpha_1",
                "configuration_id": make_configuration_id("ridge_alpha_1", "full_19"),
                "complexity_rank": 2,
                "mae": 500.0,
                "rmse": 750.0,
                "wape_pct": 4.40,
            },
            {
                "model_name": "ridge",
                "feature_set": "core_13",
                "config_code": "ridge_alpha_10",
                "configuration_id": make_configuration_id("ridge_alpha_10", "core_13"),
                "complexity_rank": 1,
                "mae": 501.5,  # +0.30% within 0.5% tolerance
                "rmse": 751.0,
                "wape_pct": 4.41,
            },
        ]
    )
    sel = select_best_configuration_for_model(mock_scores, "ridge")
    assert sel["selected_configuration_id"] == "ridge_alpha_10__core_13"
    assert sel["simplicity_tiebreak_applied"] is True
    assert sel["raw_lowest_mae_configuration_id"] == "ridge_alpha_1__full_19"


def test_real_dataset_step9_export_integrity_and_frozen_hashes(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    manifest_path = repo / MANIFEST_REL_PATH
    meta_path = repo / FEATURE_METADATA_REL_PATH
    if not manifest_path.is_file() or not meta_path.is_file():
        pytest.skip("Manifest or feature metadata not present")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmeta = json.loads(meta_path.read_text(encoding="utf-8"))
    m06_path = repo / manifest["dataset"]["repository_relative_path"]
    feat_path = repo / fmeta["outputs"]["csv"]["path"]
    if not m06_path.is_file() or not feat_path.is_file():
        pytest.skip("Local rebuilt M06 or feature CSV not present in this checkout")

    m06_sha_before = sha256_file(m06_path)
    feat_sha_before = sha256_file(feat_path)

    res = export_step9_validation(repo, output_dir=tmp_path)
    meta = res["metadata"]
    scores = res["configuration_scores_df"]
    preds = res["predictions_df"]
    audit = res["fold_audit_df"]

    # Core acceptance invariants
    assert meta["test_evaluated"] is False
    assert meta["completed_folds"] == 12
    assert meta["scored_observations_per_config"] == 1452
    assert meta["scored_distinct_providers"] == 121
    assert set(scores["model_name"].unique()) == {"ridge", "hist_gradient_boosting"}
    assert len(scores) == 12
    assert (scores["n_observations"] == 1452).all()
    assert (scores["n_providers"] == 121).all()
    assert (scores["n_folds"] == 12).all()
    assert (scores["test_evaluated"] == False).all()  # noqa: E712
    assert len(preds) == 12 * 1452
    assert (preds["target_period"] >= pd.Timestamp("2025-01-01")).all()
    assert (preds["target_period"] <= pd.Timestamp("2025-12-01")).all()

    # Exact publication cutoffs & training counts verified on real data
    jan_rows = audit.loc[audit["target_period"] == "2025-01"]
    assert (jan_rows["decision_date"] == "2024-12-31").all()
    assert (jan_rows["latest_published_period"] == "2024-11").all()
    assert (jan_rows["fitted_training_rows"] == 2567).all()

    oct_rows = audit.loc[audit["target_period"] == "2025-10"]
    assert (oct_rows["decision_date"] == "2025-09-30").all()
    assert (oct_rows["latest_published_period"] == "2025-08").all()
    assert (oct_rows["train_target_end"] == "2025-08").all()

    dec_rows = audit.loc[audit["target_period"] == "2025-12"]
    assert (dec_rows["decision_date"] == "2025-11-30").all()
    assert (dec_rows["latest_published_period"] == "2025-10").all()
    assert (dec_rows["train_target_end"] == "2025-10").all()
    assert (dec_rows["fitted_training_rows"] == 3899).all()

    # Exact baseline verification
    base_comp = res["baseline_results"]["comparison_df"].set_index("baseline")
    assert base_comp.loc["latest_published_t_minus_2", "mae"] == pytest.approx(656.4428, abs=1e-3)
    assert base_comp.loc["seasonal_naive_t_minus_12", "mae"] == pytest.approx(744.2810, abs=1e-3)

    # All required output files written and non-empty
    for fname in (
        "validation_predictions.csv",
        "configuration_scores.csv",
        "monthly_scores.csv",
        "provider_diagnostics.csv",
        "feature_ablation.csv",
        "fold_audit.csv",
        "selected_configurations.json",
        "validation_metadata.json",
    ):
        assert (tmp_path / fname).is_file()

    # Frozen datasets remain bit-for-bit untouched
    assert sha256_file(m06_path) == m06_sha_before
    assert sha256_file(feat_path) == feat_sha_before
