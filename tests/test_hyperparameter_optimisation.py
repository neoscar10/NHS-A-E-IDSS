"""Synthetic checks for N32 stage A. These test the method, not the NHS results."""
import json

import numpy as np
import pandas as pd
import pytest

from src.models import hyperparameter_optimisation as ho
from src.models import supervised_models as sm
from src.models.feature_engineering import TARGET_COLUMN


def synthetic_frame(start="2023-03-01", end="2025-03-01", providers=4):
    rows = []
    rng = np.random.default_rng(0)
    for t in pd.date_range(start, end, freq="MS"):
        for i in range(providers):
            row = {c: float(100 * (i + 1) + t.month + rng.normal()) for c in ho.CORE}
            row.update(org_code=f"P{i}", origin_period=t - pd.DateOffset(months=2), target_period=t,
                       decision_date=t - pd.DateOffset(days=1), split="train" if t.year < 2025 else "validation",
                       evaluation_eligible=True, has_complete_core_features=True)
            row[TARGET_COLUMN] = float(1000 * (i + 1) + 10 * t.month + rng.normal())
            rows.append(row)
    return pd.DataFrame(rows)


def test_controls_are_exact_copies_of_fixed_configurations():
    for family in ho.FAMILIES:
        configs = ho.sample_configurations(family)
        control = configs[0]
        assert control["is_control"] and control["config_id"] == f"{family}_control"
        assert control["params"] == sm.DEFAULT_MODEL_PARAMS[family]
        assert sum(c["is_control"] for c in configs) == 1


def test_ridge_grid_contains_alpha_ten_once():
    configs = ho.sample_configurations("ridge")
    alphas = [c["params"]["alpha"] for c in configs]
    assert 10.0 in ho.RIDGE_ALPHAS and alphas.count(10.0) == 1
    assert len(configs) == len(ho.RIDGE_ALPHAS) == 42
    assert min(alphas) == pytest.approx(1e-3) and max(alphas) == pytest.approx(1e4)


def test_sampler_is_deterministic_and_distinct():
    for family in ("random_forest", "hist_gradient_boosting"):
        a, b = ho.sample_configurations(family), ho.sample_configurations(family)
        assert a == b
        assert len(a) == ho.BUDGET[family] + 1
        assert len({json.dumps(c["params"], sort_keys=True) for c in a}) == len(a)
    rf = ho.sample_configurations("random_forest")
    assert all(c["params"]["random_state"] == 42 and c["params"]["n_jobs"] == 1 for c in rf)
    assert {c["params"]["n_estimators"] for c in rf[1:]} <= {100, 200, 300, 500}
    hgb = ho.sample_configurations("hist_gradient_boosting")
    assert all(c["params"]["early_stopping"] is False for c in hgb)


def test_stage_a_frame_drops_later_rows_and_extra_columns():
    df = synthetic_frame()
    df["cluster_variable"] = 1
    frame = ho.stage_a_frame(df)
    assert frame["target_period"].max() < pd.Timestamp("2025-01-01")
    assert "cluster_variable" not in frame.columns
    assert set(frame.columns) == set(ho.STAGE_A_COLUMNS)


def test_inner_folds_enforce_publication_cutoff():
    frame = ho.stage_a_frame(synthetic_frame())
    folds = list(ho.inner_folds(frame))
    assert len(folds) == 12
    for train, test, record in folds:
        month = pd.Timestamp(record["target_period"])
        assert train["target_period"].max() <= month - pd.DateOffset(months=2)
        assert not train["target_period"].isin([month - pd.DateOffset(months=1), month]).any()
        assert test["origin_period"].eq(month - pd.DateOffset(months=2)).all()
        assert record["training_max_target"] == (month - pd.DateOffset(months=2)).strftime("%Y-%m-%d")


def test_inner_folds_reject_later_months_and_extra_columns():
    frame = ho.stage_a_frame(synthetic_frame())
    with pytest.raises(ValueError, match="2024"):
        next(ho.inner_folds(frame, [pd.Timestamp("2025-01-01")]))
    leaky = pd.concat([frame, frame.assign(target_period=pd.Timestamp("2025-02-01"))])
    with pytest.raises(ValueError, match="2025"):
        next(ho.inner_folds(leaky))
    with pytest.raises(ValueError, match="causal core"):
        next(ho.inner_folds(frame.assign(cluster_variable=0)))


def test_scaler_is_fitted_on_training_fold_only():
    frame = ho.stage_a_frame(synthetic_frame())
    train, test, _ = next(ho.inner_folds(frame, [pd.Timestamp("2024-06-01")]))
    pipe = sm.fit_model("ridge", train, feature_columns=list(ho.CORE), alpha=1.0)
    scaler = pipe.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, train[list(ho.CORE)].mean().to_numpy())
    assert scaler.n_samples_seen_ == len(train)


def test_configurations_share_rows_and_scores_are_pooled():
    frame = ho.stage_a_frame(synthetic_frame())
    folds = list(ho.inner_folds(frame, ho.STAGE_A_MONTHS[:3]))
    configs = ho.sample_configurations("ridge")[:3]
    results = [ho.evaluate_configuration(c, folds) for c in configs]
    scores = pd.DataFrame([r for rows, _ in results for r in rows])
    predictions = pd.concat([p for _, p in results], ignore_index=True)
    ho.check_identical_rows(predictions)
    summary = ho.summarise(scores, configs, ho.STAGE_A_MONTHS[:3])
    row = summary.iloc[0]
    part = scores.loc[scores.config_id.eq(row.config_id)]
    assert row.pooled_mae == pytest.approx(part.sum_abs_error.sum() / part.rows.sum())
    broken = predictions.copy()
    broken = broken.drop(broken.index[(broken.config_id == configs[1]["config_id"])][:1])
    with pytest.raises(ValueError, match="different rows"):
        ho.check_identical_rows(broken.reset_index(drop=True))


def test_one_se_rule_prefers_simplest_within_threshold():
    configs = [{"config_id": "ridge_control", "family": "ridge", "is_control": True, "params": {"alpha": 10.0}},
               {"config_id": "ridge_a", "family": "ridge", "is_control": False, "params": {"alpha": 1.0}},
               {"config_id": "ridge_b", "family": "ridge", "is_control": False, "params": {"alpha": 100.0}},
               {"config_id": "ridge_c", "family": "ridge", "is_control": False, "params": {"alpha": 1000.0}}]
    summary = pd.DataFrame({"config_id": ["ridge_a", "ridge_b", "ridge_control", "ridge_c"], "family": "ridge",
                            "pooled_mae": [100.0, 104.0, 103.0, 120.0], "standard_error": [5.0, 5.0, 5.0, 5.0],
                            "monthly_mae_sd": 10.0, "is_control": [False, False, True, False]})
    summary["rank_in_family"] = summary.pooled_mae.rank(method="first").astype(int)
    chosen = ho.select_one_se(summary, configs, "ridge")
    assert chosen["best_config_id"] == "ridge_a"
    assert chosen["selected_config_id"] == "ridge_b"  # largest alpha within 105
    assert chosen["configurations_within_one_se"] == 3
    assert chosen["control_rank"] == 2
    assert chosen["selected_minus_control_mae"] == pytest.approx(1.0)


def test_boundary_flags():
    assert ho.boundary_parameters("ridge", {"alpha": ho.RIDGE_ALPHAS[-1]}) == ["alpha"]
    flags = ho.boundary_parameters("random_forest", {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 5,
                                                     "max_features": 0.5, "max_samples": 0.5})
    assert set(flags) == {"n_estimators", "max_depth", "max_samples"}


def test_summary_selection_and_figures_with_all_controls(tmp_path):
    frame = ho.stage_a_frame(synthetic_frame())
    folds = list(ho.inner_folds(frame, ho.STAGE_A_MONTHS[:2]))
    configs = [c for f in ho.FAMILIES for c in ho.sample_configurations(f)[:3]]
    for c in configs:  # keep the synthetic run fast
        if c["family"] == "random_forest":
            c["params"] = {**c["params"], "n_estimators": 10}
    scores = pd.DataFrame([r for c in configs for r in ho.evaluate_configuration(c, folds)[0]])
    summary = ho.summarise(scores, configs, ho.STAGE_A_MONTHS[:2])
    hgb_control = summary.loc[summary.config_id.eq("hist_gradient_boosting_control")].iloc[0]
    assert hgb_control.param_loss == "squared_error" and hgb_control.param_max_features == 1.0
    for family in ho.FAMILIES:
        chosen = ho.select_one_se(summary, configs, family)
        assert chosen["selected_config_id"] in summary.config_id.values
    assert len(ho.sensitivity_figures(summary, tmp_path)) == 3


def test_stage_c_requires_approval():
    with pytest.raises(NotImplementedError, match="approval"):
        ho.run_stage_c()
