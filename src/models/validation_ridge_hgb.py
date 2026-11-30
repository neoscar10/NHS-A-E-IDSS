"""Phase B Step 9: Publication-aware expanding-window validation, conservative tuning,
and 13-vs-19 feature ablation for Ridge Regression and Histogram Gradient Boosting.

Strictly scoped to ``ridge`` and ``hist_gradient_boosting`` on the approved 2025
validation partition (``2025-01`` through ``2025-12``, 1,452 evaluable
provider-months across 121 providers). The 2026 final test set is never accessed
or evaluated.

All shared feature definitions, chronological splits, baseline metrics, and model
training/prediction pipelines are reused directly from:
- ``src/models/feature_engineering.py``
- ``src/models/evaluation_splits.py``
- ``src/models/baselines.py``
- ``src/models/supervised_models.py``
"""
from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.cohort_selection import sha256_file
from src.models.baselines import (
    compute_regression_metrics,
    evaluate_validation_baselines,
)
from src.models.evaluation_splits import (
    assign_chronological_splits,
    iter_expanding_window_splits,
    load_verified_features,
)
from src.models.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    CORE_FEATURE_COLUMNS,
    OPTIONAL_FEATURE_COLUMNS,
    PROHIBITED_PREDICTOR_COLUMNS,
    TARGET_COLUMN,
)
from src.models.supervised_models import (
    RANDOM_SEED,
    fit_model,
    get_environment_versions,
    predict_with_model,
    prepare_feature_matrix,
    select_training_fold,
)

ASSIGNED_MODELS: tuple[str, ...] = ("ridge", "hist_gradient_boosting")

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "core_13": tuple(CORE_FEATURE_COLUMNS),
    "full_19": tuple(ALL_FEATURE_COLUMNS),
}

# Predefined relative MAE tolerance (0.5%) for preferring a simpler configuration
# when validation performance is practically indistinguishable.
SIMPLICITY_MAE_TOLERANCE_PCT = 0.5


@dataclass(frozen=True)
class ModelConfigSpec:
    """Immutable specification of a predefined Step 9 candidate configuration."""

    model_name: str
    config_code: str
    display_name: str
    params: dict[str, Any]
    is_step8_default: bool
    complexity_rank: int
    stage_label: str


PREDEFINED_MODEL_CONFIGS: tuple[ModelConfigSpec, ...] = (
    # Ridge Regression — same StandardScaler + Ridge pipeline, conservative alpha grid
    ModelConfigSpec(
        model_name="ridge",
        config_code="ridge_alpha_10",
        display_name="Ridge (alpha=10.0, Step 8 default)",
        params={"alpha": 10.0},
        is_step8_default=True,
        complexity_rank=1,
        stage_label="stage_9a_default",
    ),
    ModelConfigSpec(
        model_name="ridge",
        config_code="ridge_alpha_1",
        display_name="Ridge (alpha=1.0)",
        params={"alpha": 1.0},
        is_step8_default=False,
        complexity_rank=2,
        stage_label="stage_9b_tuning",
    ),
    ModelConfigSpec(
        model_name="ridge",
        config_code="ridge_alpha_100",
        display_name="Ridge (alpha=100.0)",
        params={"alpha": 100.0},
        is_step8_default=False,
        complexity_rank=2,
        stage_label="stage_9b_tuning",
    ),
    # Histogram Gradient Boosting — three predefined conservative candidates
    ModelConfigSpec(
        model_name="hist_gradient_boosting",
        config_code="hgb_a_default",
        display_name="HGB-A (Step 8 default: lr=0.05, iter=200, leaves=31, min_leaf=20)",
        params={
            "learning_rate": 0.05,
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_SEED,
        },
        is_step8_default=True,
        complexity_rank=2,
        stage_label="stage_9a_default",
    ),
    ModelConfigSpec(
        model_name="hist_gradient_boosting",
        config_code="hgb_b_smaller_trees",
        display_name="HGB-B (smaller trees: lr=0.05, iter=200, leaves=15, min_leaf=20)",
        params={
            "learning_rate": 0.05,
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_SEED,
        },
        is_step8_default=False,
        complexity_rank=1,
        stage_label="stage_9b_tuning",
    ),
    ModelConfigSpec(
        model_name="hist_gradient_boosting",
        config_code="hgb_c_lr010_leaf30",
        display_name="HGB-C (lr=0.10, iter=150, leaves=31, min_leaf=30)",
        params={
            "learning_rate": 0.10,
            "max_iter": 150,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 30,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_SEED,
        },
        is_step8_default=False,
        complexity_rank=2,
        stage_label="stage_9b_tuning",
    ),
)

PREDICTION_OUTPUT_COLUMNS: list[str] = [
    "org_code",
    "origin_period",
    "decision_date",
    "target_period",
    "actual_type1_attendances",
    "model_name",
    "feature_set",
    "configuration_id",
    "raw_prediction",
    "prediction",
    "was_clipped",
    "error",
    "abs_error",
]


def make_configuration_id(config_code: str, feature_set: str) -> str:
    """Return a globally unique, stable configuration identifier."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set!r}; expected one of {tuple(FEATURE_SETS)}")
    return f"{config_code}__{feature_set}"


def get_feature_columns(feature_set: str) -> list[str]:
    """Return canonical predictor columns for ``core_13`` or ``full_19``."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set!r}; expected one of {tuple(FEATURE_SETS)}")
    cols = list(FEATURE_SETS[feature_set])
    overlap = set(cols) & PROHIBITED_PREDICTOR_COLUMNS
    if overlap:
        raise ValueError(f"Prohibited columns detected in {feature_set!r}: {sorted(overlap)}")
    expected_len = 13 if feature_set == "core_13" else 19
    if len(cols) != expected_len:
        raise ValueError(f"Expected {expected_len} features for {feature_set!r}, got {len(cols)}")
    return cols


def prepare_fold_training_data(
    split_df: pd.DataFrame,
    target_period: str | pd.Timestamp,
    feature_set: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the publication-safe historical training fold for ``target_period`` and ``feature_set``.

    Reuses ``src.models.supervised_models.select_training_fold`` (which delegates to
    ``src.models.evaluation_splits.get_expanding_window_split``) so the strict
    ``target_period <= T - 2`` publication cutoff is always enforced. Rows missing any
    required predictor in ``feature_set`` are excluded without imputation.
    """
    feature_cols = get_feature_columns(feature_set)

    if feature_set == "core_13":
        train_df, fold_info = select_training_fold(
            split_df,
            target_period,
            complete_core_only=True,
        )
        fold_info = {
            **fold_info,
            "feature_set": feature_set,
            "n_features": len(feature_cols),
            "excluded_incomplete_feature_rows": int(fold_info["excluded_incomplete_core_rows"]),
        }
    else:
        permissible_df, base_info = select_training_fold(
            split_df,
            target_period,
            complete_core_only=False,
        )
        complete_mask = permissible_df[feature_cols].notna().all(axis=1)
        train_df = permissible_df.loc[complete_mask].reset_index(drop=True)
        fold_info = {
            **base_info,
            "feature_set": feature_set,
            "n_features": len(feature_cols),
            "complete_feature_training_rows": int(complete_mask.sum()),
            "excluded_incomplete_feature_rows": int((~complete_mask).sum()),
            "fitted_training_rows": int(len(train_df)),
            "train_target_start": (
                train_df["target_period"].min().strftime("%Y-%m") if not train_df.empty else ""
            ),
            "train_target_end": (
                train_df["target_period"].max().strftime("%Y-%m") if not train_df.empty else ""
            ),
            "train_distinct_providers": int(train_df["org_code"].nunique()) if not train_df.empty else 0,
        }

    # Explicit defensive check on cutoff and target completeness
    cutoff = pd.Timestamp(f"{fold_info['latest_published_period']}-01")
    if not train_df.empty and (train_df["target_period"] > cutoff).any():
        raise ValueError("Leakage violation: training fold contains targets after latest published cutoff")
    if train_df[TARGET_COLUMN].isna().any():
        raise ValueError("Training fold contains missing target values")

    return train_df, fold_info


def run_expanding_window_validation(
    split_df: pd.DataFrame,
    *,
    model_name: str,
    feature_set: str,
    config_code: str,
    params: dict[str, Any],
    partition: str = "validation",
    verify_fold_isolation: bool = True,
) -> dict[str, Any]:
    """Run publication-aware monthly expanding-window validation for one configuration.

    Strictly restricted to ``partition == "validation"`` (2025-01 through 2025-12).
    Refits a fresh sklearn ``Pipeline`` on every target month strictly from
    ``target_period <= T - 2`` and predicts on evaluable providers at month ``T``.
    """
    if partition != "validation":
        raise ValueError(
            f"Step 9 forbids evaluating partition={partition!r}; only 'validation' is permitted."
        )
    if model_name not in ASSIGNED_MODELS:
        raise ValueError(
            f"Model {model_name!r} is outside Step 9 Ridge/HGB scope; expected one of {ASSIGNED_MODELS}"
        )
    if model_name == "hist_gradient_boosting":
        if params.get("early_stopping", False) is not False:
            raise ValueError("HistGradientBoostingRegressor must enforce early_stopping=False")
        if params.get("random_state") != RANDOM_SEED:
            raise ValueError(f"HistGradientBoostingRegressor must fix random_state={RANDOM_SEED}")

    if "split" not in split_df.columns or "evaluation_eligible" not in split_df.columns:
        split_df = assign_chronological_splits(split_df)

    # Strictly guard against accidental inclusion of test targets in validation iteration
    feature_cols = get_feature_columns(feature_set)
    config_id = make_configuration_id(config_code, feature_set)

    pred_frames: list[pd.DataFrame] = []
    fold_audit_rows: list[dict[str, Any]] = []
    monthly_score_rows: list[dict[str, Any]] = []
    prev_pipe: Any = None

    for step in iter_expanding_window_splits(split_df, partition="validation", complete_features_only=False):
        target_period: pd.Timestamp = step["target_period"]
        eval_df = step["eval_evaluable_df"].copy()
        if eval_df.empty:
            raise ValueError(f"No evaluable validation observations for {target_period.strftime('%Y-%m')}")
        if (eval_df["split"] != "validation").any():
            raise ValueError("Non-validation row encountered in validation fold")

        train_df, fold_info = prepare_fold_training_data(split_df, target_period, feature_set)

        # Strict refit from fresh estimator instance on this fold only
        pipe = fit_model(model_name, train_df, feature_columns=feature_cols, **params)
        if prev_pipe is not None and (
            pipe is prev_pipe or pipe.named_steps["model"] is prev_pipe.named_steps["model"]
        ):
            raise RuntimeError("Fitted pipeline object unexpectedly reused across folds")
        prev_pipe = pipe

        scaler_samples: int | None = None
        if verify_fold_isolation:
            if model_name == "ridge":
                scaler = pipe.named_steps["scaler"]
                scaler_samples = int(scaler.n_samples_seen_)
                X_train = prepare_feature_matrix(train_df, feature_columns=feature_cols, allow_missing=False)
                if scaler_samples != len(train_df):
                    raise ValueError(
                        f"Ridge scaler n_samples_seen_ ({scaler_samples}) != train rows ({len(train_df)})"
                    )
                if not np.allclose(scaler.mean_, X_train.mean(axis=0).to_numpy(), rtol=1e-11, atol=1e-11):
                    raise ValueError("Ridge scaler means do not match current fold training matrix")
            elif model_name == "hist_gradient_boosting":
                est = pipe.named_steps["model"]
                if est.early_stopping is not False:
                    raise ValueError("Fitted HGB unexpectedly enabled early_stopping")
                if est.random_state != RANDOM_SEED:
                    raise ValueError("Fitted HGB random_state does not match fixed seed")

        preds = predict_with_model(
            pipe,
            eval_df,
            clip_non_negative=True,
            feature_columns=feature_cols,
        )

        actual = eval_df[TARGET_COLUMN].astype("float64").to_numpy()
        pred_vals = preds["prediction"].to_numpy(dtype="float64")
        raw_vals = preds["raw_prediction"].to_numpy(dtype="float64")
        was_clipped = preds["was_clipped"].to_numpy(dtype=bool)
        errors = pred_vals - actual
        abs_errors = np.abs(errors)

        fold_pred = pd.DataFrame(
            {
                "org_code": eval_df["org_code"].astype("string").reset_index(drop=True),
                "origin_period": eval_df["origin_period"].reset_index(drop=True),
                "decision_date": eval_df["decision_date"].reset_index(drop=True),
                "target_period": eval_df["target_period"].reset_index(drop=True),
                "actual_type1_attendances": eval_df[TARGET_COLUMN].astype("Int64").reset_index(drop=True),
                "model_name": pd.Series([model_name] * len(eval_df), dtype="string"),
                "feature_set": pd.Series([feature_set] * len(eval_df), dtype="string"),
                "configuration_id": pd.Series([config_id] * len(eval_df), dtype="string"),
                "raw_prediction": raw_vals,
                "prediction": pred_vals,
                "was_clipped": was_clipped,
                "error": errors,
                "abs_error": abs_errors,
            }
        )
        pred_frames.append(fold_pred)

        month_metrics = compute_regression_metrics(actual, pred_vals)
        monthly_score_rows.append(
            {
                "model_name": model_name,
                "feature_set": feature_set,
                "config_code": config_code,
                "configuration_id": config_id,
                "partition": "validation",
                "target_period": target_period,
                "decision_date": step["decision_date"],
                "origin_period": step["latest_published_period"],
                "n_providers": int(len(eval_df)),
                "train_rows_fitted": int(len(train_df)),
                "total_actual_type1": int(eval_df[TARGET_COLUMN].sum()),
                "mae": round(month_metrics["mae"], 4),
                "rmse": round(month_metrics["rmse"], 4),
                "wape_pct": round(month_metrics["wape_pct"], 4),
                "mean_signed_error": round(float(np.mean(errors)), 4),
                "clipped_negative_count": int(was_clipped.sum()),
                "test_evaluated": False,
            }
        )

        fold_audit_rows.append(
            {
                "configuration_id": config_id,
                "model_name": model_name,
                "feature_set": feature_set,
                "target_period": target_period.strftime("%Y-%m"),
                "decision_date": step["decision_date"].strftime("%Y-%m-%d"),
                "latest_published_period": step["latest_published_period"].strftime("%Y-%m"),
                "unpublished_prior_period": step["unpublished_prior_period"].strftime("%Y-%m"),
                "train_target_start": fold_info["train_target_start"],
                "train_target_end": fold_info["train_target_end"],
                "eligible_observed_training_rows": int(fold_info["eligible_observed_training_rows"]),
                "fitted_training_rows": int(fold_info["fitted_training_rows"]),
                "excluded_incomplete_feature_rows": int(fold_info["excluded_incomplete_feature_rows"]),
                "excluded_unpublished_t_minus_1_rows": int(fold_info["excluded_unpublished_t_minus_1_rows"]),
                "train_distinct_providers": int(fold_info["train_distinct_providers"]),
                "eval_evaluable_rows": int(len(eval_df)),
                "eval_excluded_absent_rows": int(len(step["eval_excluded_df"])),
                "eval_excluded_codes": ",".join(step["eval_excluded_df"]["org_code"].tolist()),
                "clipped_negative_count": int(was_clipped.sum()),
                "scaler_n_samples_seen": scaler_samples,
            }
        )

    predictions_df = (
        pd.concat(pred_frames, ignore_index=True)
        .sort_values(["target_period", "org_code"])
        .reset_index(drop=True)[PREDICTION_OUTPUT_COLUMNS]
    )
    if predictions_df.duplicated(["org_code", "target_period"]).any():
        raise ValueError(f"Duplicate (org_code, target_period) keys produced for {config_id}")
    if not np.isfinite(predictions_df["raw_prediction"]).all() or not np.isfinite(predictions_df["prediction"]).all():
        raise ValueError(f"Non-finite predictions produced for {config_id}")
    if (predictions_df["prediction"] < 0.0).any():
        raise ValueError(f"Negative clipped predictions produced for {config_id}")

    overall = compute_regression_metrics(
        predictions_df["actual_type1_attendances"].astype("float64"),
        predictions_df["prediction"],
    )
    fold_audit_df = pd.DataFrame(fold_audit_rows)
    monthly_scores_df = pd.DataFrame(monthly_score_rows)

    summary = {
        "model_name": model_name,
        "feature_set": feature_set,
        "config_code": config_code,
        "configuration_id": config_id,
        "partition": "validation",
        "n_features": len(feature_cols),
        "n_folds": int(len(fold_audit_df)),
        "n_observations": int(len(predictions_df)),
        "n_providers": int(predictions_df["org_code"].nunique()),
        "mae": round(overall["mae"], 4),
        "rmse": round(overall["rmse"], 4),
        "wape_pct": round(overall["wape_pct"], 4),
        "mean_signed_error": round(float(predictions_df["error"].mean()), 4),
        "clipped_negative_count": int(predictions_df["was_clipped"].sum()),
        "test_evaluated": False,
    }
    return {
        "predictions_df": predictions_df,
        "fold_audit_df": fold_audit_df,
        "monthly_scores_df": monthly_scores_df,
        "summary": summary,
    }


def verify_stage_9a_acceptance(
    stage_9a_results: dict[str, dict[str, Any]],
    baseline_predictions_df: pd.DataFrame,
    *,
    expected_folds: int = 12,
    expected_observations: int | None = None,
    expected_providers: int | None = None,
) -> dict[str, Any]:
    """Verify mandatory Stage 9A acceptance conditions before Stage 9B tuning."""
    expected_keys = baseline_predictions_df[["org_code", "target_period"]].sort_values(
        ["target_period", "org_code"]
    ).reset_index(drop=True)

    checks: dict[str, Any] = {}
    for model_name, res in stage_9a_results.items():
        preds = res["predictions_df"]
        audit = res["fold_audit_df"]
        summary = res["summary"]

        if len(audit) != expected_folds:
            raise ValueError(f"Stage 9A failed for {model_name}: expected {expected_folds} folds, got {len(audit)}")
        if expected_observations is not None and len(preds) != expected_observations:
            raise ValueError(
                f"Stage 9A failed for {model_name}: expected {expected_observations} preds, got {len(preds)}"
            )
        if expected_providers is not None and preds["org_code"].nunique() != expected_providers:
            raise ValueError(
                f"Stage 9A failed for {model_name}: expected {expected_providers} providers, "
                f"got {preds['org_code'].nunique()}"
            )
        if preds.duplicated(["org_code", "target_period"]).any():
            raise ValueError(f"Stage 9A failed for {model_name}: duplicate (org_code, target_period) keys")
        if summary["test_evaluated"] is not False:
            raise ValueError(f"Stage 9A failed for {model_name}: test_evaluated must be False")

        # Exact key alignment with baselines (and therefore identical across both models)
        model_keys = preds[["org_code", "target_period"]].sort_values(
            ["target_period", "org_code"]
        ).reset_index(drop=True)
        if not model_keys.equals(expected_keys):
            raise ValueError(f"Stage 9A failed for {model_name}: validation keys do not match baseline keys")

        # Publication-cutoff checks on Jan, Oct, Dec 2025
        audit_by_month = audit.set_index("target_period")
        for target_m, expected_decision, expected_pub in (
            ("2025-01", "2024-12-31", "2024-11"),
            ("2025-10", "2025-09-30", "2025-08"),
            ("2025-12", "2025-11-30", "2025-10"),
        ):
            if target_m in audit_by_month.index:
                row = audit_by_month.loc[target_m]
                if row["decision_date"] != expected_decision or row["latest_published_period"] != expected_pub:
                    raise ValueError(
                        f"Stage 9A cutoff mismatch for {model_name} {target_m}: "
                        f"got decision={row['decision_date']}, pub={row['latest_published_period']}"
                    )
                if row["train_target_end"] > expected_pub:
                    raise ValueError(
                        f"Stage 9A leakage violation for {model_name} {target_m}: "
                        f"train_target_end={row['train_target_end']} > {expected_pub}"
                    )

        checks[model_name] = {
            "configuration_id": summary["configuration_id"],
            "n_folds": summary["n_folds"],
            "n_observations": summary["n_observations"],
            "n_providers": summary["n_providers"],
            "jan_2025_train_rows": int(audit_by_month.loc["2025-01", "fitted_training_rows"]),
            "dec_2025_train_rows": int(audit_by_month.loc["2025-12", "fitted_training_rows"]),
            "matches_baseline_keys": True,
            "all_cutoffs_verified": True,
        }

    return checks


def select_best_configuration_for_model(
    scores_df: pd.DataFrame,
    model_name: str,
    *,
    feature_set_filter: str | None = None,
    simplicity_mae_tolerance_pct: float = SIMPLICITY_MAE_TOLERANCE_PCT,
) -> dict[str, Any]:
    """Apply the predefined retrospective 2025 validation selection rule for one model.

    Predefined rule:
    1. Primary criterion: lowest overall 2025 validation MAE on the common population.
    2. Secondary criterion / parsimony tie-breaker: if a simpler configuration
       (fewer features ``core_13`` < ``full_19``, then lower ``complexity_rank``)
       is within ``simplicity_mae_tolerance_pct`` (default 0.5%) of the minimum MAE
       and has RMSE within 1.0% of the minimum-MAE configuration's RMSE, prefer the
       simpler configuration.
    """
    sub = scores_df.loc[scores_df["model_name"] == model_name].copy()
    if feature_set_filter is not None:
        sub = sub.loc[sub["feature_set"] == feature_set_filter].copy()
    if sub.empty:
        raise ValueError(f"No configuration scores found for model_name={model_name!r}")

    sub["feature_rank"] = sub["feature_set"].map({"core_13": 1, "full_19": 2}).fillna(9).astype(int)
    by_mae = sub.sort_values(["mae", "rmse", "feature_rank", "complexity_rank", "configuration_id"]).reset_index(
        drop=True
    )
    raw_best = by_mae.iloc[0]
    min_mae = float(raw_best["mae"])
    raw_best_rmse = float(raw_best["rmse"])

    # Candidate pool within practical indistinguishability tolerance of min MAE and comparable RMSE
    within_tol = by_mae.loc[
        (by_mae["mae"] <= min_mae * (1.0 + simplicity_mae_tolerance_pct / 100.0))
        & (by_mae["rmse"] <= raw_best_rmse * 1.01)
    ].copy()
    chosen = within_tol.sort_values(
        ["feature_rank", "complexity_rank", "mae", "rmse", "configuration_id"]
    ).iloc[0]

    simplicity_applied = str(chosen["configuration_id"]) != str(raw_best["configuration_id"])
    mae_gap = round(float(chosen["mae"] - min_mae), 4)
    mae_gap_pct = round(100.0 * mae_gap / min_mae, 4) if min_mae > 0 else 0.0

    if simplicity_applied:
        rationale = (
            f"Selected simpler configuration '{chosen['configuration_id']}' "
            f"(MAE={chosen['mae']:.2f}, RMSE={chosen['rmse']:.2f}, WAPE={chosen['wape_pct']:.2f}%) "
            f"over raw lowest-MAE '{raw_best['configuration_id']}' "
            f"(MAE={raw_best['mae']:.2f}, RMSE={raw_best['rmse']:.2f}); "
            f"MAE difference is only +{mae_gap:.2f} (+{mae_gap_pct:.2f}%), within the predefined "
            f"{simplicity_mae_tolerance_pct:.1f}% parsimony tolerance."
        )
    else:
        second_note = ""
        if len(by_mae) > 1:
            runner_up = by_mae.iloc[1]
            delta = float(runner_up["mae"] - min_mae)
            delta_pct = 100.0 * delta / min_mae if min_mae > 0 else 0.0
            second_note = (
                f" Runner-up '{runner_up['configuration_id']}' has MAE={runner_up['mae']:.2f} "
                f"(+{delta:.2f} / +{delta_pct:.2f}%)."
            )
        rationale = (
            f"Selected '{chosen['configuration_id']}' with lowest overall 2025 validation MAE "
            f"(MAE={chosen['mae']:.2f}, RMSE={chosen['rmse']:.2f}, WAPE={chosen['wape_pct']:.2f}%).{second_note}"
        )

    return {
        "model_name": model_name,
        "scope": feature_set_filter or "all_feature_sets",
        "selected_configuration_id": str(chosen["configuration_id"]),
        "selected_config_code": str(chosen["config_code"]),
        "selected_feature_set": str(chosen["feature_set"]),
        "selected_mae": float(chosen["mae"]),
        "selected_rmse": float(chosen["rmse"]),
        "selected_wape_pct": float(chosen["wape_pct"]),
        "raw_lowest_mae_configuration_id": str(raw_best["configuration_id"]),
        "raw_lowest_mae": min_mae,
        "simplicity_tiebreak_applied": bool(simplicity_applied),
        "mae_delta_vs_raw_best": mae_gap,
        "mae_pct_delta_vs_raw_best": mae_gap_pct,
        "selection_rationale": rationale,
        "retrospective_selection_note": (
            "Selected retrospectively by aggregating all 12 months of 2025 validation performance; "
            "this choice would not have been known in January 2025. Independent final assessment "
            "remains reserved for the untouched 2026 test set."
        ),
    }


def build_feature_ablation_table(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Compare paired 13-core vs 19-full validation scores for every (model, config_code)."""
    core = scores_df.loc[scores_df["feature_set"] == "core_13"].copy()
    full = scores_df.loc[scores_df["feature_set"] == "full_19"].copy()
    merged = core.merge(
        full,
        on=["model_name", "config_code", "is_step8_default"],
        suffixes=("_core_13", "_full_19"),
        validate="one_to_one",
    )

    rows = []
    for _, r in merged.iterrows():
        mae_diff = float(r["mae_full_19"] - r["mae_core_13"])
        mae_pct = 100.0 * mae_diff / float(r["mae_core_13"]) if float(r["mae_core_13"]) > 0 else float("nan")
        rmse_diff = float(r["rmse_full_19"] - r["rmse_core_13"])
        rmse_pct = 100.0 * rmse_diff / float(r["rmse_core_13"]) if float(r["rmse_core_13"]) > 0 else float("nan")
        wape_diff = float(r["wape_pct_full_19"] - r["wape_pct_core_13"])

        if mae_pct <= -SIMPLICITY_MAE_TOLERANCE_PCT:
            effect = "improved"
        elif mae_pct >= SIMPLICITY_MAE_TOLERANCE_PCT:
            effect = "worsened"
        else:
            effect = "marginal_difference"

        rows.append(
            {
                "model_name": r["model_name"],
                "config_code": r["config_code"],
                "is_step8_default": bool(r["is_step8_default"]),
                "core_13_configuration_id": r["configuration_id_core_13"],
                "full_19_configuration_id": r["configuration_id_full_19"],
                "n_observations": int(r["n_observations_core_13"]),
                "mae_core_13": round(float(r["mae_core_13"]), 4),
                "mae_full_19": round(float(r["mae_full_19"]), 4),
                "mae_diff_full_minus_core": round(mae_diff, 4),
                "mae_pct_change": round(mae_pct, 4),
                "rmse_core_13": round(float(r["rmse_core_13"]), 4),
                "rmse_full_19": round(float(r["rmse_full_19"]), 4),
                "rmse_diff_full_minus_core": round(rmse_diff, 4),
                "rmse_pct_change": round(rmse_pct, 4),
                "wape_core_13": round(float(r["wape_pct_core_13"]), 4),
                "wape_full_19": round(float(r["wape_pct_full_19"]), 4),
                "wape_diff_pp": round(wape_diff, 4),
                "ablation_effect": effect,
            }
        )
    return pd.DataFrame(rows)


def build_provider_diagnostics(
    predictions_df: pd.DataFrame,
    baseline_predictions_df: pd.DataFrame,
    configuration_ids: list[str],
    continuity_review_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute provider-level 2025 validation diagnostics for selected configs and baselines."""
    frames: list[pd.DataFrame] = []

    # Add supervised model configurations
    for cid in configuration_ids:
        sub = predictions_df.loc[predictions_df["configuration_id"] == cid].copy()
        if sub.empty:
            continue
        for code, g in sub.groupby("org_code", sort=True):
            actual = g["actual_type1_attendances"].astype("float64")
            pred = g["prediction"].astype("float64")
            m = compute_regression_metrics(actual, pred)
            frames.append(
                {
                    "org_code": str(code),
                    "model_name": str(g["model_name"].iloc[0]),
                    "feature_set": str(g["feature_set"].iloc[0]),
                    "configuration_id": cid,
                    "n_months": int(len(g)),
                    "mean_actual_type1": round(float(actual.mean()), 2),
                    "total_actual_type1": int(g["actual_type1_attendances"].sum()),
                    "mae": round(m["mae"], 4),
                    "rmse": round(m["rmse"], 4),
                    "wape_pct": round(m["wape_pct"], 4),
                    "mean_signed_error": round(float((pred - actual).mean()), 4),
                    "max_abs_error": round(float(g["abs_error"].max()), 2),
                    "clipped_negative_count": int(g["was_clipped"].sum()),
                }
            )

    # Add deterministic baselines on the exact same provider population
    for b_id, pred_col in (
        ("baseline_latest_published_t_minus_2", "pred_latest_published"),
        ("baseline_seasonal_naive_t_minus_12", "pred_seasonal_naive"),
    ):
        for code, g in baseline_predictions_df.groupby("org_code", sort=True):
            actual = g["actual_type1_attendances"].astype("float64")
            pred = g[pred_col].astype("float64")
            m = compute_regression_metrics(actual, pred)
            frames.append(
                {
                    "org_code": str(code),
                    "model_name": b_id,
                    "feature_set": "baseline",
                    "configuration_id": b_id,
                    "n_months": int(len(g)),
                    "mean_actual_type1": round(float(actual.mean()), 2),
                    "total_actual_type1": int(g["actual_type1_attendances"].sum()),
                    "mae": round(m["mae"], 4),
                    "rmse": round(m["rmse"], 4),
                    "wape_pct": round(m["wape_pct"], 4),
                    "mean_signed_error": round(float((pred - actual).mean()), 4),
                    "max_abs_error": round(float((pred - actual).abs().max()), 2),
                    "clipped_negative_count": 0,
                }
            )

    diag_df = pd.DataFrame(frames)
    if diag_df.empty:
        return diag_df

    # Assign volume quartiles deterministically from 2025 mean actual Type 1 volume
    vol_map = (
        baseline_predictions_df.groupby("org_code", sort=True)["actual_type1_attendances"]
        .mean()
        .astype("float64")
    )
    quartiles = pd.qcut(vol_map.rank(method="first"), q=4, labels=["Q1_lowest", "Q2_lower_mid", "Q3_upper_mid", "Q4_highest"])
    diag_df["volume_quartile"] = diag_df["org_code"].map(quartiles.astype(str))

    # Optionally attach documented Step 3 continuity review metadata (post-hoc diagnostics only)
    if continuity_review_df is not None and not continuity_review_df.empty:
        keep_cols = [
            c
            for c in (
                "org_code",
                "in_sensitivity_cohort",
                "material_continuity_concern",
                "continuity_category",
                "event_month",
                "related_org_code",
                "recorded_names",
            )
            if c in continuity_review_df.columns
        ]
        cont = continuity_review_df[keep_cols].drop_duplicates("org_code").copy()
        cont["org_code"] = cont["org_code"].astype(str)
        diag_df = diag_df.merge(cont, on="org_code", how="left", validate="many_to_one")

    return diag_df.sort_values(["configuration_id", "mae"], ascending=[True, False]).reset_index(drop=True)


def summarise_cohort_sensitivity(
    predictions_df: pd.DataFrame,
    baseline_predictions_df: pd.DataFrame,
    configuration_ids: list[str],
    continuity_review_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Post-hoc diagnostic comparing primary cohort vs Step 3 sensitivity cohort (109 trusts)."""
    if continuity_review_df is None or "in_sensitivity_cohort" not in continuity_review_df.columns:
        return []

    sens_codes = set(
        continuity_review_df.loc[continuity_review_df["in_sensitivity_cohort"].astype(bool), "org_code"].astype(str)
    )
    records: list[dict[str, Any]] = []

    def _add_pair(label: str, df: pd.DataFrame, pred_col: str) -> None:
        m_all = compute_regression_metrics(df["actual_type1_attendances"].astype("float64"), df[pred_col])
        in_sens = df["org_code"].astype(str).isin(sens_codes)
        df_s = df.loc[in_sens]
        df_f = df.loc[~in_sens]
        m_sens = compute_regression_metrics(df_s["actual_type1_attendances"].astype("float64"), df_s[pred_col])
        m_flag = compute_regression_metrics(df_f["actual_type1_attendances"].astype("float64"), df_f[pred_col])
        records.append(
            {
                "configuration_id": label,
                "primary_n": int(len(df)),
                "primary_mae": round(m_all["mae"], 2),
                "primary_rmse": round(m_all["rmse"], 2),
                "primary_wape_pct": round(m_all["wape_pct"], 2),
                "sensitivity_n": int(len(df_s)),
                "sensitivity_providers": int(df_s["org_code"].nunique()),
                "sensitivity_mae": round(m_sens["mae"], 2),
                "sensitivity_rmse": round(m_sens["rmse"], 2),
                "sensitivity_wape_pct": round(m_sens["wape_pct"], 2),
                "flagged_n": int(len(df_f)),
                "flagged_providers": int(df_f["org_code"].nunique()),
                "flagged_mae": round(m_flag["mae"], 2),
                "flagged_rmse": round(m_flag["rmse"], 2),
                "flagged_wape_pct": round(m_flag["wape_pct"], 2),
            }
        )

    _add_pair("baseline_latest_published_t_minus_2", baseline_predictions_df, "pred_latest_published")
    _add_pair("baseline_seasonal_naive_t_minus_12", baseline_predictions_df, "pred_seasonal_naive")
    for cid in configuration_ids:
        sub = predictions_df.loc[predictions_df["configuration_id"] == cid]
        if not sub.empty:
            _add_pair(cid, sub, "prediction")
    return records


def run_full_step9_validation(
    split_df: pd.DataFrame,
    *,
    continuity_review_df: pd.DataFrame | None = None,
    expected_observations: int | None = None,
    expected_providers: int | None = None,
) -> dict[str, Any]:
    """Execute complete Stage 9A + Stage 9B expanding-window 2025 validation workflow.

    Stage 9A runs first on the Step 8 default configurations with ``core_13`` and
    enforces all acceptance gates before running Stage 9B tuning and 13-vs-19
    feature ablation.
    """
    if "split" not in split_df.columns or "evaluation_eligible" not in split_df.columns:
        split_df = assign_chronological_splits(split_df)

    # Evaluate common 2025 validation baselines directly from approved baseline module
    baseline_res = evaluate_validation_baselines(split_df)
    baseline_preds = baseline_res["predictions_df"]
    baseline_comp = baseline_res["comparison_df"].set_index("baseline")
    best_baseline_mae = float(baseline_comp.loc["latest_published_t_minus_2", "mae"])
    best_baseline_rmse = float(baseline_comp.loc["latest_published_t_minus_2", "rmse"])
    best_baseline_wape = float(baseline_comp.loc["latest_published_t_minus_2", "wape_pct"])
    seasonal_baseline_mae = float(baseline_comp.loc["seasonal_naive_t_minus_12", "mae"])
    seasonal_baseline_rmse = float(baseline_comp.loc["seasonal_naive_t_minus_12", "rmse"])

    # --- Stage 9A: Step 8 default configurations on 13 core predictors ---
    stage_9a_results: dict[str, dict[str, Any]] = {}
    default_specs = [spec for spec in PREDEFINED_MODEL_CONFIGS if spec.is_step8_default]
    for spec in default_specs:
        stage_9a_results[spec.model_name] = run_expanding_window_validation(
            split_df,
            model_name=spec.model_name,
            feature_set="core_13",
            config_code=spec.config_code,
            params=spec.params,
            partition="validation",
            verify_fold_isolation=True,
        )

    stage_9a_checks = verify_stage_9a_acceptance(
        stage_9a_results,
        baseline_preds,
        expected_folds=12,
        expected_observations=expected_observations,
        expected_providers=expected_providers,
    )

    # --- Stage 9B: Conservative tuning grid + 13-vs-19 feature ablation ---
    all_runs: dict[str, dict[str, Any]] = {}
    score_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    monthly_frames: list[pd.DataFrame] = []
    fold_audit_frames: list[pd.DataFrame] = []

    for feature_set in ("core_13", "full_19"):
        for spec in PREDEFINED_MODEL_CONFIGS:
            cid = make_configuration_id(spec.config_code, feature_set)
            if feature_set == "core_13" and spec.is_step8_default:
                # Reuse verified Stage 9A result directly without redundant refit
                res = stage_9a_results[spec.model_name]
            else:
                res = run_expanding_window_validation(
                    split_df,
                    model_name=spec.model_name,
                    feature_set=feature_set,
                    config_code=spec.config_code,
                    params=spec.params,
                    partition="validation",
                    verify_fold_isolation=True,
                )

            # Confirm exact validation population match against baselines for every run
            model_keys = res["predictions_df"][["org_code", "target_period"]].sort_values(
                ["target_period", "org_code"]
            ).reset_index(drop=True)
            base_keys = baseline_preds[["org_code", "target_period"]].sort_values(
                ["target_period", "org_code"]
            ).reset_index(drop=True)
            if not model_keys.equals(base_keys):
                raise ValueError(f"Validation keys mismatch baseline keys for {cid}")

            all_runs[cid] = res
            pred_frames.append(res["predictions_df"])
            monthly_frames.append(res["monthly_scores_df"])
            fold_audit_frames.append(res["fold_audit_df"])

            s = res["summary"]
            mae = float(s["mae"])
            rmse = float(s["rmse"])
            wape = float(s["wape_pct"])
            stage_tag = (
                "stage_9a_default"
                if (spec.is_step8_default and feature_set == "core_13")
                else ("stage_9b_ablation" if feature_set == "full_19" else "stage_9b_tuning")
            )

            score_rows.append(
                {
                    "model_name": s["model_name"],
                    "feature_set": s["feature_set"],
                    "configuration_id": s["configuration_id"],
                    "partition": s["partition"],
                    "n_observations": s["n_observations"],
                    "n_providers": s["n_providers"],
                    "mae": mae,
                    "rmse": rmse,
                    "wape_pct": wape,
                    "test_evaluated": False,
                    "config_code": spec.config_code,
                    "display_name": spec.display_name,
                    "stage": stage_tag,
                    "is_step8_default": spec.is_step8_default,
                    "complexity_rank": spec.complexity_rank,
                    "n_features": s["n_features"],
                    "n_folds": s["n_folds"],
                    "mean_signed_error": s["mean_signed_error"],
                    "clipped_negative_count": s["clipped_negative_count"],
                    "mae_diff_vs_latest_published": round(mae - best_baseline_mae, 4),
                    "mae_pct_change_vs_latest_published": round(100.0 * (mae - best_baseline_mae) / best_baseline_mae, 4),
                    "rmse_diff_vs_latest_published": round(rmse - best_baseline_rmse, 4),
                    "rmse_pct_change_vs_latest_published": round(100.0 * (rmse - best_baseline_rmse) / best_baseline_rmse, 4),
                    "wape_diff_pp_vs_latest_published": round(wape - best_baseline_wape, 4),
                    "mae_diff_vs_seasonal_naive": round(mae - seasonal_baseline_mae, 4),
                    "mae_pct_change_vs_seasonal_naive": round(100.0 * (mae - seasonal_baseline_mae) / seasonal_baseline_mae, 4),
                    "rmse_diff_vs_seasonal_naive": round(rmse - seasonal_baseline_rmse, 4),
                }
            )

    predictions_df = pd.concat(pred_frames, ignore_index=True)[PREDICTION_OUTPUT_COLUMNS]
    configuration_scores_df = pd.DataFrame(score_rows).sort_values(
        ["model_name", "feature_set", "mae", "rmse"]
    ).reset_index(drop=True)
    monthly_scores_df = pd.concat(monthly_frames, ignore_index=True).sort_values(
        ["configuration_id", "target_period"]
    ).reset_index(drop=True)
    fold_audit_df = pd.concat(fold_audit_frames, ignore_index=True)

    # Attach baseline monthly metrics onto monthly_scores_df for side-by-side analysis
    base_monthly = baseline_res["monthly_breakdown_df"][
        [
            "target_period",
            "latest_published_mae",
            "latest_published_rmse",
            "latest_published_wape_pct",
            "seasonal_naive_mae",
            "seasonal_naive_rmse",
            "seasonal_naive_wape_pct",
        ]
    ]
    monthly_scores_df = monthly_scores_df.merge(base_monthly, on="target_period", how="left", validate="many_to_one")

    feature_ablation_df = build_feature_ablation_table(configuration_scores_df)

    # Retrospective selection on 2025 validation only
    selected_core_13 = {
        m: select_best_configuration_for_model(configuration_scores_df, m, feature_set_filter="core_13")
        for m in ASSIGNED_MODELS
    }
    selected_overall = {
        m: select_best_configuration_for_model(configuration_scores_df, m, feature_set_filter=None)
        for m in ASSIGNED_MODELS
    }

    # Provider diagnostics cover both Step 8 defaults and selected configurations (deduplicated)
    diag_cids = list(
        dict.fromkeys(
            [
                make_configuration_id("ridge_alpha_10", "core_13"),
                make_configuration_id("hgb_a_default", "core_13"),
                selected_overall["ridge"]["selected_configuration_id"],
                selected_overall["hist_gradient_boosting"]["selected_configuration_id"],
                selected_core_13["ridge"]["selected_configuration_id"],
                selected_core_13["hist_gradient_boosting"]["selected_configuration_id"],
            ]
        )
    )
    provider_diagnostics_df = build_provider_diagnostics(
        predictions_df,
        baseline_preds,
        diag_cids,
        continuity_review_df=continuity_review_df,
    )
    sensitivity_summary = summarise_cohort_sensitivity(
        predictions_df,
        baseline_preds,
        diag_cids,
        continuity_review_df=continuity_review_df,
    )

    # Check training-row parity between core_13 and full_19 across all 12 folds
    core_fold_counts = (
        fold_audit_df.loc[fold_audit_df["configuration_id"] == "ridge_alpha_10__core_13"]
        .set_index("target_period")["fitted_training_rows"]
        .to_dict()
    )
    full_fold_counts = (
        fold_audit_df.loc[fold_audit_df["configuration_id"] == "ridge_alpha_10__full_19"]
        .set_index("target_period")["fitted_training_rows"]
        .to_dict()
    )
    training_counts_identical = core_fold_counts == full_fold_counts

    selected_payload = {
        "schema_version": "1.0",
        "partition": "validation",
        "test_evaluated": False,
        "selection_rule": {
            "primary_criterion": "lowest overall 2025 validation MAE on common 1,452 observations",
            "secondary_criterion": "RMSE and cross-month/provider consistency",
            "simplicity_tolerance_pct": SIMPLICITY_MAE_TOLERANCE_PCT,
            "retrospective_warning": (
                "Configurations selected using aggregate 2025 validation performance represent "
                "retrospective model development and would not have been known in January 2025."
            ),
        },
        "baselines_2025_validation": baseline_res["summary"]["metrics"],
        "stage_9a_defaults": {
            m: stage_9a_results[m]["summary"] for m in ASSIGNED_MODELS
        },
        "selected_core_13": selected_core_13,
        "selected_overall": selected_overall,
        "training_row_parity_core_vs_full": {
            "identical_across_all_12_folds": bool(training_counts_identical),
            "core_13_train_rows_by_month": core_fold_counts,
            "full_19_train_rows_by_month": full_fold_counts,
        },
        "cohort_sensitivity_post_hoc": sensitivity_summary,
    }

    return {
        "baseline_results": baseline_res,
        "stage_9a_results": stage_9a_results,
        "stage_9a_checks": stage_9a_checks,
        "predictions_df": predictions_df,
        "configuration_scores_df": configuration_scores_df,
        "monthly_scores_df": monthly_scores_df,
        "feature_ablation_df": feature_ablation_df,
        "provider_diagnostics_df": provider_diagnostics_df,
        "fold_audit_df": fold_audit_df,
        "selected_configurations": selected_payload,
    }


def _get_git_provenance(repo: Path) -> dict[str, str]:
    """Read current Git branch and HEAD commit hash without mutating Git state."""
    info = {"branch": "", "head_commit": ""}
    for key, cmd in (
        ("branch", ["git", "branch", "--show-current"]),
        ("head_commit", ["git", "rev-parse", "HEAD"]),
    ):
        try:
            res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=True)
            info[key] = res.stdout.strip()
        except Exception:
            info[key] = "unavailable"
    return info


def export_step9_validation(
    repo: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Load verified features, run full Step 9 validation, and export reproducible evidence."""
    repo = Path(repo).resolve()
    feat_df, provenance = load_verified_features(repo)
    split_df = assign_chronological_splits(feat_df)

    cont_path = repo / "docs/provider_continuity_review.csv"
    continuity_df = pd.read_csv(cont_path) if cont_path.is_file() else None

    results = run_full_step9_validation(
        split_df,
        continuity_review_df=continuity_df,
        expected_observations=1452,
        expected_providers=121,
    )

    dest = (repo / "outputs/validation/ridge_hgb") if output_dir is None else Path(output_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    pred_path = dest / "validation_predictions.csv"
    scores_path = dest / "configuration_scores.csv"
    monthly_path = dest / "monthly_scores.csv"
    provider_path = dest / "provider_diagnostics.csv"
    ablation_path = dest / "feature_ablation.csv"
    fold_audit_path = dest / "fold_audit.csv"
    selected_path = dest / "selected_configurations.json"
    meta_path = dest / "validation_metadata.json"

    results["predictions_df"].to_csv(pred_path, index=False, date_format="%Y-%m-%d")
    results["configuration_scores_df"].to_csv(scores_path, index=False)
    results["monthly_scores_df"].to_csv(monthly_path, index=False, date_format="%Y-%m-%d")
    results["provider_diagnostics_df"].to_csv(provider_path, index=False)
    results["feature_ablation_df"].to_csv(ablation_path, index=False)
    results["fold_audit_df"].to_csv(fold_audit_path, index=False)
    selected_path.write_text(json.dumps(results["selected_configurations"], indent=2) + "\n", encoding="utf-8")

    def _rel(p: Path) -> str:
        return p.relative_to(repo).as_posix() if p.is_relative_to(repo) else str(p)

    # Canonical 12-month schedule summary (taken from ridge_alpha_10__core_13)
    canonical_folds = (
        results["fold_audit_df"]
        .loc[results["fold_audit_df"]["configuration_id"] == "ridge_alpha_10__core_13"]
        .drop(columns=["configuration_id", "model_name", "feature_set", "clipped_negative_count", "scaler_n_samples_seen"])
        .to_dict(orient="records")
    )

    metadata = {
        "schema_version": "1.0",
        "stage": "phase_b_step_9_ridge_hgb_validation",
        "assigned_models": list(ASSIGNED_MODELS),
        "partition": "validation",
        "validation_target_period_start": "2025-01",
        "validation_target_period_end": "2025-12",
        "completed_folds": 12,
        "scored_observations_per_config": 1452,
        "scored_distinct_providers": 121,
        "test_evaluated": False,
        "git": _get_git_provenance(repo),
        "environment": get_environment_versions(),
        "provenance": provenance,
        "feature_sets": {
            "core_13": list(CORE_FEATURE_COLUMNS),
            "optional_6": list(OPTIONAL_FEATURE_COLUMNS),
            "full_19": list(ALL_FEATURE_COLUMNS),
        },
        "target_column": TARGET_COLUMN,
        "prediction_policy": {
            "clip_non_negative": True,
            "preserve_raw_prediction": True,
            "rationale": "Type 1 A&E attendances are non-negative counts; fixed domain rule not tuned on validation or test data.",
        },
        "predefined_configurations": [
            {
                "model_name": spec.model_name,
                "config_code": spec.config_code,
                "display_name": spec.display_name,
                "params": spec.params,
                "is_step8_default": spec.is_step8_default,
                "stage_label": spec.stage_label,
            }
            for spec in PREDEFINED_MODEL_CONFIGS
        ],
        "random_seed": RANDOM_SEED,
        "expanding_window_cutoffs": canonical_folds,
        "stage_9a_acceptance_checks": results["stage_9a_checks"],
        "outputs": {
            "validation_predictions_csv": {
                "path": _rel(pred_path),
                "sha256": sha256_file(pred_path),
                "rows": int(len(results["predictions_df"])),
            },
            "configuration_scores_csv": {
                "path": _rel(scores_path),
                "sha256": sha256_file(scores_path),
                "rows": int(len(results["configuration_scores_df"])),
            },
            "monthly_scores_csv": {
                "path": _rel(monthly_path),
                "sha256": sha256_file(monthly_path),
                "rows": int(len(results["monthly_scores_df"])),
            },
            "provider_diagnostics_csv": {
                "path": _rel(provider_path),
                "sha256": sha256_file(provider_path),
                "rows": int(len(results["provider_diagnostics_df"])),
            },
            "feature_ablation_csv": {
                "path": _rel(ablation_path),
                "sha256": sha256_file(ablation_path),
                "rows": int(len(results["feature_ablation_df"])),
            },
            "fold_audit_csv": {
                "path": _rel(fold_audit_path),
                "sha256": sha256_file(fold_audit_path),
                "rows": int(len(results["fold_audit_df"])),
            },
            "selected_configurations_json": {
                "path": _rel(selected_path),
                "sha256": sha256_file(selected_path),
            },
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        **results,
        "provenance": provenance,
        "metadata": metadata,
        "metadata_path": str(meta_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    res = export_step9_validation(args.repo, output_dir=args.output_dir)
    print(json.dumps(res["selected_configurations"], indent=2))


if __name__ == "__main__":
    main()
