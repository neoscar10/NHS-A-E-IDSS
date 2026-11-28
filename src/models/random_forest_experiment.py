
"""
NHS Type 1 A&E attendance forecasting using Random Forest.

Day 4:
    Initial training experiment.

Day 5:
    Expanding-window validation across 12 months of 2025.

The locked 2026 test dataset is not scored.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

from src.models.evaluation_splits import (
    load_verified_features,
    assign_chronological_splits,
    get_expanding_window_split,
)

from src.models.supervised_models import (
    get_core_feature_columns,
    select_training_fold,
    prepare_feature_matrix,
    fit_model,
    predict_with_model,
)


# ==================================================
# 1. RANDOM FOREST CONFIGURATION
# ==================================================

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "max_features": 1.0,
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": 2,
}

TARGET_COLUMN = "target_type1_attendances"

VALIDATION_MONTHS = pd.date_range(
    start="2025-01-01",
    end="2025-12-01",
    freq="MS",
)


# ==================================================
# 2. EVALUATION METRICS
# ==================================================

def calculate_metrics(actual, predicted):
    """Calculate MAE, RMSE and WAPE."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes differ.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual values are not finite.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions are not finite.")

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    denominator = np.abs(actual).sum()

    if denominator == 0:
        raise ValueError("WAPE is undefined for zero total demand.")

    wape = (
        np.abs(actual - predicted).sum()
        / denominator
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "wape_pct": float(wape),
    }


# ==================================================
# 3. INITIAL TRAINING EXPERIMENT
# ==================================================

def run_initial_experiment(project_root):
    """Train the initial January 2025 model."""

    features, provenance = load_verified_features(
        project_root
    )

    split_df = assign_chronological_splits(features)

    feature_columns = get_core_feature_columns()

    target_month = "2025-01"

    train_df, fold_info = select_training_fold(
        split_df,
        target_month,
        complete_core_only=True,
    )

    X_train = prepare_feature_matrix(
        train_df,
        feature_columns=feature_columns,
    )

    y_train = train_df[TARGET_COLUMN].to_numpy()

    print("\nDataset shape:", features.shape)
    print("Forecast target:", target_month)
    print("Training rows:", len(train_df))
    print("Latest training month:",
          train_df["target_period"].max())

    print("Number of features:", len(feature_columns))
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("\nTraining Random Forest...")

    model = fit_model(
        "random_forest",
        train_df,
        feature_columns=feature_columns,
        **RF_PARAMS,
    )

    predictions = model.predict(X_train)

    metrics = calculate_metrics(
        y_train,
        predictions,
    )

    print("\n--- Training Diagnostics ---")

    print(f"Training MAE: {metrics['mae']:.4f}")
    print(f"Training RMSE: {metrics['rmse']:.4f}")
    print(f"Training WAPE: {metrics['wape_pct']:.4f}%")

    print("\nValidation set scored: False")
    print("Test set scored: False")

    return model


# ==================================================
# 4. TRAIN AND VALIDATE ONE MONTH
# ==================================================

def run_validation_fold(split_df, target_month, params):
    """Train and evaluate Random Forest for one month."""

    target_month = pd.Timestamp(target_month)

    # Prevent accidental evaluation of the locked test set.
    if target_month not in VALIDATION_MONTHS:
        raise ValueError(
            "Only 2025 validation months are permitted."
        )

    feature_columns = get_core_feature_columns()

    # Select historical training observations.
    train_df, fold_info = select_training_fold(
        split_df,
        target_month,
        complete_core_only=True,
    )

    # Retrieve the corresponding evaluation observations.
    fold = get_expanding_window_split(
        split_df,
        target_month,
    )

    if fold["partition"] != "validation":
        raise ValueError("Expected a validation partition.")

    validation_df = fold["eval_evaluable_df"].copy()

    # Confirm that the training cutoff is respected.
    latest_allowed_month = (
        target_month - pd.DateOffset(months=2)
    )

    if train_df["target_period"].max() > latest_allowed_month:
        raise ValueError("Data leakage detected.")

    # Train a fresh Random Forest for this month.
    model = fit_model(
        "random_forest",
        train_df,
        feature_columns=feature_columns,
        **params,
    )

    # Generate predictions using the shared utility.
    predictions = predict_with_model(
        model,
        validation_df,
        feature_columns=feature_columns,
        clip_non_negative=True,
    )

    # Store provider-level predictions.
    results = validation_df[
        [
            "org_code",
            "origin_period",
            "decision_date",
            "target_period",
            TARGET_COLUMN,
        ]
    ].copy()

    results = results.rename(
        columns={TARGET_COLUMN: "actual"}
    )

    results["raw_prediction"] = (
        predictions["raw_prediction"].to_numpy()
    )

    results["prediction"] = (
        predictions["prediction"].to_numpy()
    )

    results["was_clipped"] = (
        predictions["was_clipped"].to_numpy()
    )

    results["absolute_error"] = np.abs(
        results["actual"] - results["prediction"]
    )

    results["training_rows"] = len(train_df)

    results["training_cutoff"] = (
        latest_allowed_month.strftime("%Y-%m")
    )

    # Calculate metrics for this month.
    metrics = calculate_metrics(
        results["actual"],
        results["prediction"],
    )

    monthly_result = {
        "target_month": target_month.strftime("%Y-%m"),
        "training_cutoff": latest_allowed_month.strftime("%Y-%m"),
        "training_rows": len(train_df),
        "validation_rows": len(results),
        **metrics,
    }

    return results, monthly_result


# ==================================================
# 5. COMPLETE 12-MONTH VALIDATION
# ==================================================

def run_full_validation(project_root, params=None):
    """Evaluate Random Forest across all 2025 months."""

    project_root = Path(project_root)

    params = RF_PARAMS.copy() if params is None else params.copy()

    features, provenance = load_verified_features(
        project_root
    )

    split_df = assign_chronological_splits(features)

    all_predictions = []
    monthly_metrics = []

    print("\n" + "=" * 60)
    print("RANDOM FOREST VALIDATION EXPERIMENT")
    print("=" * 60)

    for target_month in VALIDATION_MONTHS:

        print(
            f"\nTraining for {target_month.strftime('%Y-%m')}..."
        )

        predictions, metrics = run_validation_fold(
            split_df,
            target_month,
            params,
        )

        all_predictions.append(predictions)
        monthly_metrics.append(metrics)

        print("Training rows:", metrics["training_rows"])
        print("Validation rows:", metrics["validation_rows"])

        print(f"MAE: {metrics['mae']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"WAPE: {metrics['wape_pct']:.4f}%")

    # Combine predictions from all 12 months.
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    monthly_df = pd.DataFrame(monthly_metrics)

    # Verify expected validation coverage.
    if len(predictions_df) != 1452:
        raise ValueError("Expected 1,452 validation predictions.")

    if predictions_df["org_code"].nunique() != 121:
        raise ValueError("Expected 121 distinct providers.")

    if predictions_df.duplicated(
        subset=["org_code", "target_period"]
    ).any():
        raise ValueError("Duplicate validation predictions.")

    if len(monthly_df) != 12:
        raise ValueError("Expected 12 validation months.")

    if not (monthly_df["validation_rows"] == 121).all():
        raise ValueError("Expected 121 predictions per month.")

    # Verify exact coverage against eligible validation rows.
    expected = split_df.loc[
        (split_df["split"] == "validation")
        & split_df["evaluation_eligible"]
    ]

    expected_keys = set(
        zip(expected["org_code"], expected["target_period"])
    )

    predicted_keys = set(
        zip(
            predictions_df["org_code"],
            predictions_df["target_period"],
        )
    )

    if expected_keys != predicted_keys:
        raise ValueError("Validation observation coverage differs.")

    # Calculate overall metrics from all predictions.
    overall_metrics = calculate_metrics(
        predictions_df["actual"],
        predictions_df["prediction"],
    )

    # Save results locally.
    output_dir = project_root / "outputs" / "random_forest"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_df.to_csv(
        output_dir / "validation_predictions.csv",
        index=False,
    )

    monthly_df.to_csv(
        output_dir / "monthly_metrics.csv",
        index=False,
    )

    metadata = {
        "model": "random_forest",
        "partition": "validation",
        "test_set_evaluated": False,
        "validation_start": "2025-01",
        "validation_end": "2025-12",
        "validation_months": 12,
        "n_predictions": len(predictions_df),
        "n_providers": predictions_df["org_code"].nunique(),
        "feature_columns": get_core_feature_columns(),
        "hyperparameters": params,
        "metrics": overall_metrics,
        "provenance": provenance,
    }

    with open(
        output_dir / "experiment_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4, default=str)

    print("\n" + "=" * 60)
    print("OVERALL RANDOM FOREST VALIDATION RESULTS")
    print("=" * 60)

    print("Total predictions:", len(predictions_df))
    print("Distinct providers:",
          predictions_df["org_code"].nunique())

    print(f"MAE: {overall_metrics['mae']:.4f}")
    print(f"RMSE: {overall_metrics['rmse']:.4f}")
    print(f"WAPE: {overall_metrics['wape_pct']:.4f}%")

    print("\nTest set scored: False")
    print("Results saved to:", output_dir)

    return predictions_df, monthly_df, overall_metrics


# ==================================================
# 6. COMPARE RANDOM FOREST WITH BASELINES
# ==================================================

def compare_with_baselines(project_root, rf_metrics):
    """Compare models on the 2025 validation dataset."""

    project_root = Path(project_root)

    baseline_path = (
        project_root
        / "outputs"
        / "baselines"
        / "validation_baseline_comparison.csv"
    )

    baselines = pd.read_csv(baseline_path)

    if not (baselines["n_observations"] == 1452).all():
        raise ValueError("Baseline observation count differs.")

    comparison = baselines[
        ["display_name", "mae", "rmse", "wape_pct"]
    ].copy()

    comparison = comparison.rename(
        columns={"display_name": "model"}
    )

    rf_result = pd.DataFrame([
        {
            "model": "Random Forest",
            **rf_metrics,
        }
    ])

    comparison = pd.concat(
        [comparison, rf_result],
        ignore_index=True,
    )

    comparison = comparison.sort_values(
        "mae"
    ).reset_index(drop=True)

    output_path = (
        project_root
        / "outputs"
        / "random_forest"
        / "model_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False,
    )

    print("\n--- MODEL COMPARISON ---")
    print(comparison.round(4).to_string(index=False))

    return comparison

# ==================================================
# HYPERPARAMETER TUNING
# ==================================================

def run_hyperparameter_tuning(project_root):
    """Tune Random Forest using only 2025 validation."""

    from itertools import product

    project_root = Path(project_root)

    # Load the verified dataset.
    features, provenance = load_verified_features(
        project_root
    )

    split_df = assign_chronological_splits(features)

    # Hyperparameters to investigate.
    parameter_grid = {
        "max_depth": [8, 12],
        "min_samples_leaf": [3, 5],
    }

    combinations = list(product(
        parameter_grid["max_depth"],
        parameter_grid["min_samples_leaf"],
    ))

    tuning_results = []

    print("\n" + "=" * 60)
    print("RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 60)

    # Test each parameter combination.
    for experiment_id, (depth, leaf) in enumerate(
        combinations,
        start=1,
    ):

        params = RF_PARAMS.copy()

        params["max_depth"] = depth
        params["min_samples_leaf"] = leaf

        print(f"\nExperiment {experiment_id}")
        print("Maximum depth:", depth)
        print("Minimum samples leaf:", leaf)

        all_predictions = []

        # Use the same 12 validation months.
        for target_month in VALIDATION_MONTHS:

            predictions, monthly_metrics = (
                run_validation_fold(
                    split_df,
                    target_month,
                    params,
                )
            )

            all_predictions.append(predictions)

            print(
                f"  {target_month.strftime('%Y-%m')}"
                f" | MAE: {monthly_metrics['mae']:.2f}"
            )

        # Combine predictions across all months.
        predictions_df = pd.concat(
            all_predictions,
            ignore_index=True,
        )

        # Verify validation coverage.
        expected = split_df.loc[
            (split_df["split"] == "validation")
            & split_df["evaluation_eligible"]
        ]

        keys = ["org_code", "target_period"]

        if len(predictions_df) != 1452:
            raise ValueError(
                "Incorrect validation prediction count."
            )

        if predictions_df.duplicated(keys).any():
            raise ValueError(
                "Duplicate validation predictions."
            )

        if set(map(tuple, predictions_df[keys].to_numpy())) != \
           set(map(tuple, expected[keys].to_numpy())):
            raise ValueError(
                "Validation observation coverage differs."
            )

        # Calculate overall evaluation metrics.
        metrics = calculate_metrics(
            predictions_df["actual"],
            predictions_df["prediction"],
        )

        tuning_results.append({
            "experiment_id": experiment_id,
            **params,
            "n_predictions": len(predictions_df),
            **metrics,
        })

        print("\nExperiment results:")

        print(f"MAE: {metrics['mae']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"WAPE: {metrics['wape_pct']:.4f}%")

    # Create the tuning leaderboard.
    tuning_df = pd.DataFrame(tuning_results)

    # Rank configurations by MAE.
    tuning_df = tuning_df.sort_values(
        ["mae", "rmse", "wape_pct"]
    ).reset_index(drop=True)

    tuning_df.insert(
        0,
        "rank",
        range(1, len(tuning_df) + 1),
    )

    # Save tuning results separately.
    output_dir = (
        project_root
        / "outputs"
        / "random_forest"
        / "tuning"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tuning_df.to_csv(
        output_dir / "hyperparameter_results.csv",
        index=False,
    )

    # Retrieve the best configuration.
    best = tuning_df.iloc[0]

    best_params = RF_PARAMS.copy()

    best_params["max_depth"] = int(
        best["max_depth"]
    )

    best_params["min_samples_leaf"] = int(
        best["min_samples_leaf"]
    )

    metadata = {
        "selection_metric": "mae",
        "partition": "validation",
        "test_set_evaluated": False,
        "configurations_evaluated": len(combinations),
        "parameter_grid": parameter_grid,
        "best_hyperparameters": best_params,
        "best_metrics": {
            "mae": float(best["mae"]),
            "rmse": float(best["rmse"]),
            "wape_pct": float(best["wape_pct"]),
        },
        "provenance": provenance,
    }

    with open(
        output_dir / "best_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            default=str,
        )

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING LEADERBOARD")
    print("=" * 60)

    display_columns = [
        "rank",
        "max_depth",
        "min_samples_leaf",
        "mae",
        "rmse",
        "wape_pct",
    ]

    print(
        tuning_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest hyperparameters:")

    for key, value in best_params.items():
        print(f"{key}: {value}")

    print("\nTest set scored: False")
    print("Results saved to:", output_dir)

    return tuning_df, best_params


# ==================================================
# 7. MAIN PROGRAM
# ==================================================

# ==================================================
# MAIN PROGRAM
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "initial",
            "validation",
            "tuning",
        ],
        default="initial",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]

    if args.mode == "initial":

        run_initial_experiment(project_root)

    elif args.mode == "validation":

        predictions, monthly, metrics = (
            run_full_validation(project_root)
        )

        compare_with_baselines(
            project_root,
            metrics,
        )

    elif args.mode == "tuning":

        run_hyperparameter_tuning(project_root)
