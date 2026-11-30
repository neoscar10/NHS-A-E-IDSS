
"""
Unit tests for the Random Forest forecasting experiment.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.random_forest_experiment import (
    RF_PARAMS,
    VALIDATION_MONTHS,
    calculate_metrics,
    run_validation_fold,
)

from src.models.evaluation_splits import (
    load_verified_features,
    assign_chronological_splits,
)

from src.models.supervised_models import (
    get_core_feature_columns,
    select_training_fold,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def split_data():

    try:
        features, provenance = load_verified_features(
            PROJECT_ROOT
        )

    except FileNotFoundError as exc:
        pytest.skip(
            f"Required local dataset artefacts unavailable: {exc}"
        )

    return assign_chronological_splits(features)


# TEST 1: Perfect predictions

def test_perfect_predictions():

    actual = [100, 200, 300]

    predicted = [100, 200, 300]

    metrics = calculate_metrics(actual, predicted)

    assert metrics["mae"] == 0
    assert metrics["rmse"] == 0
    assert metrics["wape_pct"] == 0


# TEST 2: Known metric values

def test_metric_calculations():

    actual = [100, 200]

    predicted = [90, 220]

    metrics = calculate_metrics(actual, predicted)

    assert metrics["mae"] == pytest.approx(15)

    assert metrics["rmse"] == pytest.approx(
        np.sqrt(250)
    )

    assert metrics["wape_pct"] == pytest.approx(10)


# TEST 3: Reject empty predictions

def test_empty_predictions_rejected():

    with pytest.raises(ValueError):

        calculate_metrics([], [])


# TEST 4: Reject invalid predictions

def test_non_finite_predictions_rejected():

    with pytest.raises(ValueError):

        calculate_metrics(
            [100, 200],
            [np.nan, 200]
        )


# TEST 5: Preserve genuine zero attendance

def test_zero_attendance_preserved():

    metrics = calculate_metrics(
        [0, 100],
        [10, 100]
    )

    assert metrics["mae"] == pytest.approx(5)

    assert metrics["wape_pct"] == pytest.approx(10)


# TEST 6: Undefined WAPE

def test_zero_total_demand_rejected():

    with pytest.raises(ValueError):

        calculate_metrics(
            [0, 0],
            [10, 20]
        )


# TEST 7: Correct validation months

def test_validation_months():

    assert len(VALIDATION_MONTHS) == 12

    assert all(
        month.year == 2025
        for month in VALIDATION_MONTHS
    )


# TEST 8: Correct number of features

def test_core_feature_count():

    assert len(get_core_feature_columns()) == 13


# TEST 9: Locked test set protection

def test_locked_test_period_rejected():

    with pytest.raises(ValueError):

        run_validation_fold(
            pd.DataFrame(),
            "2026-01-01",
            RF_PARAMS
        )


# TEST 10: Publication delay

def test_january_training_cutoff(split_data):

    train_df, fold_info = select_training_fold(
        split_data,
        "2025-01-01",
        complete_core_only=True
    )

    assert len(train_df) == 2567

    assert train_df["target_period"].max() == (
        pd.Timestamp("2024-11-01")
    )


# TEST 11: All monthly training cutoffs

def test_all_monthly_training_cutoffs(split_data):

    for month in VALIDATION_MONTHS:

        train_df, fold_info = select_training_fold(
            split_data,
            month,
            complete_core_only=True
        )

        cutoff = month - pd.DateOffset(months=2)

        assert (
            train_df["target_period"] <= cutoff
        ).all()


# TEST 12: Prediction coverage and validity

def test_random_forest_predictions(split_data):

    params = RF_PARAMS.copy()

    # Smaller forest for faster unit testing.
    params["n_estimators"] = 10

    predictions, metrics = run_validation_fold(
        split_data,
        "2025-01-01",
        params
    )

    assert len(predictions) == 121

    assert predictions["org_code"].nunique() == 121

    assert np.isfinite(
        predictions["prediction"]
    ).all()

    assert (
        predictions["prediction"] >= 0
    ).all()

    assert not predictions.duplicated(
        ["org_code", "target_period"]
    ).any()

    assert metrics["training_rows"] == 2567

    assert metrics["validation_rows"] == 121


# TEST 13: Reproducibility

def test_random_forest_reproducibility(split_data):

    params = RF_PARAMS.copy()

    params["n_estimators"] = 10

    first, _ = run_validation_fold(
        split_data,
        "2025-01-01",
        params
    )

    second, _ = run_validation_fold(
        split_data,
        "2025-01-01",
        params
    )

    np.testing.assert_allclose(
        first["prediction"],
        second["prediction"]
    )
