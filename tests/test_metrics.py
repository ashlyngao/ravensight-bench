"""Tests for metrics calculations."""

import pytest
import numpy as np
from bench.backtest import calculate_mae, calculate_mape, calculate_metrics, aggregate_fold_metrics


def test_mae_perfect_prediction():
    """Test MAE with perfect predictions."""
    y_true = np.array([10, 20, 30, 40])
    y_pred = np.array([10, 20, 30, 40])

    mae = calculate_mae(y_true, y_pred)
    assert mae == 0.0


def test_mae_known_values():
    """Test MAE against hand-computed values."""
    y_true = np.array([10, 20, 30])
    y_pred = np.array([12, 18, 35])

    # Errors: |10-12| + |20-18| + |30-35| = 2 + 2 + 5 = 9
    # MAE = 9 / 3 = 3.0
    mae = calculate_mae(y_true, y_pred)
    assert mae == 3.0


def test_mape_perfect_prediction():
    """Test MAPE with perfect predictions."""
    y_true = np.array([10, 20, 30, 40])
    y_pred = np.array([10, 20, 30, 40])

    mape, n_valid = calculate_mape(y_true, y_pred)
    assert mape == 0.0
    assert n_valid == 4


def test_mape_known_values():
    """Test MAPE against hand-computed values."""
    y_true = np.array([100, 200, 300])
    y_pred = np.array([110, 180, 330])

    # Percentage errors: |100-110|/100, |200-180|/200, |300-330|/300
    # = 0.1, 0.1, 0.1
    # MAPE = 0.1
    mape, n_valid = calculate_mape(y_true, y_pred)
    assert abs(mape - 0.1) < 1e-10
    assert n_valid == 3


def test_mape_zero_guard():
    """Test MAPE filters out near-zero targets."""
    y_true = np.array([0.01, 100, 200])  # First value below epsilon
    y_pred = np.array([0.5, 110, 180])

    mape, n_valid = calculate_mape(y_true, y_pred, epsilon=0.1)

    # Should only use last 2 values
    # Percentage errors: |100-110|/100, |200-180|/200 = 0.1, 0.1
    assert abs(mape - 0.1) < 1e-10
    assert n_valid == 2


def test_mape_all_zero():
    """Test MAPE when all targets are below epsilon."""
    y_true = np.array([0.01, 0.02, 0.03])
    y_pred = np.array([0.5, 0.6, 0.7])

    mape, n_valid = calculate_mape(y_true, y_pred, epsilon=0.1)

    assert np.isnan(mape)
    assert n_valid == 0


def test_calculate_metrics():
    """Test calculate_metrics returns all metrics."""
    y_true = np.array([100, 200, 300])
    y_pred = np.array([110, 180, 330])

    metrics = calculate_metrics(y_true, y_pred)

    assert "MAE" in metrics
    assert "MAPE" in metrics
    assert "MAPE_n" in metrics

    assert metrics["MAE"] == 20.0  # (10 + 20 + 30) / 3
    assert abs(metrics["MAPE"] - 0.1) < 1e-10
    assert metrics["MAPE_n"] == 3


def test_aggregate_fold_metrics():
    """Test aggregating metrics across folds."""
    fold_metrics = [
        {"MAE": 10.0, "MAPE": 0.1, "MAPE_n": 7},
        {"MAE": 20.0, "MAPE": 0.2, "MAPE_n": 7},
        {"MAE": 30.0, "MAPE": 0.3, "MAPE_n": 7},
    ]

    aggregated = aggregate_fold_metrics(fold_metrics)

    assert "MAE" in aggregated
    assert "MAE_std" in aggregated
    assert "MAPE" in aggregated
    assert "MAPE_std" in aggregated

    assert aggregated["MAE"] == 20.0  # Mean of [10, 20, 30]
    assert abs(aggregated["MAE_std"] - np.std([10, 20, 30])) < 1e-10
    assert abs(aggregated["MAPE"] - 0.2) < 1e-10  # Mean of [0.1, 0.2, 0.3]


def test_aggregate_fold_metrics_with_none():
    """Test aggregating when some MAPE values are None."""
    fold_metrics = [
        {"MAE": 10.0, "MAPE": 0.1, "MAPE_n": 7},
        {"MAE": 20.0, "MAPE": None, "MAPE_n": 0},
        {"MAE": 30.0, "MAPE": 0.3, "MAPE_n": 7},
    ]

    aggregated = aggregate_fold_metrics(fold_metrics)

    assert aggregated["MAE"] == 20.0
    assert aggregated["MAPE"] == 0.2  # Mean of [0.1, 0.3], skipping None


def test_mae_negative_values():
    """Test MAE handles negative predictions."""
    y_true = np.array([10, 20, 30])
    y_pred = np.array([15, -5, 35])

    mae = calculate_mae(y_true, y_pred)
    # Errors: |10-15| + |20-(-5)| + |30-35| = 5 + 25 + 5 = 35
    # MAE = 35 / 3 ≈ 11.67
    assert abs(mae - 35.0/3) < 1e-10


def test_mape_custom_epsilon():
    """Test MAPE with custom epsilon threshold."""
    y_true = np.array([1.0, 100, 200])
    y_pred = np.array([1.5, 110, 180])

    # With epsilon=0.5, first value (1.0) should be included
    mape1, n_valid1 = calculate_mape(y_true, y_pred, epsilon=0.5)
    assert n_valid1 == 3

    # With epsilon=2.0, first value (1.0) should be excluded
    mape2, n_valid2 = calculate_mape(y_true, y_pred, epsilon=2.0)
    assert n_valid2 == 2
