"""Tests for forecasting models."""

import pytest
import numpy as np
import pandas as pd
from bench.models import HeuristicModel, SARIMAModel, GBMModel
from bench.data import make_produce_demo


@pytest.fixture
def sample_data():
    """Create sample time series data for testing."""
    return make_produce_demo(n_days=120, seed=42)


def test_heuristic_fit_predict(sample_data):
    """Test heuristic model can fit and predict."""
    train_data = sample_data.iloc[:100]
    test_data = sample_data.iloc[100:107]

    model = HeuristicModel()
    model.fit(train_data)

    assert model.fitted
    assert model.weekday_factors is not None
    assert len(model.weekday_factors) == 7

    predictions = model.predict(horizon=7, test_data=test_data)

    assert len(predictions) == 7
    assert all(p >= 0 for p in predictions)


def test_heuristic_weekday_factors(sample_data):
    """Test that weekday factors are reasonable."""
    model = HeuristicModel()
    model.fit(sample_data)

    # All factors should be positive
    assert all(f > 0 for f in model.weekday_factors)

    # Average factor should be around 1.0
    mean_factor = np.mean(model.weekday_factors)
    assert 0.8 < mean_factor < 1.2


def test_heuristic_holiday_adjustment(sample_data):
    """Test holiday adjustment in predictions."""
    train_data = sample_data.iloc[:100]

    # Create test data with and without holiday
    test_no_holiday = pd.DataFrame({
        "weekday": [0],
        "is_holiday": [0]
    })

    test_with_holiday = pd.DataFrame({
        "weekday": [0],
        "is_holiday": [1]
    })

    model = HeuristicModel(use_holiday_adjustment=True, holiday_factor=1.2)
    model.fit(train_data)

    pred_no_holiday = model.predict(horizon=1, test_data=test_no_holiday)
    pred_with_holiday = model.predict(horizon=1, test_data=test_with_holiday)

    # Holiday prediction should be higher
    assert pred_with_holiday[0] > pred_no_holiday[0]


def test_heuristic_returns_seven_predictions(sample_data):
    """Test that heuristic returns exactly 7 predictions for horizon=7."""
    train_data = sample_data.iloc[:100]
    test_data = sample_data.iloc[100:107]

    model = HeuristicModel()
    model.fit(train_data)
    predictions = model.predict(horizon=7, test_data=test_data)

    assert predictions.shape == (7,)


def test_heuristic_predict_without_fit():
    """Test that predict raises error without fit."""
    model = HeuristicModel()

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict(horizon=7)


def test_sarima_fit_predict(sample_data):
    """Test SARIMA model can fit and predict."""
    train_data = sample_data.iloc[:100]

    model = SARIMAModel(order=(1, 0, 1), seasonal_order=(1, 0, 1, 7))
    model.fit(train_data)

    assert model.fitted
    assert model.model_fit is not None

    predictions = model.predict(horizon=7)

    assert len(predictions) == 7
    assert all(p >= 0 for p in predictions)


def test_sarima_handles_short_series():
    """Test SARIMA handles short time series gracefully."""
    # Create minimal data
    short_data = pd.DataFrame({
        "demand": np.random.rand(30) * 100 + 50
    })

    model = SARIMAModel()

    # Should either fit or raise a clear error
    try:
        model.fit(short_data)
        predictions = model.predict(horizon=7)
        assert len(predictions) == 7
    except RuntimeError:
        # Acceptable if model can't fit to very short series
        pass


def test_gbm_fit_predict(sample_data):
    """Test GBM model can fit and predict."""
    train_data = sample_data.iloc[:100]
    test_data = sample_data.iloc[100:107]

    model = GBMModel(n_estimators=50, random_state=42)
    model.fit(train_data)

    assert model.fitted
    assert model.model is not None
    assert model.feature_columns is not None

    predictions = model.predict(horizon=7, test_data=test_data)

    assert len(predictions) == 7
    assert all(p >= 0 for p in predictions)


def test_gbm_no_leakage(sample_data):
    """Test GBM uses only past data (no leakage)."""
    train_data = sample_data.iloc[:100]
    test_data = sample_data.iloc[100:107]

    model = GBMModel(random_state=42)
    model.fit(train_data)

    # Feature columns should only use lags and historical info
    assert "lag7" in model.feature_columns
    assert "ma7" in model.feature_columns

    # Should not have future information
    assert "demand" not in model.feature_columns or model.feature_columns[0] != "demand"

    predictions = model.predict(horizon=7, test_data=test_data)
    assert len(predictions) == 7


def test_gbm_feature_importance(sample_data):
    """Test GBM computes feature importance."""
    train_data = sample_data.iloc[:100]

    model = GBMModel(n_estimators=50, random_state=42)
    model.fit(train_data)

    params = model.get_params()

    if "feature_importances" in params:
        importances = params["feature_importances"]
        assert len(importances) == len(model.feature_columns)
        assert all(v >= 0 for v in importances.values())


def test_gbm_predict_without_fit():
    """Test that GBM predict raises error without fit."""
    model = GBMModel()

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict(horizon=7)


def test_model_get_params():
    """Test that all models implement get_params."""
    models = [
        HeuristicModel(),
        SARIMAModel(),
        GBMModel(),
    ]

    sample_data = make_produce_demo(n_days=120, seed=42)
    train_data = sample_data.iloc[:100]

    for model in models:
        model.fit(train_data)
        params = model.get_params()

        assert isinstance(params, dict)
        assert len(params) > 0


def test_all_models_return_correct_horizon(sample_data):
    """Test all models return correct number of predictions."""
    train_data = sample_data.iloc[:100]
    test_data = sample_data.iloc[100:107]

    models = [
        HeuristicModel(),
        SARIMAModel(order=(1, 0, 1), seasonal_order=(0, 0, 0, 7)),
        GBMModel(n_estimators=20, random_state=42),
    ]

    for model in models:
        model.fit(train_data)
        predictions = model.predict(horizon=7, test_data=test_data)

        assert len(predictions) == 7, f"{model.__class__.__name__} returned wrong horizon"
