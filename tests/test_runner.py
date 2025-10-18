"""Tests for runner module."""

import pytest
import pandas as pd
from pathlib import Path

from bench import data, runner
from bench.models import HeuristicModel


@pytest.fixture
def sample_data():
    """Create sample time series data for testing."""
    return data.make_produce_demo(n_days=120, seed=42)


@pytest.fixture
def temp_dir(tmp_path):
    """Create temporary directory for test outputs."""
    return tmp_path


def test_run_benchmark_basic(sample_data):
    """Test basic run_benchmark functionality."""
    results = runner.run_benchmark(
        df=sample_data,
        model='heuristic',
        folds=3,
        horizon=7,
        seed=42,
        generate_plots=False,
    )

    assert 'metrics' in results
    assert 'predictions' in results
    assert 'model' in results
    assert results['model'] == 'heuristic'
    assert results['folds'] == 3
    assert results['horizon'] == 7


def test_run_benchmark_with_output(sample_data, temp_dir):
    """Test run_benchmark with output directory."""
    results = runner.run_benchmark(
        df=sample_data,
        model='heuristic',
        folds=3,
        horizon=7,
        seed=42,
        output_dir=temp_dir,
        generate_plots=True,
    )

    # Check output files were created
    model_dir = temp_dir / 'heuristic'
    assert model_dir.exists()
    assert (model_dir / 'metrics.json').exists()
    assert (model_dir / 'predictions.csv').exists()
    assert (model_dir / 'plots').exists()


def test_run_benchmark_model_instance(sample_data):
    """Test run_benchmark with model instance."""
    model = HeuristicModel()

    results = runner.run_benchmark(
        df=sample_data,
        model=model,
        folds=3,
        horizon=7,
        seed=42,
        generate_plots=False,
    )

    assert results['model'] == 'heuristic'
    assert 'metrics' in results


def test_run_benchmark_invalid_horizon(sample_data):
    """Test that invalid horizon raises error."""
    with pytest.raises(ValueError, match="Horizon must be 7"):
        runner.run_benchmark(
            df=sample_data,
            model='heuristic',
            folds=3,
            horizon=14,  # Invalid
        )


def test_run_benchmark_invalid_folds(sample_data):
    """Test that invalid folds raises error."""
    with pytest.raises(ValueError, match="must be >= 3"):
        runner.run_benchmark(
            df=sample_data,
            model='heuristic',
            folds=2,  # Invalid
        )


def test_run_benchmark_unknown_model(sample_data):
    """Test that unknown model name raises error."""
    with pytest.raises(ValueError, match="Unknown model"):
        runner.run_benchmark(
            df=sample_data,
            model='unknown_model',
            folds=3,
        )


def test_compare_models(sample_data):
    """Test compare_models functionality."""
    results = runner.compare_models(
        df=sample_data,
        models=['heuristic'],  # Use only one for speed
        folds=3,
        horizon=7,
        seed=42,
    )

    assert 'heuristic' in results
    assert 'metrics' in results['heuristic']


def test_compare_models_with_output(sample_data, temp_dir):
    """Test compare_models with output directory."""
    results = runner.compare_models(
        df=sample_data,
        models=['heuristic'],
        folds=3,
        horizon=7,
        seed=42,
        output_dir=temp_dir,
    )

    # Check outputs
    assert (temp_dir / 'heuristic').exists()
    assert (temp_dir / 'heuristic' / 'metrics.json').exists()


def test_print_comparison(sample_data):
    """Test print_comparison functionality."""
    results = runner.compare_models(
        df=sample_data,
        models=['heuristic'],
        folds=3,
        seed=42,
    )

    df = runner.print_comparison(results)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert 'Model' in df.columns
    assert 'MAE' in df.columns


def test_run_benchmark_metrics_structure(sample_data):
    """Test that metrics have correct structure."""
    results = runner.run_benchmark(
        df=sample_data,
        model='heuristic',
        folds=3,
        generate_plots=False,
    )

    metrics = results['metrics']
    assert 'MAE' in metrics
    assert 'MAE_std' in metrics
    assert 'MAPE' in metrics
    assert 'MAPE_std' in metrics

    assert isinstance(metrics['MAE'], float)
    assert metrics['MAE'] > 0


def test_run_benchmark_predictions_structure(sample_data):
    """Test that predictions have correct structure."""
    results = runner.run_benchmark(
        df=sample_data,
        model='heuristic',
        folds=3,
        generate_plots=False,
    )

    predictions = results['predictions']
    assert isinstance(predictions, pd.DataFrame)
    assert 'fold' in predictions.columns
    assert 't' in predictions.columns
    assert 'y_true' in predictions.columns
    assert 'y_pred' in predictions.columns

    # Should have 3 folds * 7 predictions = 21 rows
    assert len(predictions) == 3 * 7


def test_compare_models_default_models(sample_data):
    """Test compare_models with default model list."""
    # This will try to run all three models, which may take time
    # We just check it runs without error
    results = runner.compare_models(
        df=sample_data,
        folds=3,  # Use fewer folds for speed
        seed=42,
    )

    # Should have attempted all models
    assert len(results) >= 1
    # At least heuristic should work
    assert 'heuristic' in results
