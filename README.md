# RavenSight-Bench

**A reproducible benchmarking framework for produce demand forecasting**

RavenSight-Bench provides a transparent backtesting framework to compare forecasting models for short-horizon demand prediction. It demonstrates research discipline through proper problem framing, baseline establishment, rigorous evaluation, and full reproducibility.

## Features

- **Multiple Models**: Heuristic baseline, Classical (SARIMA/ETS), and ML (Gradient Boosting)
- **Rigorous Backtesting**: Expanding-window cross-validation with configurable folds
- **Comprehensive Metrics**: MAE, MAPE with zero-guards, and per-fold analysis
- **Reproducible**: Deterministic runs with pinned environments and random seeds
- **Rich Outputs**: JSON metrics, CSV predictions, and visualizations
- **Simple API**: Easy-to-use Python interface for scripts and notebooks

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/ashlyngao/ravensight-bench.git
cd ravensight-bench

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install package
pip install -e .
```

### Basic Usage (Python)

```python
from bench import data, runner

# Generate synthetic data
df = data.make_produce_demo(n_days=180, seed=42)

# Run a single model
results = runner.run_benchmark(
    df=df,
    model='heuristic',
    folds=8,
    horizon=7,
    seed=42,
    output_dir='out/'
)

print(f"MAE: {results['metrics']['MAE']:.3f}")
```

### Compare Multiple Models

```python
from bench import data, runner

# Generate data
df = data.make_produce_demo(n_days=180, seed=42)

# Compare all models
results = runner.compare_models(
    df=df,
    models=['heuristic', 'sarima', 'gbm'],
    folds=8,
    seed=42,
    output_dir='out/'
)

# Print comparison table
runner.print_comparison(results)
```

### Using Scripts

```bash
# Run complete benchmark
python scripts/run_benchmark.py
```

### Using Notebooks

Open and run the example notebooks:
- `notebooks/01_quickstart.ipynb` - Basic usage
- `notebooks/02_full_benchmark.ipynb` - Complete workflow with visualizations

## Project Structure

```
ravensight-bench/
├── README.md                    # This file
├── METHODS.md                   # Detailed methodology documentation
├── pyproject.toml              # Project configuration
├── requirements.txt            # Dependencies
├── bench/                      # Main package
│   ├── __init__.py
│   ├── data.py                # Data generation
│   ├── features.py            # Feature engineering
│   ├── backtest.py            # Backtesting framework
│   ├── runner.py              # High-level API
│   └── models/                # Forecasting models
│       ├── heuristic.py       # Heuristic baseline
│       ├── sarima.py          # SARIMA/ETS
│       └── gbm.py             # Gradient Boosting
├── tests/                      # Test suite
│   ├── test_splits.py
│   ├── test_metrics.py
│   ├── test_models.py
│   └── test_runner.py
├── notebooks/                  # Example notebooks
│   ├── 01_quickstart.ipynb
│   └── 02_full_benchmark.ipynb
├── scripts/                    # Utility scripts
│   └── run_benchmark.py
├── data/                       # Generated data
└── out/                        # Model outputs
```

## API Reference

### Data Generation

```python
from bench import data

# Generate synthetic produce demand data
df = data.make_produce_demo(
    n_days=180,          # Number of days
    seed=42,             # Random seed
    trend=0.02,          # Daily trend coefficient
    noise_level=0.15     # Noise standard deviation
)

# Save data
data.save_data(df, output_path='data/', series_name='my_series')

# Load data
df = data.load_data(data_path='data/', series_name='my_series')
```

### Running Benchmarks

```python
from bench import runner

# Run single model benchmark
results = runner.run_benchmark(
    df=df,                    # Time series DataFrame
    model='heuristic',        # Model name or instance
    horizon=7,                # Forecast horizon
    folds=8,                  # Number of backtest folds
    seed=42,                  # Random seed
    output_dir='out/',        # Optional: save outputs
    generate_plots=True       # Generate visualization plots
)

# Compare multiple models
all_results = runner.compare_models(
    df=df,
    models=['heuristic', 'sarima', 'gbm'],
    folds=8,
    horizon=7,
    seed=42,
    output_dir='out/'
)

# Print comparison table
comparison_df = runner.print_comparison(all_results)
```

### Using Custom Models

```python
from bench import runner
from bench.models import HeuristicModel

# Create custom model instance
model = HeuristicModel(
    window=7,
    use_holiday_adjustment=True,
    holiday_factor=1.2
)

# Run benchmark with custom model
results = runner.run_benchmark(
    df=df,
    model=model,  # Pass model instance
    folds=8
)
```

### Accessing Results

```python
# Results structure
results = {
    'metrics': {
        'MAE': 10.5,
        'MAE_std': 2.1,
        'MAPE': 0.12,
        'MAPE_std': 0.03
    },
    'by_fold': [
        {'fold': 1, 'MAE': 11.2, 'MAPE': 0.13, ...},
        {'fold': 2, 'MAE': 9.8, 'MAPE': 0.11, ...},
        ...
    ],
    'predictions': DataFrame,  # fold, t, y_true, y_pred
    'model': 'heuristic',
    'horizon': 7,
    'folds': 8
}

# Access predictions
predictions = results['predictions']
fold_1 = predictions[predictions['fold'] == 1]
```

## Output Structure

When `output_dir` is specified, the following structure is created:

```
out/
  {model_name}/
    metrics.json          # Performance metrics
    predictions.csv       # Predictions for all folds
    plots/
      fold_1.png         # Per-fold visualizations
      fold_2.png
      ...
      aggregate.png      # Combined view
```

### metrics.json Schema

```json
{
  "model": "heuristic",
  "horizon": 7,
  "folds": 8,
  "seed": 42,
  "metrics": {
    "MAE": 10.65,
    "MAE_std": 2.58,
    "MAPE": 0.105,
    "MAPE_std": 0.022
  },
  "by_fold": [
    {"fold": 1, "MAE": 11.16, "MAPE": 0.100, "MAPE_n": 7},
    {"fold": 2, "MAE": 8.97, "MAPE": 0.107, "MAPE_n": 7}
  ],
  "data": {
    "n_obs": 180,
    "series": "produce_demo"
  }
}
```

## Models

### Heuristic Baseline

Simple moving average with weekday adjustment:
```
pred_t = moving_average(last 7 days) × weekday_factor[weekday(t)]
```

Optionally applies holiday multipliers. Provides an interpretable baseline.

### SARIMA

Seasonal ARIMA using statsmodels with weekly seasonality (period=7). Classical time series approach with explicit seasonal modeling.

### ETS

Exponential smoothing with additive seasonality (Holt-Winters). Robust alternative for series with clear seasonal patterns.

### Gradient Boosting (GBM)

XGBoost or sklearn GradientBoosting with engineered features:
- Lag features (lag7)
- Moving averages (ma7)
- Weekday indicators (one-hot)
- Holiday flags

Uses iterative multi-step forecasting to prevent leakage.

## Development

### Running Tests

```bash
# Run all tests
python3 -m pytest

# Verbose output
python3 -m pytest -v

# With coverage report
python3 -m pytest --cov=bench --cov-report=html

# Specific test file
python3 -m pytest tests/test_models.py

# Or use the test runner script
python3 run_tests.py
```

### Code Quality

```bash
# Format code
black bench/ tests/

# Check formatting
black --check bench/ tests/

# Lint code
ruff check bench/ tests/
```

### Running the Demo

```bash
python3 scripts/run_benchmark.py
```

### Cleaning Up

```bash
# Remove generated files
rm -rf out/ data/ htmlcov/ .pytest_cache/ .coverage
find . -type d -name __pycache__ -exec rm -rf {} +
```

## Requirements

- Python 3.11+
- numpy >= 1.24.0
- pandas >= 2.0.0
- statsmodels >= 0.14.0
- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- jupyter >= 1.0.0

See `requirements.txt` for complete list.

## Validation Rules

- **Horizon**: Fixed at 7 days in v0.1
- **Folds**: Minimum 3 folds required
- **Data**: Minimum 120 observations recommended
- **Missing values**: Must be handled (imputed or dropped) before modeling

## Citation

If you use RavenSight-Bench in your research, please cite:

```bibtex
@software{ravensight_bench,
  title={RavenSight-Bench: A Reproducible Benchmarking Framework for Demand Forecasting},
  author={RavenSight Research Team},
  year={2025},
  version={0.1.0}
}
```

## License

MIT License - see LICENSE file for details

## Documentation

- **README.md** (this file): Usage guide and API reference
- **METHODS.md**: Detailed methodology and research documentation
- **notebooks/**: Interactive examples and tutorials

---

**Version**: 0.1.0
**Status**: Research Release
