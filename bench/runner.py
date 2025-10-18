"""High-level API for running benchmarks."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from bench.data import validate_data
from bench.backtest import BacktestRunner
from bench.models import HeuristicModel, SARIMAModel, GBMModel
from bench.models.sarima import ETSModel

logger = logging.getLogger(__name__)


def run_benchmark(
    df: pd.DataFrame,
    model: Union[str, object],
    horizon: int = 7,
    folds: int = 8,
    seed: int = 42,
    output_dir: Optional[Path] = None,
    generate_plots: bool = True,
) -> Dict:
    """
    Run benchmark for a single model.

    Parameters
    ----------
    df : pd.DataFrame
        Time series data with 'demand', 'weekday' columns
    model : str or object
        Model name ('heuristic', 'sarima', 'ets', 'gbm') or model instance
    horizon : int
        Forecast horizon (default 7)
    folds : int
        Number of backtest folds (default 8)
    seed : int
        Random seed (default 42)
    output_dir : Path, optional
        Directory to save outputs
    generate_plots : bool
        Whether to generate plots (default True)

    Returns
    -------
    dict
        Results dictionary with metrics, predictions, and metadata
    """
    # Validate inputs
    if horizon != 7:
        raise ValueError(f"Horizon must be 7 in v0.1, got {horizon}")

    if folds < 3:
        raise ValueError(f"Number of folds must be >= 3, got {folds}")

    validate_data(df)

    # Initialize model
    if isinstance(model, str):
        model_name = model
        if model == "heuristic":
            model_instance = HeuristicModel()
        elif model == "sarima":
            model_instance = SARIMAModel()
        elif model == "ets":
            model_instance = ETSModel()
        elif model == "gbm":
            model_instance = GBMModel(random_state=seed)
        else:
            raise ValueError(f"Unknown model: {model}")
    else:
        model_instance = model
        model_name = model.__class__.__name__.lower().replace("model", "")

    logger.info(f"Running {model_name} model: horizon={horizon}, folds={folds}, seed={seed}")

    # Run backtest
    runner = BacktestRunner(df=df, n_folds=folds, horizon=horizon, seed=seed)
    results = runner.run(model_instance)

    # Add metadata
    results["model"] = model_name
    results["horizon"] = horizon
    results["folds"] = folds
    results["seed"] = seed
    results["data"] = {
        "n_obs": len(df),
        "series": "custom",
    }

    # Save outputs if directory provided
    if output_dir is not None:
        output_dir = Path(output_dir) / model_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save metrics
        metrics_data = {
            "model": model_name,
            "horizon": horizon,
            "folds": folds,
            "seed": seed,
            "metrics": results["metrics"],
            "by_fold": results["by_fold"],
            "data": results["data"],
        }

        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics_data, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")

        # Save predictions
        predictions_path = output_dir / "predictions.csv"
        results["predictions"].to_csv(predictions_path, index=False)
        logger.info(f"Saved predictions to {predictions_path}")

        # Generate plots
        if generate_plots:
            plots_dir = output_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            _generate_plots(results["predictions"], plots_dir, folds)
            logger.info(f"Saved plots to {plots_dir}")

    return results


def compare_models(
    df: pd.DataFrame,
    models: List[str] = None,
    horizon: int = 7,
    folds: int = 8,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> Dict[str, Dict]:
    """
    Compare multiple models on the same dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Time series data
    models : list of str, optional
        List of model names (default: ['heuristic', 'sarima', 'gbm'])
    horizon : int
        Forecast horizon (default 7)
    folds : int
        Number of backtest folds (default 8)
    seed : int
        Random seed (default 42)
    output_dir : Path, optional
        Directory to save outputs

    Returns
    -------
    dict
        Dictionary mapping model names to their results
    """
    if models is None:
        models = ["heuristic", "sarima", "gbm"]

    logger.info(f"Comparing {len(models)} models: {models}")

    all_results = {}

    for model_name in models:
        try:
            results = run_benchmark(
                df=df,
                model=model_name,
                horizon=horizon,
                folds=folds,
                seed=seed,
                output_dir=output_dir,
                generate_plots=True,
            )
            all_results[model_name] = results

            logger.info(
                f"{model_name}: MAE={results['metrics']['MAE']:.3f} ± "
                f"{results['metrics']['MAE_std']:.3f}"
            )

        except Exception as e:
            logger.error(f"Failed to run {model_name}: {e}")
            all_results[model_name] = {"error": str(e)}

    return all_results


def print_comparison(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Print comparison table of model results.

    Parameters
    ----------
    results : dict
        Dictionary mapping model names to their results

    Returns
    -------
    pd.DataFrame
        Comparison table
    """
    comparison_data = []

    for model_name, result in results.items():
        if "error" in result:
            continue

        comparison_data.append({
            "Model": model_name,
            "MAE": result["metrics"]["MAE"],
            "MAE_std": result["metrics"]["MAE_std"],
            "MAPE": result["metrics"].get("MAPE"),
            "MAPE_std": result["metrics"].get("MAPE_std"),
        })

    df = pd.DataFrame(comparison_data)
    df = df.sort_values("MAE")

    print("\nModel Comparison:")
    print("=" * 70)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"))
    print("=" * 70)

    return df


def _generate_plots(predictions_df, plots_dir, n_folds):
    """Generate prediction plots."""
    # Plot each fold
    for fold in range(1, n_folds + 1):
        fold_data = predictions_df[predictions_df["fold"] == fold]

        plt.figure(figsize=(10, 6))
        plt.plot(fold_data["t"], fold_data["y_true"], "o-", label="True", alpha=0.7)
        plt.plot(fold_data["t"], fold_data["y_pred"], "s-", label="Predicted", alpha=0.7)
        plt.xlabel("Time Step")
        plt.ylabel("Demand")
        plt.title(f"Fold {fold}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        fold_plot_path = plots_dir / f"fold_{fold}.png"
        plt.savefig(fold_plot_path, dpi=100, bbox_inches="tight")
        plt.close()

    # Aggregate plot
    plt.figure(figsize=(14, 8))

    for fold in range(1, n_folds + 1):
        fold_data = predictions_df[predictions_df["fold"] == fold]
        offset = (fold - 1) * 7  # Assuming horizon=7

        plt.plot(
            fold_data["t"] + offset,
            fold_data["y_true"],
            "o",
            color="tab:blue",
            alpha=0.5,
            label="True" if fold == 1 else "",
        )
        plt.plot(
            fold_data["t"] + offset,
            fold_data["y_pred"],
            "s",
            color="tab:orange",
            alpha=0.5,
            label="Predicted" if fold == 1 else "",
        )

    plt.xlabel("Time Step (across folds)")
    plt.ylabel("Demand")
    plt.title("All Folds")
    plt.legend()
    plt.grid(True, alpha=0.3)

    aggregate_plot_path = plots_dir / "aggregate.png"
    plt.savefig(aggregate_plot_path, dpi=100, bbox_inches="tight")
    plt.close()
