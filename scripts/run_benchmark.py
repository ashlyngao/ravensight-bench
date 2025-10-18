#!/usr/bin/env python3
"""
Simple script to run a complete benchmark.

Usage:
    python scripts/run_benchmark.py
"""

import logging
from pathlib import Path

from bench import data, runner

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    """Run complete benchmark workflow."""
    logger.info("=" * 70)
    logger.info("RavenSight-Bench: Forecasting Benchmark")
    logger.info("=" * 70)

    # Configuration
    N_DAYS = 180
    SEED = 42
    FOLDS = 8
    HORIZON = 7
    MODELS = ["heuristic", "sarima", "gbm"]
    OUTPUT_DIR = Path("out")

    # Step 1: Generate data
    logger.info("\nStep 1: Generating synthetic data...")
    df = data.make_produce_demo(n_days=N_DAYS, seed=SEED)
    logger.info(f"Generated {len(df)} observations")

    # Optionally save data
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    data.save_data(df, data_dir, series_name="produce_demo")

    # Step 2: Run benchmarks
    logger.info(f"\nStep 2: Running benchmarks for {len(MODELS)} models...")
    logger.info(f"Models: {MODELS}")
    logger.info(f"Folds: {FOLDS}, Horizon: {HORIZON}")

    results = runner.compare_models(
        df=df,
        models=MODELS,
        horizon=HORIZON,
        folds=FOLDS,
        seed=SEED,
        output_dir=OUTPUT_DIR,
    )

    # Step 3: Print results
    logger.info("\nStep 3: Results summary")
    comparison_df = runner.print_comparison(results)

    # Print best model
    best_model = comparison_df.iloc[0]["Model"]
    best_mae = comparison_df.iloc[0]["MAE"]
    logger.info(f"\nBest model: {best_model} (MAE: {best_mae:.3f})")

    logger.info("\n" + "=" * 70)
    logger.info("Benchmark complete!")
    logger.info(f"Results saved to: {OUTPUT_DIR.absolute()}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
