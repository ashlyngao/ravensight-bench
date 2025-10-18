"""Backtesting framework for time series models."""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


def create_expanding_window_splits(
    df: pd.DataFrame,
    n_folds: int,
    horizon: int = 7,
    min_train_size: int = 60,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create expanding-window train/test splits for backtesting.

    Parameters
    ----------
    df : pd.DataFrame
        Input time series DataFrame
    n_folds : int
        Number of backtest folds (must be >= 3)
    horizon : int
        Forecast horizon in days (currently must be 7)
    min_train_size : int
        Minimum training set size
    seed : int
        Random seed for reproducibility (for deterministic fold creation)

    Returns
    -------
    list of tuple
        List of (train_indices, test_indices) tuples

    Raises
    ------
    ValueError
        If validation constraints are violated
    """
    # Validation
    if horizon != 7:
        raise ValueError(f"Horizon must be 7 in v0.1, got {horizon}")

    if n_folds < 3:
        raise ValueError(f"Number of folds must be >= 3, got {n_folds}")

    n_obs = len(df)

    # Check if we have enough data
    min_required = min_train_size + horizon * n_folds
    if n_obs < min_required:
        raise ValueError(
            f"Insufficient data: need at least {min_required} observations "
            f"for {n_folds} folds with horizon {horizon}, got {n_obs}"
        )

    # Calculate split points
    # Reserve last n_folds * horizon observations for testing
    test_size = horizon * n_folds
    available_for_train = n_obs - test_size

    # Ensure minimum train size
    if available_for_train < min_train_size:
        raise ValueError(
            f"Cannot maintain min_train_size={min_train_size} with {n_folds} folds. "
            f"Need more data or fewer folds."
        )

    splits = []
    for fold in range(n_folds):
        # Expanding window: each fold adds more training data
        train_end = available_for_train + fold * horizon
        test_start = train_end
        test_end = test_start + horizon

        train_indices = np.arange(0, train_end)
        test_indices = np.arange(test_start, test_end)

        splits.append((train_indices, test_indices))

    logger.info(
        f"Created {n_folds} expanding-window splits: "
        f"train sizes {available_for_train} to {available_for_train + (n_folds-1)*horizon}, "
        f"test size {horizon}"
    )

    return splits


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.

    Parameters
    ----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns
    -------
    float
        MAE value
    """
    return np.mean(np.abs(y_true - y_pred))


def calculate_mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 0.1
) -> Tuple[float, int]:
    """
    Calculate Mean Absolute Percentage Error with zero-guard.

    Parameters
    ----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    epsilon : float
        Minimum absolute value threshold; values below this are excluded

    Returns
    -------
    tuple of (float, int)
        (MAPE value, number of values used in calculation)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Filter out near-zero targets
    mask = np.abs(y_true) >= epsilon
    n_valid = np.sum(mask)

    if n_valid == 0:
        logger.warning("No valid targets for MAPE calculation (all below epsilon)")
        return np.nan, 0

    y_true_filtered = y_true[mask]
    y_pred_filtered = y_pred[mask]

    mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered))

    return mape, n_valid


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 0.1
) -> Dict[str, float]:
    """
    Calculate all evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    epsilon : float
        Minimum absolute value threshold for MAPE

    Returns
    -------
    dict
        Dictionary with metrics: MAE, MAPE, MAPE_n (number of valid observations)
    """
    mae = calculate_mae(y_true, y_pred)
    mape, mape_n = calculate_mape(y_true, y_pred, epsilon=epsilon)

    return {
        "MAE": float(mae),
        "MAPE": float(mape) if not np.isnan(mape) else None,
        "MAPE_n": int(mape_n),
    }


def aggregate_fold_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Aggregate metrics across folds.

    Parameters
    ----------
    fold_metrics : list of dict
        List of metric dictionaries, one per fold

    Returns
    -------
    dict
        Aggregated metrics (mean across folds)
    """
    # Calculate mean of each metric
    mae_values = [m["MAE"] for m in fold_metrics]
    mape_values = [m["MAPE"] for m in fold_metrics if m["MAPE"] is not None]

    aggregated = {
        "MAE": float(np.mean(mae_values)),
        "MAE_std": float(np.std(mae_values)),
    }

    if len(mape_values) > 0:
        aggregated["MAPE"] = float(np.mean(mape_values))
        aggregated["MAPE_std"] = float(np.std(mape_values))
    else:
        aggregated["MAPE"] = None
        aggregated["MAPE_std"] = None

    return aggregated


def format_predictions_dataframe(
    predictions: List[Tuple[int, np.ndarray, np.ndarray]],
    dates: pd.Series = None,
) -> pd.DataFrame:
    """
    Format predictions into a standardized DataFrame.

    Parameters
    ----------
    predictions : list of tuple
        List of (fold_id, y_true, y_pred) tuples
    dates : pd.Series, optional
        Date series corresponding to predictions

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: fold, t, y_true, y_pred, (date if provided)
    """
    records = []

    for fold_id, y_true, y_pred in predictions:
        for t, (yt, yp) in enumerate(zip(y_true, y_pred)):
            record = {
                "fold": fold_id,
                "t": t,
                "y_true": float(yt),
                "y_pred": float(yp),
            }
            records.append(record)

    df = pd.DataFrame(records)

    # Add dates if provided
    if dates is not None and len(dates) == len(df):
        df["date"] = dates.values

    return df


class BacktestRunner:
    """Backtesting runner for evaluating forecasting models."""

    def __init__(
        self,
        df: pd.DataFrame,
        n_folds: int,
        horizon: int = 7,
        seed: int = 42,
    ):
        """
        Initialize backtest runner.

        Parameters
        ----------
        df : pd.DataFrame
            Input time series data
        n_folds : int
            Number of backtest folds
        horizon : int
            Forecast horizon
        seed : int
            Random seed
        """
        self.df = df
        self.n_folds = n_folds
        self.horizon = horizon
        self.seed = seed

        # Create splits
        self.splits = create_expanding_window_splits(
            df=df,
            n_folds=n_folds,
            horizon=horizon,
            seed=seed,
        )

    def run(self, model) -> Dict[str, Any]:
        """
        Run backtest with a given model.

        Parameters
        ----------
        model : object
            Model with fit() and predict() methods

        Returns
        -------
        dict
            Results dictionary with metrics and predictions
        """
        fold_metrics = []
        predictions = []

        for fold_id, (train_idx, test_idx) in enumerate(self.splits, start=1):
            # Get train/test data
            train_data = self.df.iloc[train_idx]
            test_data = self.df.iloc[test_idx]

            y_train = train_data["demand"].values
            y_test = test_data["demand"].values

            # Fit model
            model.fit(train_data)

            # Predict
            y_pred = model.predict(self.horizon, test_data)

            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred)
            metrics["fold"] = fold_id
            fold_metrics.append(metrics)

            # Store predictions
            predictions.append((fold_id, y_test, y_pred))

            mape_str = f"{metrics['MAPE']:.3f}" if metrics['MAPE'] is not None else "N/A"
            logger.info(
                f"Fold {fold_id}/{self.n_folds}: MAE={metrics['MAE']:.3f}, "
                f"MAPE={mape_str}"
            )

        # Aggregate metrics
        aggregated_metrics = aggregate_fold_metrics(fold_metrics)

        # Format predictions
        pred_df = format_predictions_dataframe(predictions)

        results = {
            "metrics": aggregated_metrics,
            "by_fold": fold_metrics,
            "predictions": pred_df,
        }

        return results
