"""Data generation and loading for benchmarking."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def make_produce_demo(
    n_days: int = 180,
    seed: int = 42,
    trend: float = 0.02,
    weekly_pattern: Optional[list] = None,
    noise_level: float = 0.15,
) -> pd.DataFrame:
    """
    Generate a synthetic produce demand time series with weekly seasonality.

    Parameters
    ----------
    n_days : int
        Number of days to generate (default 180, ~6 months)
    seed : int
        Random seed for reproducibility
    trend : float
        Daily trend coefficient (default 0.02)
    weekly_pattern : list, optional
        Weekly multipliers for each day [Mon, Tue, ..., Sun]
        If None, uses default pattern
    noise_level : float
        Gaussian noise standard deviation relative to signal

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, demand, weekday, is_holiday
    """
    np.random.seed(seed)

    # Default weekly pattern: higher demand on weekends
    if weekly_pattern is None:
        weekly_pattern = [0.9, 0.85, 0.9, 0.95, 1.1, 1.3, 1.2]  # Mon-Sun

    # Generate dates
    start_date = pd.Timestamp("2023-01-01")
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # Base demand level
    base_demand = 100.0

    # Trend component
    trend_component = base_demand + trend * np.arange(n_days)

    # Weekly seasonality
    weekdays = dates.weekday.values
    weekly_multipliers = np.array([weekly_pattern[wd] for wd in weekdays])
    seasonal_demand = trend_component * weekly_multipliers

    # Add noise
    noise = np.random.normal(0, noise_level * base_demand, n_days)
    demand = seasonal_demand + noise

    # Ensure non-negative
    demand = np.maximum(demand, 0.1)

    # Generate simple holiday flags (simulate a few holidays)
    # For demo purposes, mark every 30th and 60th day as holidays
    is_holiday = np.zeros(n_days, dtype=bool)
    holiday_indices = list(range(29, n_days, 30))  # Every 30 days
    is_holiday[holiday_indices] = True

    # Create DataFrame
    df = pd.DataFrame({
        "date": dates,
        "demand": demand,
        "weekday": weekdays,
        "is_holiday": is_holiday.astype(int),
    })

    logger.info(f"Generated produce_demo series: {n_days} days, seed={seed}")
    return df


def save_data(df: pd.DataFrame, output_path: Path, series_name: str = "produce_demo") -> None:
    """
    Save time series data to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with time series data
    output_path : Path
        Directory to save the data
    series_name : str
        Name of the series (used in filename)
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    filepath = output_path / f"{series_name}.csv"
    df.to_csv(filepath, index=False)
    logger.info(f"Saved data to {filepath}")


def load_data(data_path: Path, series_name: str = "produce_demo") -> pd.DataFrame:
    """
    Load time series data from CSV.

    Parameters
    ----------
    data_path : Path
        Directory containing the data
    series_name : str
        Name of the series (used in filename)

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame with parsed dates
    """
    filepath = Path(data_path) / f"{series_name}.csv"

    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath, parse_dates=["date"])
    logger.info(f"Loaded data from {filepath}: {len(df)} observations")

    # Validation
    if len(df) < 120:
        logger.warning(f"Series length ({len(df)}) is less than recommended minimum (120)")

    # Check for missing values
    if df["demand"].isna().any():
        logger.warning("Missing values detected in demand column")

    return df


def validate_data(df: pd.DataFrame, min_length: int = 120) -> None:
    """
    Validate time series data meets requirements.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate
    min_length : int
        Minimum required length

    Raises
    ------
    ValueError
        If validation fails
    """
    required_cols = ["date", "demand", "weekday"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if len(df) < min_length:
        logger.warning(
            f"Series length ({len(df)}) is below recommended minimum ({min_length})"
        )

    if df["demand"].isna().any():
        n_missing = df["demand"].isna().sum()
        raise ValueError(f"Found {n_missing} missing values in demand column. Please impute or drop.")

    if (df["demand"] < 0).any():
        raise ValueError("Demand values must be non-negative")
