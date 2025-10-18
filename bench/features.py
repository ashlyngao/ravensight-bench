"""Feature engineering for time series models."""

import numpy as np
import pandas as pd
from typing import List
import logging

logger = logging.getLogger(__name__)


def create_lag_features(df: pd.DataFrame, lags: List[int], target_col: str = "demand") -> pd.DataFrame:
    """
    Create lagged features from target column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    lags : list of int
        List of lag periods to create
    target_col : str
        Name of target column to lag

    Returns
    -------
    pd.DataFrame
        DataFrame with added lag columns
    """
    df = df.copy()

    for lag in lags:
        df[f"lag{lag}"] = df[target_col].shift(lag)

    return df


def create_rolling_features(
    df: pd.DataFrame,
    windows: List[int],
    target_col: str = "demand",
    agg_funcs: List[str] = None
) -> pd.DataFrame:
    """
    Create rolling window features.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    windows : list of int
        List of window sizes
    target_col : str
        Name of target column
    agg_funcs : list of str, optional
        Aggregation functions to apply (default: ['mean'])

    Returns
    -------
    pd.DataFrame
        DataFrame with added rolling features
    """
    df = df.copy()

    if agg_funcs is None:
        agg_funcs = ["mean"]

    for window in windows:
        for func in agg_funcs:
            if func == "mean":
                df[f"ma{window}"] = df[target_col].rolling(window=window, min_periods=1).mean()
            elif func == "std":
                df[f"std{window}"] = df[target_col].rolling(window=window, min_periods=1).std()
            elif func == "min":
                df[f"min{window}"] = df[target_col].rolling(window=window, min_periods=1).min()
            elif func == "max":
                df[f"max{window}"] = df[target_col].rolling(window=window, min_periods=1).max()

    return df


def create_weekday_features(df: pd.DataFrame, one_hot: bool = False) -> pd.DataFrame:
    """
    Create weekday features.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (must have 'weekday' column or 'date' to derive it)
    one_hot : bool
        If True, create one-hot encoded weekday features

    Returns
    -------
    pd.DataFrame
        DataFrame with weekday features
    """
    df = df.copy()

    # Ensure weekday column exists
    if "weekday" not in df.columns and "date" in df.columns:
        df["weekday"] = pd.to_datetime(df["date"]).dt.weekday

    if one_hot:
        # Create one-hot encoding for weekdays
        weekday_dummies = pd.get_dummies(df["weekday"], prefix="weekday", dtype=int)
        df = pd.concat([df, weekday_dummies], axis=1)

    return df


def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create calendar-based features.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with 'date' column

    Returns
    -------
    pd.DataFrame
        DataFrame with calendar features
    """
    df = df.copy()

    if "date" in df.columns:
        date_col = pd.to_datetime(df["date"])
        df["day_of_month"] = date_col.dt.day
        df["month"] = date_col.dt.month
        df["quarter"] = date_col.dt.quarter
        df["day_of_year"] = date_col.dt.dayofyear

    return df


def prepare_features_for_gbm(
    df: pd.DataFrame,
    lag_periods: List[int] = None,
    ma_windows: List[int] = None,
    include_weekday: bool = True,
    include_holiday: bool = True,
) -> pd.DataFrame:
    """
    Prepare feature set for gradient boosting model.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    lag_periods : list of int, optional
        Lag periods to create (default: [7])
    ma_windows : list of int, optional
        Moving average windows (default: [7])
    include_weekday : bool
        Include one-hot encoded weekday features
    include_holiday : bool
        Include holiday indicator if available

    Returns
    -------
    pd.DataFrame
        DataFrame with prepared features
    """
    if lag_periods is None:
        lag_periods = [7]
    if ma_windows is None:
        ma_windows = [7]

    df_feat = df.copy()

    # Create lag features
    df_feat = create_lag_features(df_feat, lags=lag_periods, target_col="demand")

    # Create moving average features
    df_feat = create_rolling_features(df_feat, windows=ma_windows, target_col="demand")

    # Create weekday features
    if include_weekday:
        df_feat = create_weekday_features(df_feat, one_hot=True)

    # Holiday feature already exists if present
    if not include_holiday and "is_holiday" in df_feat.columns:
        df_feat = df_feat.drop(columns=["is_holiday"])

    logger.info(f"Prepared features: {df_feat.shape[1]} columns")

    return df_feat


def get_feature_columns(
    lag_periods: List[int] = None,
    ma_windows: List[int] = None,
    include_weekday: bool = True,
    include_holiday: bool = True,
) -> List[str]:
    """
    Get list of feature column names for GBM.

    Parameters
    ----------
    lag_periods : list of int, optional
        Lag periods to create (default: [7])
    ma_windows : list of int, optional
        Moving average windows (default: [7])
    include_weekday : bool
        Include one-hot encoded weekday features
    include_holiday : bool
        Include holiday indicator

    Returns
    -------
    list of str
        List of feature column names
    """
    if lag_periods is None:
        lag_periods = [7]
    if ma_windows is None:
        ma_windows = [7]

    features = []

    # Lag features
    for lag in lag_periods:
        features.append(f"lag{lag}")

    # Moving average features
    for window in ma_windows:
        features.append(f"ma{window}")

    # Weekday one-hot features
    if include_weekday:
        for i in range(7):
            features.append(f"weekday_{i}")

    # Holiday feature
    if include_holiday:
        features.append("is_holiday")

    return features
