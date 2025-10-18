"""Heuristic baseline model for demand forecasting."""

import numpy as np
import pandas as pd
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class HeuristicModel:
    """
    Heuristic baseline: moving average with weekday adjustment.

    Formula: pred_t = moving_average(last 7) * weekday_factor[weekday(t)]

    Parameters
    ----------
    window : int
        Moving average window size (default 7)
    use_holiday_adjustment : bool
        Whether to apply holiday adjustments (default True)
    holiday_factor : float
        Multiplier for holiday dates (default 1.2)
    """

    def __init__(
        self,
        window: int = 7,
        use_holiday_adjustment: bool = True,
        holiday_factor: float = 1.2,
    ):
        self.window = window
        self.use_holiday_adjustment = use_holiday_adjustment
        self.holiday_factor = holiday_factor

        # Will be computed during fit
        self.weekday_factors = None
        self.last_values = None
        self.fitted = False

    def fit(self, train_data: pd.DataFrame) -> "HeuristicModel":
        """
        Fit the heuristic model.

        Parameters
        ----------
        train_data : pd.DataFrame
            Training data with 'demand' and 'weekday' columns

        Returns
        -------
        self
        """
        demand = train_data["demand"].values
        weekdays = train_data["weekday"].values

        # Calculate weekday factors
        # Factor = (mean demand on weekday) / (overall mean demand)
        overall_mean = np.mean(demand)

        weekday_factors = np.zeros(7)
        for wd in range(7):
            mask = weekdays == wd
            if np.sum(mask) > 0:
                weekday_mean = np.mean(demand[mask])
                weekday_factors[wd] = weekday_mean / overall_mean
            else:
                weekday_factors[wd] = 1.0

        self.weekday_factors = weekday_factors

        # Store last window values for moving average
        self.last_values = demand[-self.window:]

        self.fitted = True

        logger.debug(f"Fitted heuristic model: weekday_factors={self.weekday_factors}")

        return self

    def predict(self, horizon: int, test_data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate predictions.

        Parameters
        ----------
        horizon : int
            Number of steps to forecast
        test_data : pd.DataFrame, optional
            Test data with 'weekday' and optionally 'is_holiday' columns

        Returns
        -------
        np.ndarray
            Array of predictions
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")

        # Calculate base prediction from moving average
        base_pred = np.mean(self.last_values)

        predictions = []

        for h in range(horizon):
            # Get weekday for this forecast step
            if test_data is not None and len(test_data) > h:
                weekday = test_data.iloc[h]["weekday"]
                is_holiday = test_data.iloc[h].get("is_holiday", 0)
            else:
                # If no test data provided, assume sequential weekdays
                weekday = h % 7
                is_holiday = 0

            # Apply weekday factor
            pred = base_pred * self.weekday_factors[weekday]

            # Apply holiday adjustment if enabled
            if self.use_holiday_adjustment and is_holiday:
                pred *= self.holiday_factor

            predictions.append(pred)

        return np.array(predictions)

    def get_params(self) -> dict:
        """Get model parameters."""
        return {
            "window": self.window,
            "use_holiday_adjustment": self.use_holiday_adjustment,
            "holiday_factor": self.holiday_factor,
            "weekday_factors": self.weekday_factors.tolist() if self.weekday_factors is not None else None,
        }
