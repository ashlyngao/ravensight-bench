"""SARIMA model for demand forecasting."""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from typing import Optional, Tuple
import warnings
import logging

logger = logging.getLogger(__name__)


class SARIMAModel:
    """
    SARIMA (Seasonal AutoRegressive Integrated Moving Average) model.

    Uses statsmodels SARIMAX implementation with weekly seasonality.

    Parameters
    ----------
    order : tuple, optional
        (p, d, q) order for ARIMA component (default: (1, 1, 1))
    seasonal_order : tuple, optional
        (P, D, Q, s) seasonal order (default: (1, 1, 1, 7) for weekly)
    trend : str, optional
        Trend component specification (default: 'c' for constant)
    enforce_stationarity : bool
        Whether to enforce stationarity (default: True)
    enforce_invertibility : bool
        Whether to enforce invertibility (default: True)
    """

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7),
        trend: str = "c",
        enforce_stationarity: bool = True,
        enforce_invertibility: bool = True,
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility

        self.model = None
        self.model_fit = None
        self.fitted = False

    def fit(self, train_data: pd.DataFrame) -> "SARIMAModel":
        """
        Fit the SARIMA model.

        Parameters
        ----------
        train_data : pd.DataFrame
            Training data with 'demand' column

        Returns
        -------
        self
        """
        y = train_data["demand"].values

        # Check for sufficient data
        min_required = self.seasonal_order[3] * 2  # At least 2 seasonal periods
        if len(y) < min_required:
            logger.warning(
                f"Training data length ({len(y)}) is less than recommended "
                f"minimum ({min_required}) for seasonal model"
            )

        try:
            # Suppress convergence warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")

                # Fit SARIMAX model
                self.model = SARIMAX(
                    y,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    trend=self.trend,
                    enforce_stationarity=self.enforce_stationarity,
                    enforce_invertibility=self.enforce_invertibility,
                )

                self.model_fit = self.model.fit(disp=False, maxiter=100)

            self.fitted = True
            logger.debug(f"Fitted SARIMA{self.order}x{self.seasonal_order} model")

        except Exception as e:
            logger.error(f"SARIMA model fitting failed: {e}")
            # Fallback: use simpler model
            logger.warning("Attempting to fit simpler ARIMA model without seasonality")
            try:
                self.model = SARIMAX(
                    y,
                    order=self.order,
                    trend=self.trend,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.model_fit = self.model.fit(disp=False, maxiter=50)
                self.fitted = True
                logger.info("Fitted simpler ARIMA model as fallback")
            except Exception as e2:
                logger.error(f"Fallback ARIMA fitting also failed: {e2}")
                raise RuntimeError(f"Could not fit SARIMA model: {e}")

        return self

    def predict(self, horizon: int, test_data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate predictions.

        Parameters
        ----------
        horizon : int
            Number of steps to forecast
        test_data : pd.DataFrame, optional
            Not used for SARIMA (included for API consistency)

        Returns
        -------
        np.ndarray
            Array of predictions
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")

        try:
            # Generate forecast
            forecast = self.model_fit.forecast(steps=horizon)
            predictions = forecast.values

            # Ensure non-negative predictions
            predictions = np.maximum(predictions, 0.0)

            return predictions

        except Exception as e:
            logger.error(f"SARIMA prediction failed: {e}")
            # Return naive forecast (last value repeated)
            last_value = self.model_fit.fittedvalues[-1]
            return np.full(horizon, max(last_value, 0.0))

    def get_params(self) -> dict:
        """Get model parameters."""
        params = {
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "trend": self.trend,
        }

        if self.model_fit is not None:
            params["aic"] = float(self.model_fit.aic)
            params["bic"] = float(self.model_fit.bic)

        return params


class ETSModel:
    """
    ETS (Error, Trend, Seasonal) model wrapper.

    Note: Full ETS implementation requires statsmodels >= 0.12.
    This is a simplified placeholder that uses exponential smoothing.

    Parameters
    ----------
    seasonal : str
        Seasonal component type: 'add' or 'mul' (default: 'add')
    seasonal_periods : int
        Number of periods in seasonal cycle (default: 7 for weekly)
    """

    def __init__(self, seasonal: str = "add", seasonal_periods: int = 7):
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        self.model_fit = None
        self.fitted = False

    def fit(self, train_data: pd.DataFrame) -> "ETSModel":
        """
        Fit the ETS model.

        Parameters
        ----------
        train_data : pd.DataFrame
            Training data with 'demand' column

        Returns
        -------
        self
        """
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = train_data["demand"].values

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")

                # Fit Holt-Winters exponential smoothing
                model = ExponentialSmoothing(
                    y,
                    seasonal=self.seasonal,
                    seasonal_periods=self.seasonal_periods,
                    trend="add",
                )

                self.model_fit = model.fit(optimized=True)

            self.fitted = True
            logger.debug(f"Fitted ETS model with {self.seasonal} seasonality")

        except Exception as e:
            logger.error(f"ETS model fitting failed: {e}")
            raise RuntimeError(f"Could not fit ETS model: {e}")

        return self

    def predict(self, horizon: int, test_data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate predictions.

        Parameters
        ----------
        horizon : int
            Number of steps to forecast
        test_data : pd.DataFrame, optional
            Not used for ETS (included for API consistency)

        Returns
        -------
        np.ndarray
            Array of predictions
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")

        try:
            forecast = self.model_fit.forecast(steps=horizon)
            predictions = np.array(forecast)

            # Ensure non-negative predictions
            predictions = np.maximum(predictions, 0.0)

            return predictions

        except Exception as e:
            logger.error(f"ETS prediction failed: {e}")
            # Return naive forecast
            last_value = self.model_fit.fittedvalues[-1]
            return np.full(horizon, max(last_value, 0.0))

    def get_params(self) -> dict:
        """Get model parameters."""
        return {
            "seasonal": self.seasonal,
            "seasonal_periods": self.seasonal_periods,
        }
