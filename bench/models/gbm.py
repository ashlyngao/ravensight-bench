"""Gradient Boosting model for demand forecasting."""

import numpy as np
import pandas as pd
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    from sklearn.ensemble import GradientBoostingRegressor


class GBMModel:
    """
    Gradient Boosting Machine model for demand forecasting.

    Uses XGBoost if available, otherwise falls back to sklearn's GradientBoostingRegressor.
    Features: lag7, ma7, weekday (one-hot), is_holiday

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds (default: 100)
    max_depth : int
        Maximum tree depth (default: 3)
    learning_rate : float
        Learning rate (default: 0.1)
    random_state : int
        Random seed (default: 42)
    use_xgboost : bool
        Whether to use XGBoost (default: True if available)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        random_state: int = 42,
        use_xgboost: bool = True,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.use_xgboost = use_xgboost and HAS_XGBOOST

        self.model = None
        self.feature_columns = None
        self.fitted = False

        # For iterative prediction
        self.last_train_data = None

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for GBM."""
        from bench.features import prepare_features_for_gbm

        df_feat = prepare_features_for_gbm(
            df,
            lag_periods=[7],
            ma_windows=[7],
            include_weekday=True,
            include_holiday=True,
        )

        return df_feat

    def _get_feature_columns(self) -> List[str]:
        """Get list of feature columns used for training."""
        features = ["lag7", "ma7"]

        # Weekday one-hot
        for i in range(7):
            features.append(f"weekday_{i}")

        # Holiday
        if "is_holiday" in self.last_train_data.columns:
            features.append("is_holiday")

        return features

    def fit(self, train_data: pd.DataFrame) -> "GBMModel":
        """
        Fit the GBM model.

        Parameters
        ----------
        train_data : pd.DataFrame
            Training data with demand and feature columns

        Returns
        -------
        self
        """
        # Store for iterative prediction
        self.last_train_data = train_data.copy()

        # Prepare features
        df_feat = self._prepare_features(train_data)

        # Get feature columns
        self.feature_columns = self._get_feature_columns()

        # Check for missing features
        missing_cols = [col for col in self.feature_columns if col not in df_feat.columns]
        if missing_cols:
            raise ValueError(f"Missing feature columns: {missing_cols}")

        # Remove rows with NaN in features (from lagging)
        df_feat = df_feat.dropna(subset=self.feature_columns)

        if len(df_feat) == 0:
            raise ValueError("No valid training samples after feature preparation")

        X_train = df_feat[self.feature_columns].values
        y_train = df_feat["demand"].values

        # Initialize model
        if self.use_xgboost:
            self.model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                objective="reg:squarederror",
                verbosity=0,
            )
            logger.debug("Using XGBoost")
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )
            logger.debug("Using sklearn GradientBoostingRegressor")

        # Fit model
        self.model.fit(X_train, y_train)
        self.fitted = True

        logger.debug(f"Fitted GBM model with {len(X_train)} training samples")

        return self

    def predict(self, horizon: int, test_data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate predictions using iterative forecasting.

        Parameters
        ----------
        horizon : int
            Number of steps to forecast
        test_data : pd.DataFrame, optional
            Test data with weekday and is_holiday (used for future dates)

        Returns
        -------
        np.ndarray
            Array of predictions
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")

        # Start with historical data
        history = self.last_train_data.copy()

        predictions = []

        for h in range(horizon):
            # Prepare features for current prediction
            df_feat = self._prepare_features(history)

            # Get the latest features (last row)
            if len(df_feat) == 0 or df_feat[self.feature_columns].isna().any(axis=1).iloc[-1]:
                # Fallback if features are not available
                logger.warning(f"Features not available at step {h}, using last known demand")
                pred = history["demand"].iloc[-1]
            else:
                X_current = df_feat[self.feature_columns].iloc[-1:].values
                pred = self.model.predict(X_current)[0]

            # Ensure non-negative
            pred = max(pred, 0.0)
            predictions.append(pred)

            # Create next time step row
            if test_data is not None and h < len(test_data):
                next_row = test_data.iloc[h:h+1].copy()
                next_row["demand"] = pred
            else:
                # If no test data, extrapolate
                last_date = history["date"].iloc[-1]
                next_date = last_date + pd.Timedelta(days=1)
                next_weekday = (history["weekday"].iloc[-1] + 1) % 7

                next_row = pd.DataFrame({
                    "date": [next_date],
                    "demand": [pred],
                    "weekday": [next_weekday],
                    "is_holiday": [0],
                })

            # Append to history for next iteration
            history = pd.concat([history, next_row], ignore_index=True)

        return np.array(predictions)

    def get_params(self) -> dict:
        """Get model parameters."""
        params = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "use_xgboost": self.use_xgboost,
            "feature_columns": self.feature_columns,
        }

        if self.model is not None and hasattr(self.model, "feature_importances_"):
            importance_dict = dict(zip(
                self.feature_columns,
                [float(x) for x in self.model.feature_importances_]
            ))
            params["feature_importances"] = importance_dict

        return params
