"""
ARIMA (AutoRegressive Integrated Moving Average) Model
Traditional time series forecasting model
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA as ARIMA_Model
from statsmodels.tsa.stattools import adfuller
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class ARIMAForecaster:
    """ARIMA forecasting model"""

    def __init__(self, order: Tuple[int, int, int] = (5, 1, 0)):
        """
        Initialize ARIMA model

        Args:
            order: (p, d, q) order for ARIMA
                   p: AR order
                   d: Differencing order
                   q: MA order
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.name = 'arima'

    def _check_stationarity(self, data: np.ndarray) -> bool:
        """
        Check if time series is stationary using Augmented Dickey-Fuller test

        Args:
            data: Time series data

        Returns:
            True if stationary, False otherwise
        """
        try:
            result = adfuller(data)
            p_value = result[1]
            # If p-value < 0.05, series is stationary
            return p_value < 0.05
        except Exception as e:
            logger.warning(f"Stationarity test failed: {e}")
            return False

    def _find_optimal_order(self, data: np.ndarray) -> Tuple[int, int, int]:
        """
        Find optimal ARIMA order using AIC criterion

        Args:
            data: Time series data

        Returns:
            Optimal (p, d, q) order
        """
        best_aic = np.inf
        best_order = self.order

        # Test different combinations
        p_range = range(0, 6)
        d_range = range(0, 3)
        q_range = range(0, 6)

        for p in p_range:
            for d in d_range:
                for q in q_range:
                    try:
                        model = ARIMA_Model(data, order=(p, d, q))
                        fitted = model.fit()
                        aic = fitted.aic

                        if aic < best_aic:
                            best_aic = aic
                            best_order = (p, d, q)
                    except:
                        continue

        logger.info(f"Optimal ARIMA order: {best_order} with AIC: {best_aic:.2f}")
        return best_order

    def train(
        self,
        train_data: np.ndarray,
        optimize_order: bool = False
    ):
        """
        Train ARIMA model

        Args:
            train_data: Training time series data
            optimize_order: Whether to optimize ARIMA order
        """
        try:
            logger.info(f"Training ARIMA model with order {self.order}")

            # Check stationarity
            is_stationary = self._check_stationarity(train_data)
            logger.info(f"Time series stationary: {is_stationary}")

            # Optimize order if requested
            if optimize_order:
                self.order = self._find_optimal_order(train_data)

            # Fit model
            self.model = ARIMA_Model(train_data, order=self.order)
            self.fitted_model = self.model.fit()

            logger.info(f"ARIMA model trained successfully")
            logger.info(f"AIC: {self.fitted_model.aic:.2f}")

        except Exception as e:
            logger.error(f"Error training ARIMA model: {e}")
            raise

    def predict(self, steps: int) -> np.ndarray:
        """
        Generate forecasts

        Args:
            steps: Number of steps to forecast

        Returns:
            Array of predictions
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before prediction")

        try:
            forecast = self.fitted_model.forecast(steps=steps)
            return np.array(forecast)

        except Exception as e:
            logger.error(f"Error generating ARIMA predictions: {e}")
            raise

    def predict_with_intervals(
        self,
        steps: int,
        alpha: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate forecasts with confidence intervals

        Args:
            steps: Number of steps to forecast
            alpha: Significance level for confidence intervals

        Returns:
            Tuple of (predictions, lower_bounds, upper_bounds)
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before prediction")

        try:
            forecast_result = self.fitted_model.get_forecast(steps=steps)
            predictions = forecast_result.predicted_mean.values
            conf_int = forecast_result.conf_int(alpha=alpha)

            lower_bounds = conf_int.iloc[:, 0].values
            upper_bounds = conf_int.iloc[:, 1].values

            return predictions, lower_bounds, upper_bounds

        except Exception as e:
            logger.error(f"Error generating ARIMA predictions with intervals: {e}")
            raise

    def get_model_summary(self) -> str:
        """Get model summary"""
        if self.fitted_model is None:
            return "Model not trained"

        return str(self.fitted_model.summary())

    def save(self, filepath: str):
        """
        Save model to file

        Args:
            filepath: Path to save model
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before saving")

        try:
            self.fitted_model.save(filepath)
            logger.info(f"ARIMA model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving ARIMA model: {e}")
            raise

    def load(self, filepath: str):
        """
        Load model from file

        Args:
            filepath: Path to load model from
        """
        try:
            from statsmodels.tsa.arima.model import ARIMAResults
            self.fitted_model = ARIMAResults.load(filepath)
            logger.info(f"ARIMA model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading ARIMA model: {e}")
            raise
