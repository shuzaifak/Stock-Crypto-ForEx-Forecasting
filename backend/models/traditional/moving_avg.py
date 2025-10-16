"""
Moving Average Models
Simple Moving Average (SMA) and Exponential Moving Average (EMA)
"""
import numpy as np
import pandas as pd
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class MovingAverageForecaster:
    """Moving Average forecasting model"""

    def __init__(
        self,
        window: int = 20,
        method: str = 'ema'
    ):
        """
        Initialize Moving Average model

        Args:
            window: Window size for moving average
            method: 'sma' for Simple MA or 'ema' for Exponential MA
        """
        self.window = window
        self.method = method
        self.historical_data = None
        self.ma_values = None
        self.name = f'{method}_ma'

    def train(self, train_data: np.ndarray):
        """
        Train Moving Average model

        Args:
            train_data: Training time series data
        """
        try:
            logger.info(f"Training {self.method.upper()} model with window={self.window}")

            self.historical_data = train_data.copy()

            if self.method == 'sma':
                # Simple Moving Average
                self.ma_values = self._calculate_sma(train_data)
            elif self.method == 'ema':
                # Exponential Moving Average
                self.ma_values = self._calculate_ema(train_data)
            else:
                raise ValueError(f"Unknown method: {self.method}")

            logger.info(f"{self.method.upper()} model trained successfully")

        except Exception as e:
            logger.error(f"Error training Moving Average model: {e}")
            raise

    def _calculate_sma(self, data: np.ndarray) -> np.ndarray:
        """
        Calculate Simple Moving Average

        Args:
            data: Input data

        Returns:
            SMA values
        """
        df = pd.Series(data)
        return df.rolling(window=self.window).mean().values

    def _calculate_ema(self, data: np.ndarray) -> np.ndarray:
        """
        Calculate Exponential Moving Average

        Args:
            data: Input data

        Returns:
            EMA values
        """
        df = pd.Series(data)
        return df.ewm(span=self.window, adjust=False).mean().values

    def predict(self, steps: int) -> np.ndarray:
        """
        Generate forecasts

        Args:
            steps: Number of steps to forecast

        Returns:
            Array of predictions
        """
        if self.historical_data is None:
            raise ValueError("Model must be trained before prediction")

        try:
            # For moving averages, we use the last MA value for all future predictions
            # This is a naive approach but common for simple MA models
            last_ma = self.ma_values[-1]

            # Alternative: Use iterative forecasting where each prediction
            # is added to history and new MA is calculated
            predictions = []
            extended_data = list(self.historical_data)

            for _ in range(steps):
                if self.method == 'sma':
                    # Use last 'window' values
                    recent_values = extended_data[-self.window:]
                    pred = np.mean(recent_values)
                elif self.method == 'ema':
                    # Use EMA formula: EMA_t = α * X_t + (1 - α) * EMA_{t-1}
                    alpha = 2 / (self.window + 1)
                    pred = alpha * extended_data[-1] + (1 - alpha) * last_ma
                    last_ma = pred
                else:
                    pred = last_ma

                predictions.append(pred)
                extended_data.append(pred)

            return np.array(predictions)

        except Exception as e:
            logger.error(f"Error generating MA predictions: {e}")
            raise

    def predict_with_intervals(
        self,
        steps: int,
        alpha: float = 0.05
    ) -> tuple:
        """
        Generate forecasts with simple confidence intervals

        Args:
            steps: Number of steps to forecast
            alpha: Significance level

        Returns:
            Tuple of (predictions, lower_bounds, upper_bounds)
        """
        predictions = self.predict(steps)

        # Calculate standard deviation of residuals for confidence intervals
        if len(self.historical_data) > self.window:
            residuals = self.historical_data[self.window:] - self.ma_values[self.window:]
            std_dev = np.std(residuals)

            # Simple confidence interval (±2 std for ~95% confidence)
            z_score = 1.96 if alpha == 0.05 else 2.576  # 95% or 99%
            margin = z_score * std_dev

            lower_bounds = predictions - margin
            upper_bounds = predictions + margin
        else:
            # If not enough data, use ±5% as rough estimate
            lower_bounds = predictions * 0.95
            upper_bounds = predictions * 1.05

        return predictions, lower_bounds, upper_bounds

    def get_ma_values(self) -> np.ndarray:
        """Get calculated moving average values"""
        return self.ma_values

    def save(self, filepath: str):
        """
        Save model parameters to file

        Args:
            filepath: Path to save model
        """
        try:
            import pickle
            model_data = {
                'window': self.window,
                'method': self.method,
                'historical_data': self.historical_data,
                'ma_values': self.ma_values
            }
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            logger.info(f"Moving Average model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving Moving Average model: {e}")
            raise

    def load(self, filepath: str):
        """
        Load model from file

        Args:
            filepath: Path to load model from
        """
        try:
            import pickle
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)

            self.window = model_data['window']
            self.method = model_data['method']
            self.historical_data = model_data['historical_data']
            self.ma_values = model_data['ma_values']

            logger.info(f"Moving Average model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading Moving Average model: {e}")
            raise


class DoubleMovingAverageForecaster:
    """
    Double Moving Average for trend detection
    Uses both short-term and long-term moving averages
    """

    def __init__(
        self,
        short_window: int = 10,
        long_window: int = 50,
        method: str = 'ema'
    ):
        """
        Initialize Double Moving Average model

        Args:
            short_window: Window for short-term MA
            long_window: Window for long-term MA
            method: 'sma' or 'ema'
        """
        self.short_ma = MovingAverageForecaster(window=short_window, method=method)
        self.long_ma = MovingAverageForecaster(window=long_window, method=method)
        self.name = f'double_{method}_ma'

    def train(self, train_data: np.ndarray):
        """Train both moving averages"""
        self.short_ma.train(train_data)
        self.long_ma.train(train_data)

    def predict(self, steps: int) -> np.ndarray:
        """
        Generate forecasts using signal from MA crossover

        Args:
            steps: Number of steps to forecast

        Returns:
            Array of predictions
        """
        # Get predictions from both MAs
        short_pred = self.short_ma.predict(steps)
        long_pred = self.long_ma.predict(steps)

        # Weight predictions (more weight to short-term for recent predictions)
        weights = np.linspace(0.7, 0.5, steps)  # Decrease short-term weight over time
        predictions = weights * short_pred + (1 - weights) * long_pred

        return predictions

    def get_signal(self) -> str:
        """
        Get trading signal based on MA crossover

        Returns:
            'bullish', 'bearish', or 'neutral'
        """
        short_values = self.short_ma.get_ma_values()
        long_values = self.long_ma.get_ma_values()

        if len(short_values) < 2 or len(long_values) < 2:
            return 'neutral'

        # Check for crossover
        if short_values[-1] > long_values[-1] and short_values[-2] <= long_values[-2]:
            return 'bullish'  # Golden cross
        elif short_values[-1] < long_values[-1] and short_values[-2] >= long_values[-2]:
            return 'bearish'  # Death cross
        else:
            return 'neutral'
