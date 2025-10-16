"""
Model evaluation service for calculating performance metrics
"""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class EvaluationService:
    """Service for evaluating model performance"""

    @staticmethod
    def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Squared Error"""
        return np.sqrt(mean_squared_error(y_true, y_pred))

    @staticmethod
    def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Error"""
        return mean_absolute_error(y_true, y_pred)

    @staticmethod
    def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error"""
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    @staticmethod
    def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate R-squared score"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    @staticmethod
    def calculate_all_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate all evaluation metrics

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dictionary of metrics
        """
        try:
            metrics = {
                'rmse': EvaluationService.calculate_rmse(y_true, y_pred),
                'mae': EvaluationService.calculate_mae(y_true, y_pred),
                'mape': EvaluationService.calculate_mape(y_true, y_pred),
                'r2': EvaluationService.calculate_r2(y_true, y_pred)
            }

            logger.info(f"Metrics - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, "
                       f"MAPE: {metrics['mape']:.4f}%, R2: {metrics['r2']:.4f}")

            return metrics

        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {
                'rmse': 0.0,
                'mae': 0.0,
                'mape': 0.0,
                'r2': 0.0
            }

    @staticmethod
    def split_train_test(
        data: np.ndarray,
        train_ratio: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split data into train and test sets

        Args:
            data: Input data
            train_ratio: Ratio of training data

        Returns:
            Tuple of (train_data, test_data)
        """
        split_idx = int(len(data) * train_ratio)
        return data[:split_idx], data[split_idx:]
