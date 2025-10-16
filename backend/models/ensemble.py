"""
Ensemble Forecasting Model
Combines predictions from multiple models using weighted averaging
"""
import numpy as np
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class EnsembleForecaster:
    """Ensemble model combining multiple forecasters"""

    def __init__(self, models: List):
        """
        Initialize ensemble model

        Args:
            models: List of trained forecasting models
        """
        self.models = models
        self.weights = None
        self.name = 'ensemble'

    def set_weights(self, weights: List[float]):
        """
        Set model weights manually

        Args:
            weights: List of weights (must sum to 1.0)
        """
        if len(weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")

        if not np.isclose(sum(weights), 1.0):
            raise ValueError("Weights must sum to 1.0")

        self.weights = np.array(weights)
        logger.info(f"Ensemble weights set: {self.weights}")

    def calculate_weights_from_performance(self, performance_metrics: List[float]):
        """
        Calculate weights based on inverse of error metrics
        Better performing models get higher weights

        Args:
            performance_metrics: List of error metrics (e.g., RMSE) for each model
        """
        if len(performance_metrics) != len(self.models):
            raise ValueError("Number of metrics must match number of models")

        # Inverse weights (lower error = higher weight)
        inverse_metrics = 1.0 / (np.array(performance_metrics) + 1e-10)

        # Normalize to sum to 1
        self.weights = inverse_metrics / inverse_metrics.sum()

        logger.info(f"Ensemble weights calculated from performance: {self.weights}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate ensemble predictions

        Args:
            X: Input features

        Returns:
            Weighted average of predictions
        """
        if self.weights is None:
            # Use equal weights if not set
            self.weights = np.ones(len(self.models)) / len(self.models)
            logger.warning("Using equal weights for ensemble")

        predictions = []

        for model in self.models:
            try:
                pred = model.predict(X)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error predicting with {model.name}: {e}")
                # Use zeros for failed predictions
                predictions.append(np.zeros(len(X)))

        # Stack predictions
        predictions = np.stack(predictions, axis=0)

        # Weighted average
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)

        return ensemble_pred

    def predict_recursive(
        self,
        initial_sequence: np.ndarray,
        steps: int
    ) -> np.ndarray:
        """
        Generate multi-step ensemble predictions recursively

        Args:
            initial_sequence: Initial sequence
            steps: Number of steps to forecast

        Returns:
            Weighted average of recursive predictions
        """
        if self.weights is None:
            self.weights = np.ones(len(self.models)) / len(self.models)

        predictions = []

        for model in self.models:
            try:
                if hasattr(model, 'predict_recursive'):
                    pred = model.predict_recursive(initial_sequence, steps)
                else:
                    # Fallback for models without recursive prediction
                    pred = model.predict(steps)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error predicting with {model.name}: {e}")
                predictions.append(np.zeros(steps))

        predictions = np.stack(predictions, axis=0)
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)

        return ensemble_pred

    def predict_with_intervals(
        self,
        X: np.ndarray,
        alpha: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions with confidence intervals using ensemble variance

        Args:
            X: Input features
            alpha: Significance level

        Returns:
            Tuple of (predictions, lower_bounds, upper_bounds)
        """
        predictions_list = []

        for model in self.models:
            try:
                pred = model.predict(X)
                predictions_list.append(pred)
            except:
                continue

        predictions_array = np.stack(predictions_list, axis=0)

        # Weighted mean
        if self.weights is None:
            weights = np.ones(len(predictions_list)) / len(predictions_list)
        else:
            weights = self.weights[:len(predictions_list)]
            weights = weights / weights.sum()

        ensemble_pred = np.average(predictions_array, axis=0, weights=weights)

        # Calculate ensemble standard deviation
        ensemble_std = np.sqrt(
            np.average(
                (predictions_array - ensemble_pred) ** 2,
                axis=0,
                weights=weights
            )
        )

        # Confidence intervals
        z_score = 1.96 if alpha == 0.05 else 2.576
        lower_bounds = ensemble_pred - z_score * ensemble_std
        upper_bounds = ensemble_pred + z_score * ensemble_std

        return ensemble_pred, lower_bounds, upper_bounds

    def get_model_contributions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Get individual model predictions and their contributions

        Args:
            X: Input features

        Returns:
            Dictionary of model predictions
        """
        contributions = {}

        for i, model in enumerate(self.models):
            try:
                pred = model.predict(X)
                weight = self.weights[i] if self.weights is not None else 1.0 / len(self.models)
                contributions[model.name] = {
                    'prediction': pred,
                    'weight': weight,
                    'contribution': pred * weight
                }
            except Exception as e:
                logger.error(f"Error getting contribution from {model.name}: {e}")

        return contributions

    def get_weights(self) -> Dict[str, float]:
        """Get current model weights"""
        if self.weights is None:
            return {model.name: 1.0 / len(self.models) for model in self.models}

        return {model.name: float(weight) for model, weight in zip(self.models, self.weights)}
