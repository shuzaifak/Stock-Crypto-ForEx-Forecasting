"""
VAR (Vector AutoRegression) Model
Multivariate time series forecasting
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR as VAR_Model
from statsmodels.tsa.stattools import adfuller
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class VARForecaster:
    """VAR forecasting model for multivariate time series"""

    def __init__(self, maxlags: int = 15):
        """
        Initialize VAR model

        Args:
            maxlags: Maximum number of lags to consider
        """
        self.maxlags = maxlags
        self.model = None
        self.fitted_model = None
        self.optimal_lag = None
        self.column_names = None
        self.name = 'var'

    def _check_stationarity(self, data: pd.DataFrame) -> dict:
        """
        Check stationarity of all variables

        Args:
            data: DataFrame with time series

        Returns:
            Dictionary with stationarity test results
        """
        results = {}
        for col in data.columns:
            try:
                adf_result = adfuller(data[col].values)
                results[col] = {
                    'statistic': adf_result[0],
                    'pvalue': adf_result[1],
                    'stationary': adf_result[1] < 0.05
                }
            except Exception as e:
                logger.warning(f"Stationarity test failed for {col}: {e}")
                results[col] = {'stationary': False}

        return results

    def _difference_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply differencing to make series stationary

        Args:
            data: Input DataFrame

        Returns:
            Differenced DataFrame
        """
        return data.diff().dropna()

    def train(
        self,
        train_data: pd.DataFrame,
        target_col: Optional[str] = None
    ):
        """
        Train VAR model

        Args:
            train_data: Training data (multivariate)
            target_col: Name of target column (for tracking)
        """
        try:
            logger.info(f"Training VAR model with {len(train_data.columns)} variables")

            # Store column names
            self.column_names = list(train_data.columns)
            if target_col and target_col not in self.column_names:
                raise ValueError(f"Target column {target_col} not in data")

            # Check stationarity
            stationarity_results = self._check_stationarity(train_data)
            non_stationary = [col for col, res in stationarity_results.items()
                            if not res.get('stationary', False)]

            if non_stationary:
                logger.warning(f"Non-stationary variables: {non_stationary}")
                logger.info("Applying differencing to make series stationary")
                train_data = self._difference_data(train_data)

            # Fit VAR model
            self.model = VAR_Model(train_data)

            # Select optimal lag order using AIC
            try:
                lag_order_results = self.model.select_order(maxlags=self.maxlags)
                self.optimal_lag = lag_order_results.aic
                logger.info(f"Optimal lag order (AIC): {self.optimal_lag}")
            except:
                self.optimal_lag = min(5, self.maxlags)
                logger.warning(f"Could not determine optimal lag, using {self.optimal_lag}")

            # Fit model with optimal lag
            self.fitted_model = self.model.fit(self.optimal_lag)

            logger.info("VAR model trained successfully")
            logger.info(f"AIC: {self.fitted_model.aic:.2f}")

        except Exception as e:
            logger.error(f"Error training VAR model: {e}")
            raise

    def predict(
        self,
        steps: int,
        target_col_idx: int = 0
    ) -> np.ndarray:
        """
        Generate forecasts for target variable

        Args:
            steps: Number of steps to forecast
            target_col_idx: Index of target column

        Returns:
            Array of predictions for target variable
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before prediction")

        try:
            # Get forecast for all variables
            forecast = self.fitted_model.forecast(
                self.fitted_model.endog[-self.optimal_lag:],
                steps=steps
            )

            # Extract predictions for target variable
            predictions = forecast[:, target_col_idx]

            return predictions

        except Exception as e:
            logger.error(f"Error generating VAR predictions: {e}")
            raise

    def predict_all(self, steps: int) -> pd.DataFrame:
        """
        Generate forecasts for all variables

        Args:
            steps: Number of steps to forecast

        Returns:
            DataFrame with predictions for all variables
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before prediction")

        try:
            forecast = self.fitted_model.forecast(
                self.fitted_model.endog[-self.optimal_lag:],
                steps=steps
            )

            # Create DataFrame with forecasts
            forecast_df = pd.DataFrame(
                forecast,
                columns=self.column_names
            )

            return forecast_df

        except Exception as e:
            logger.error(f"Error generating VAR predictions: {e}")
            raise

    def predict_with_intervals(
        self,
        steps: int,
        target_col_idx: int = 0,
        alpha: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate forecasts with confidence intervals

        Args:
            steps: Number of steps to forecast
            target_col_idx: Index of target column
            alpha: Significance level

        Returns:
            Tuple of (predictions, lower_bounds, upper_bounds)
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before prediction")

        try:
            # Get forecast with intervals
            forecast_result = self.fitted_model.forecast_interval(
                self.fitted_model.endog[-self.optimal_lag:],
                steps=steps,
                alpha=alpha
            )

            # Extract for target variable
            predictions = forecast_result[0][:, target_col_idx]
            lower_bounds = forecast_result[1][:, target_col_idx]
            upper_bounds = forecast_result[2][:, target_col_idx]

            return predictions, lower_bounds, upper_bounds

        except Exception as e:
            logger.error(f"Error generating VAR predictions with intervals: {e}")
            raise

    def get_model_summary(self) -> str:
        """Get model summary"""
        if self.fitted_model is None:
            return "Model not trained"

        return str(self.fitted_model.summary())

    def get_causality_tests(self, target: str, cause: str) -> dict:
        """
        Test Granger causality between variables

        Args:
            target: Target variable name
            cause: Potential cause variable name

        Returns:
            Test results dictionary
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before testing")

        try:
            test_result = self.fitted_model.test_causality(
                caused=target,
                causing=cause,
                kind='f'
            )

            return {
                'test_statistic': test_result.test_statistic,
                'pvalue': test_result.pvalue,
                'conclusion': test_result.conclusion,
                'significant': test_result.pvalue < 0.05
            }

        except Exception as e:
            logger.error(f"Error testing causality: {e}")
            return {}

    def save(self, filepath: str):
        """
        Save model to file

        Args:
            filepath: Path to save model
        """
        if self.fitted_model is None:
            raise ValueError("Model must be trained before saving")

        try:
            import pickle
            model_data = {
                'fitted_model': self.fitted_model,
                'optimal_lag': self.optimal_lag,
                'column_names': self.column_names,
                'maxlags': self.maxlags
            }
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)

            logger.info(f"VAR model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving VAR model: {e}")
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

            self.fitted_model = model_data['fitted_model']
            self.optimal_lag = model_data['optimal_lag']
            self.column_names = model_data['column_names']
            self.maxlags = model_data['maxlags']

            logger.info(f"VAR model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading VAR model: {e}")
            raise
