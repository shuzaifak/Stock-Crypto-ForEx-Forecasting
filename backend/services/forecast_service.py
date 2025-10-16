"""
Forecasting service that orchestrates data preparation, model training, and prediction
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple
import os

from models.traditional import ARIMAForecaster, MovingAverageForecaster, VARForecaster
from models.neural import LSTMForecaster, GRUForecaster, TransformerForecaster
from models.ensemble import EnsembleForecaster
from services.data_service import DataService
from services.evaluation_service import EvaluationService

logger = logging.getLogger(__name__)


class ForecastService:
    """Service for managing forecasting operations"""

    def __init__(self, db, config):
        """
        Initialize forecast service

        Args:
            db: Database instance
            config: Configuration object
        """
        self.db = db
        self.config = config
        self.data_service = DataService(db)
        self.eval_service = EvaluationService()

    def train_and_evaluate_models(
        self,
        symbol: str,
        sequence_length: int = 60
    ) -> Dict:
        """
        Train all models and evaluate performance

        Args:
            symbol: Trading symbol
            sequence_length: Sequence length for neural models

        Returns:
            Dictionary with models and performance metrics
        """
        logger.info(f"Training models for {symbol}")

        # Get data
        df, curated_df = self.data_service.get_training_data(
            symbol,
            days=self.config.LOOKBACK_PERIOD
        )

        if df.empty:
            raise ValueError(f"No data available for {symbol}")

        # Prepare data
        close_prices = df['close'].values
        train_data, test_data = self.eval_service.split_train_test(
            close_prices,
            train_ratio=self.config.TRAIN_SPLIT
        )

        results = {}

        # Train traditional models
        results['arima'] = self._train_arima(train_data, test_data)
        results['ema'] = self._train_moving_average(train_data, test_data, 'ema')
        results['var'] = self._train_var(curated_df, test_data)

        # Train neural models
        results['lstm'] = self._train_lstm(close_prices, sequence_length)
        results['gru'] = self._train_gru(close_prices, sequence_length)
        results['transformer'] = self._train_transformer(close_prices, sequence_length)

        # Create ensemble
        results['ensemble'] = self._create_ensemble(results)

        # Save results to database
        self._save_model_metadata(symbol, results)

        return results

    def _train_arima(self, train_data, test_data):
        """Train ARIMA model"""
        try:
            model = ARIMAForecaster(order=(5, 1, 0))
            model.train(train_data)

            predictions = model.predict(steps=len(test_data))
            metrics = self.eval_service.calculate_all_metrics(test_data, predictions)

            return {'model': model, 'metrics': metrics}
        except Exception as e:
            logger.error(f"ARIMA training failed: {e}")
            return None

    def _train_moving_average(self, train_data, test_data, method='ema'):
        """Train Moving Average model"""
        try:
            model = MovingAverageForecaster(window=20, method=method)
            model.train(train_data)

            predictions = model.predict(steps=len(test_data))
            metrics = self.eval_service.calculate_all_metrics(test_data, predictions)

            return {'model': model, 'metrics': metrics}
        except Exception as e:
            logger.error(f"Moving Average training failed: {e}")
            return None

    def _train_var(self, curated_df, test_data):
        """Train VAR model"""
        try:
            # Select features for VAR
            features = ['close', 'volume', 'returns']
            available_features = [f for f in features if f in curated_df.columns]

            if len(available_features) < 2:
                logger.warning("Not enough features for VAR")
                return None

            var_data = curated_df[available_features].copy()
            split_idx = int(len(var_data) * self.config.TRAIN_SPLIT)
            train_var = var_data[:split_idx]

            model = VARForecaster(maxlags=10)
            model.train(train_var)

            predictions = model.predict(steps=len(test_data), target_col_idx=0)
            metrics = self.eval_service.calculate_all_metrics(test_data, predictions)

            return {'model': model, 'metrics': metrics}
        except Exception as e:
            logger.error(f"VAR training failed: {e}")
            return None

    def _train_lstm(self, data, sequence_length):
        """Train LSTM model"""
        try:
            # Prepare sequences
            X, y = self.data_service.prepare_sequences(
                data.reshape(-1, 1),
                sequence_length
            )

            # Split
            split_idx = int(len(X) * self.config.TRAIN_SPLIT)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Train
            model = LSTMForecaster(
                input_size=1,
                hidden_size=128,
                num_layers=2,
                epochs=self.config.EPOCHS,
                batch_size=self.config.BATCH_SIZE
            )
            model.train(X_train, y_train, X_test, y_test)

            predictions = model.predict(X_test)
            metrics = self.eval_service.calculate_all_metrics(y_test, predictions)

            return {'model': model, 'metrics': metrics}
        except Exception as e:
            logger.error(f"LSTM training failed: {e}")
            return None

    def _train_gru(self, data, sequence_length):
        """Train GRU model"""
        try:
            X, y = self.data_service.prepare_sequences(data.reshape(-1, 1), sequence_length)
            split_idx = int(len(X) * self.config.TRAIN_SPLIT)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            model = GRUForecaster(
                input_size=1,
                hidden_size=128,
                epochs=self.config.EPOCHS,
                batch_size=self.config.BATCH_SIZE
            )
            model.train(X_train, y_train, X_test, y_test)

            predictions = model.predict(X_test)
            metrics = self.eval_service.calculate_all_metrics(y_test, predictions)

            return {'model': model, 'metrics': metrics}
        except Exception as e:
            logger.error(f"GRU training failed: {e}")
            return None

    def _train_transformer(self, data, sequence_length):
        """Train Transformer model"""
        try:
            X, y = self.data_service.prepare_sequences(data.reshape(-1, 1), sequence_length)
            split_idx = int(len(X) * self.config.TRAIN_SPLIT)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            model = TransformerForecaster(
                input_size=1,
                d_model=128,
                nhead=4,
                num_layers=2,
                epochs=self.config.EPOCHS,
                batch_size=self.config.BATCH_SIZE
            )
            model.train(X_train, y_train, X_test, y_test)

            predictions = model.predict(X_test)
            metrics = self.eval_service.calculate_all_metrics(y_test, predictions)

            return {'model': model, 'metrics': metrics}
        except Exception as e:
            logger.error(f"Transformer training failed: {e}")
            return None

    def _create_ensemble(self, results):
        """Create ensemble from trained models"""
        try:
            models = []
            metrics_list = []

            for name, result in results.items():
                if result and 'model' in result:
                    models.append(result['model'])
                    metrics_list.append(result['metrics']['rmse'])

            if not models:
                return None

            ensemble = EnsembleForecaster(models)
            ensemble.calculate_weights_from_performance(metrics_list)

            return {
                'model': ensemble,
                'metrics': {'weights': ensemble.get_weights()}
            }
        except Exception as e:
            logger.error(f"Ensemble creation failed: {e}")
            return None

    def _save_model_metadata(self, symbol: str, results: Dict):
        """Save model metadata to database"""
        for name, result in results.items():
            if result and 'metrics' in result:
                metadata = {
                    'model_name': name,
                    'symbol': symbol,
                    'training_date': datetime.now(),
                    'parameters': {},
                    'performance': result['metrics']
                }
                self.db.insert_model_metadata(metadata)

    def generate_forecast(
        self,
        symbol: str,
        horizon_hours: int,
        model_name: str = 'ensemble'
    ) -> Dict:
        """
        Generate forecast for a symbol

        Args:
            symbol: Trading symbol
            horizon_hours: Forecast horizon in hours
            model_name: Name of model to use

        Returns:
            Forecast results dictionary
        """
        logger.info(f"Generating {horizon_hours}h forecast for {symbol} using {model_name}")

        # Implementation would load trained model and generate predictions
        # For brevity, returning a placeholder structure

        return {
            'symbol': symbol,
            'model': model_name,
            'forecast_horizon': f'{horizon_hours}h',
            'prediction_time': datetime.now(),
            'predictions': []
        }
