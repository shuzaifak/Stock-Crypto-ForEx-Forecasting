"""
Unit tests for forecasting models
"""
import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.traditional import ARIMAForecaster, MovingAverageForecaster
from models.neural import LSTMForecaster, GRUForecaster
from models.ensemble import EnsembleForecaster


class TestARIMA:
    """Test ARIMA model"""

    def test_initialization(self):
        model = ARIMAForecaster(order=(5, 1, 0))
        assert model.order == (5, 1, 0)
        assert model.name == 'arima'

    def test_training_and_prediction(self):
        # Generate sample data
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100)) + 100

        model = ARIMAForecaster(order=(2, 1, 0))
        model.train(data)

        # Test prediction
        predictions = model.predict(steps=10)
        assert len(predictions) == 10
        assert isinstance(predictions, np.ndarray)

    def test_prediction_with_intervals(self):
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100)) + 100

        model = ARIMAForecaster(order=(2, 1, 0))
        model.train(data)

        pred, lower, upper = model.predict_with_intervals(steps=10)
        assert len(pred) == 10
        assert len(lower) == 10
        assert len(upper) == 10
        assert np.all(lower <= pred)
        assert np.all(pred <= upper)


class TestMovingAverage:
    """Test Moving Average models"""

    def test_sma_initialization(self):
        model = MovingAverageForecaster(window=20, method='sma')
        assert model.window == 20
        assert model.method == 'sma'

    def test_ema_training_and_prediction(self):
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100)) + 100

        model = MovingAverageForecaster(window=10, method='ema')
        model.train(data)

        predictions = model.predict(steps=5)
        assert len(predictions) == 5


class TestLSTM:
    """Test LSTM model"""

    def test_initialization(self):
        model = LSTMForecaster(input_size=1, hidden_size=64, epochs=2)
        assert model.input_size == 1
        assert model.hidden_size == 64
        assert model.name == 'lstm'

    def test_training(self):
        np.random.seed(42)
        # Create sequence data
        X = np.random.randn(50, 10, 1)  # 50 samples, 10 timesteps, 1 feature
        y = np.random.randn(50)

        model = LSTMForecaster(input_size=1, hidden_size=32, epochs=2)
        history = model.train(X, y)

        assert 'train_loss' in history
        assert len(history['train_loss']) == 2

    def test_prediction(self):
        np.random.seed(42)
        X = np.random.randn(10, 10, 1)

        model = LSTMForecaster(input_size=1, hidden_size=32, epochs=1)

        # Train on dummy data
        X_train = np.random.randn(20, 10, 1)
        y_train = np.random.randn(20)
        model.train(X_train, y_train)

        predictions = model.predict(X)
        assert len(predictions) == 10


class TestGRU:
    """Test GRU model"""

    def test_initialization(self):
        model = GRUForecaster(input_size=1, hidden_size=64)
        assert model.input_size == 1
        assert model.name == 'gru'

    def test_training(self):
        np.random.seed(42)
        X = np.random.randn(50, 10, 1)
        y = np.random.randn(50)

        model = GRUForecaster(input_size=1, hidden_size=32, epochs=2)
        history = model.train(X, y)

        assert 'train_loss' in history


class TestEnsemble:
    """Test Ensemble model"""

    def test_initialization(self):
        models = []
        ensemble = EnsembleForecaster(models)
        assert ensemble.name == 'ensemble'

    def test_set_weights(self):
        model1 = MovingAverageForecaster(window=10, method='ema')
        model2 = MovingAverageForecaster(window=20, method='sma')

        # Train models
        data = np.random.randn(100)
        model1.train(data)
        model2.train(data)

        ensemble = EnsembleForecaster([model1, model2])
        ensemble.set_weights([0.6, 0.4])

        assert np.isclose(ensemble.weights.sum(), 1.0)

    def test_weight_calculation_from_performance(self):
        model1 = MovingAverageForecaster(window=10, method='ema')
        model2 = MovingAverageForecaster(window=20, method='sma')

        data = np.random.randn(100)
        model1.train(data)
        model2.train(data)

        ensemble = EnsembleForecaster([model1, model2])
        ensemble.calculate_weights_from_performance([10.0, 15.0])  # RMSE values

        assert np.isclose(ensemble.weights.sum(), 1.0)
        # Model with lower error should have higher weight
        assert ensemble.weights[0] > ensemble.weights[1]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
