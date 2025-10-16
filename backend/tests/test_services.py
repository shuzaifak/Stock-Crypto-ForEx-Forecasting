"""
Unit tests for services
"""
import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.evaluation_service import EvaluationService


class TestEvaluationService:
    """Test evaluation service"""

    def test_calculate_rmse(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])

        rmse = EvaluationService.calculate_rmse(y_true, y_pred)
        assert rmse > 0
        assert isinstance(rmse, float)

    def test_calculate_mae(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])

        mae = EvaluationService.calculate_mae(y_true, y_pred)
        assert mae > 0
        assert isinstance(mae, float)

    def test_calculate_mape(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])

        mape = EvaluationService.calculate_mape(y_true, y_pred)
        assert mape > 0
        assert isinstance(mape, float)

    def test_calculate_r2(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # Perfect predictions

        r2 = EvaluationService.calculate_r2(y_true, y_pred)
        assert np.isclose(r2, 1.0)

    def test_calculate_all_metrics(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])

        metrics = EvaluationService.calculate_all_metrics(y_true, y_pred)

        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'mape' in metrics
        assert 'r2' in metrics

        for value in metrics.values():
            assert isinstance(value, float)

    def test_split_train_test(self):
        data = np.arange(100)

        train, test = EvaluationService.split_train_test(data, train_ratio=0.8)

        assert len(train) == 80
        assert len(test) == 20
        assert np.all(train == data[:80])
        assert np.all(test == data[80:])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
