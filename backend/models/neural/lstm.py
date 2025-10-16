"""
LSTM (Long Short-Term Memory) Model
Deep learning model for time series forecasting
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class LSTMModel(nn.Module):
    """LSTM neural network architecture"""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        """
        Initialize LSTM model

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor [batch_size, sequence_length, input_size]

        Returns:
            Output tensor
        """
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # LSTM forward
        out, _ = self.lstm(x, (h0, c0))

        # Take output from last time step
        out = out[:, -1, :]

        # Fully connected layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out


class LSTMForecaster:
    """LSTM forecasting model wrapper"""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50
    ):
        """
        Initialize LSTM forecaster

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
            batch_size: Batch size for training
            epochs: Number of training epochs
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.name = 'lstm'

        self._initialize_model()

    def _initialize_model(self):
        """Initialize the model"""
        self.model = LSTMModel(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> dict:
        """
        Train LSTM model

        Args:
            X_train: Training features [samples, sequence_length, features]
            y_train: Training targets [samples]
            X_val: Validation features (optional)
            y_val: Validation targets (optional)

        Returns:
            Training history dictionary
        """
        try:
            logger.info(f"Training LSTM model for {self.epochs} epochs")

            # Convert to tensors
            X_train_tensor = torch.FloatTensor(X_train).to(self.device)
            y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1).to(self.device)

            # Create data loader
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                shuffle=True
            )

            # Loss and optimizer
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate
            )

            # Training history
            history = {
                'train_loss': [],
                'val_loss': []
            }

            # Training loop
            for epoch in range(self.epochs):
                self.model.train()
                train_loss = 0.0

                for batch_X, batch_y in train_loader:
                    # Forward pass
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)

                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()

                train_loss /= len(train_loader)
                history['train_loss'].append(train_loss)

                # Validation
                if X_val is not None and y_val is not None:
                    val_loss = self._validate(X_val, y_val, criterion)
                    history['val_loss'].append(val_loss)

                    if (epoch + 1) % 10 == 0:
                        logger.info(
                            f"Epoch [{epoch+1}/{self.epochs}] "
                            f"Train Loss: {train_loss:.6f} "
                            f"Val Loss: {val_loss:.6f}"
                        )
                else:
                    if (epoch + 1) % 10 == 0:
                        logger.info(
                            f"Epoch [{epoch+1}/{self.epochs}] "
                            f"Train Loss: {train_loss:.6f}"
                        )

            logger.info("LSTM model training completed")
            return history

        except Exception as e:
            logger.error(f"Error training LSTM model: {e}")
            raise

    def _validate(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        criterion
    ) -> float:
        """
        Validate model

        Args:
            X_val: Validation features
            y_val: Validation targets
            criterion: Loss function

        Returns:
            Validation loss
        """
        self.model.eval()
        with torch.no_grad():
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1).to(self.device)

            outputs = self.model(X_val_tensor)
            val_loss = criterion(outputs, y_val_tensor).item()

        return val_loss

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions

        Args:
            X: Input features [samples, sequence_length, features]

        Returns:
            Array of predictions
        """
        try:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X).to(self.device)
                predictions = self.model(X_tensor)
                predictions = predictions.cpu().numpy().flatten()

            return predictions

        except Exception as e:
            logger.error(f"Error generating LSTM predictions: {e}")
            raise

    def predict_recursive(
        self,
        initial_sequence: np.ndarray,
        steps: int
    ) -> np.ndarray:
        """
        Generate multi-step forecasts recursively

        Args:
            initial_sequence: Initial sequence [sequence_length, features]
            steps: Number of steps to forecast

        Returns:
            Array of predictions
        """
        try:
            self.model.eval()
            predictions = []
            current_sequence = initial_sequence.copy()

            for _ in range(steps):
                # Predict next value
                with torch.no_grad():
                    X = torch.FloatTensor(current_sequence).unsqueeze(0).to(self.device)
                    pred = self.model(X).cpu().numpy()[0, 0]

                predictions.append(pred)

                # Update sequence (remove oldest, add prediction)
                new_row = np.zeros((1, current_sequence.shape[1]))
                new_row[0, 0] = pred  # Assuming target is first feature
                current_sequence = np.vstack([current_sequence[1:], new_row])

            return np.array(predictions)

        except Exception as e:
            logger.error(f"Error generating recursive LSTM predictions: {e}")
            raise

    def save(self, filepath: str):
        """
        Save model to file

        Args:
            filepath: Path to save model
        """
        try:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout
            }, filepath)
            logger.info(f"LSTM model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving LSTM model: {e}")
            raise

    def load(self, filepath: str):
        """
        Load model from file

        Args:
            filepath: Path to load model from
        """
        try:
            checkpoint = torch.load(filepath, map_location=self.device)

            self.input_size = checkpoint['input_size']
            self.hidden_size = checkpoint['hidden_size']
            self.num_layers = checkpoint['num_layers']
            self.dropout = checkpoint['dropout']

            self._initialize_model()
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()

            logger.info(f"LSTM model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading LSTM model: {e}")
            raise
