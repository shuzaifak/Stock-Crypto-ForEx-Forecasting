"""
Transformer Model for Time Series Forecasting
Attention-based model for capturing long-range dependencies
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    """Transformer architecture for time series"""

    def __init__(
        self,
        input_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super(TransformerModel, self).__init__()

        self.d_model = d_model

        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # Output layers
        self.fc1 = nn.Linear(d_model, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, src):
        # Project input
        src = self.input_projection(src) * math.sqrt(self.d_model)

        # Add positional encoding
        src = self.pos_encoder(src)

        # Transformer encoding
        output = self.transformer_encoder(src)

        # Take last time step
        output = output[:, -1, :]

        # Output layers
        output = self.fc1(output)
        output = self.relu(output)
        output = self.dropout(output)
        output = self.fc2(output)

        return output


class TransformerForecaster:
    """Transformer forecasting model wrapper"""

    def __init__(
        self,
        input_size: int = 1,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        learning_rate: float = 0.0001,
        batch_size: int = 32,
        epochs: int = 50
    ):
        self.input_size = input_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.name = 'transformer'

        self._initialize_model()

    def _initialize_model(self):
        self.model = TransformerModel(
            input_size=self.input_size,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
        ).to(self.device)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> dict:
        try:
            logger.info(f"Training Transformer model for {self.epochs} epochs")

            X_train_tensor = torch.FloatTensor(X_train).to(self.device)
            y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1).to(self.device)

            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

            history = {'train_loss': [], 'val_loss': []}

            for epoch in range(self.epochs):
                self.model.train()
                train_loss = 0.0

                for batch_X, batch_y in train_loader:
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()

                    train_loss += loss.item()

                train_loss /= len(train_loader)
                history['train_loss'].append(train_loss)

                if X_val is not None and y_val is not None:
                    val_loss = self._validate(X_val, y_val, criterion)
                    history['val_loss'].append(val_loss)

                    if (epoch + 1) % 10 == 0:
                        logger.info(f"Epoch [{epoch+1}/{self.epochs}] Train: {train_loss:.6f} Val: {val_loss:.6f}")
                else:
                    if (epoch + 1) % 10 == 0:
                        logger.info(f"Epoch [{epoch+1}/{self.epochs}] Train: {train_loss:.6f}")

            logger.info("Transformer model training completed")
            return history

        except Exception as e:
            logger.error(f"Error training Transformer model: {e}")
            raise

    def _validate(self, X_val: np.ndarray, y_val: np.ndarray, criterion) -> float:
        self.model.eval()
        with torch.no_grad():
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1).to(self.device)
            outputs = self.model(X_val_tensor)
            val_loss = criterion(outputs, y_val_tensor).item()
        return val_loss

    def predict(self, X: np.ndarray) -> np.ndarray:
        try:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X).to(self.device)
                predictions = self.model(X_tensor)
                predictions = predictions.cpu().numpy().flatten()
            return predictions
        except Exception as e:
            logger.error(f"Error generating Transformer predictions: {e}")
            raise

    def predict_recursive(self, initial_sequence: np.ndarray, steps: int) -> np.ndarray:
        try:
            self.model.eval()
            predictions = []
            current_sequence = initial_sequence.copy()

            for _ in range(steps):
                with torch.no_grad():
                    X = torch.FloatTensor(current_sequence).unsqueeze(0).to(self.device)
                    pred = self.model(X).cpu().numpy()[0, 0]

                predictions.append(pred)

                new_row = np.zeros((1, current_sequence.shape[1]))
                new_row[0, 0] = pred
                current_sequence = np.vstack([current_sequence[1:], new_row])

            return np.array(predictions)

        except Exception as e:
            logger.error(f"Error generating recursive Transformer predictions: {e}")
            raise

    def save(self, filepath: str):
        try:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'input_size': self.input_size,
                'd_model': self.d_model,
                'nhead': self.nhead,
                'num_layers': self.num_layers,
                'dim_feedforward': self.dim_feedforward,
                'dropout': self.dropout
            }, filepath)
            logger.info(f"Transformer model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving Transformer model: {e}")
            raise

    def load(self, filepath: str):
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            self.input_size = checkpoint['input_size']
            self.d_model = checkpoint['d_model']
            self.nhead = checkpoint['nhead']
            self.num_layers = checkpoint['num_layers']
            self.dim_feedforward = checkpoint['dim_feedforward']
            self.dropout = checkpoint['dropout']

            self._initialize_model()
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()

            logger.info(f"Transformer model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading Transformer model: {e}")
            raise
