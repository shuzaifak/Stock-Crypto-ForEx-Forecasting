# Financial Forecasting Application

A complete end-to-end FinTech application for forecasting stocks, cryptocurrencies, and ForEx instruments using machine learning.

## Architecture

### Components
1. **Frontend**: React-based web interface with interactive candlestick charts
2. **Backend**: Flask REST API for serving predictions and data
3. **Database**: MongoDB for storing historical data, curated datasets, and predictions
4. **ML Pipeline**: Python-based forecasting models (traditional + neural networks)

### System Design

```
┌─────────────────┐
│  React Frontend │
│  (Port 3000)    │
└────────┬────────┘
         │
         │ HTTP/REST
         │
┌────────▼────────┐
│   Flask API     │
│   (Port 5000)   │
└────────┬────────┘
         │
         ├──────────────┬──────────────┐
         │              │              │
┌────────▼────────┐ ┌──▼──────────┐  ┌▼─────────────┐
│    MongoDB      │ │  ML Models  │  │  Data        │
│  - Historical   │ │  - ARIMA    │  │  Collection  │
│  - Predictions  │ │  - VAR      │  │  (yfinance)  │
│  - Metadata     │ │  - LSTM     │  └──────────────┘
└─────────────────┘ │  - GRU      │
                    │  - Transform│
                    │  - Ensemble │
                    └─────────────┘
```

## Features

- **Multiple Financial Instruments**: Stocks, Cryptocurrencies, ForEx
- **Flexible Forecast Horizons**: 1hr, 3hrs, 24hrs, 72hrs
- **Hybrid Forecasting**: Combines traditional (ARIMA, Moving Averages, VAR) and neural (LSTM, GRU, Transformer) models
- **Ensemble Learning**: Weighted ensemble for improved accuracy
- **Interactive Visualization**: Candlestick charts with overlaid predictions
- **Performance Metrics**: RMSE, MAE, MAPE for model evaluation
- **Automated Updates**: Periodic data refresh and model retraining

## Technology Stack

### Backend
- Python 3.8+
- Flask (REST API)
- MongoDB (Database)
- PyTorch (Deep Learning)
- Statsmodels (Traditional Models)
- yfinance (Data Collection)

### Frontend
- React 18
- Plotly.js (Candlestick Charts)
- Axios (API Client)
- Material-UI (UI Components)

## Installation

### Prerequisites
- Python 3.8+
- Node.js 14+
- MongoDB 4.4+

### Backend Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your MongoDB connection string

# Initialize database
python backend/scripts/init_db.py

# Run data collection
python backend/scripts/collect_data.py

# Start Flask server
python backend/app.py
```

### Frontend Setup

```bash
cd frontend
npm install
npm start
```

## Project Structure

```
.
├── backend/
│   ├── app.py                 # Flask application
│   ├── config.py              # Configuration
│   ├── models/                # ML models
│   │   ├── traditional/
│   │   │   ├── arima.py
│   │   │   ├── moving_avg.py
│   │   │   └── var.py
│   │   ├── neural/
│   │   │   ├── lstm.py
│   │   │   ├── gru.py
│   │   │   └── transformer.py
│   │   └── ensemble.py
│   ├── database/
│   │   ├── mongodb.py
│   │   └── schema.py
│   ├── services/
│   │   ├── data_service.py
│   │   ├── forecast_service.py
│   │   └── evaluation_service.py
│   ├── routes/
│   │   └── api.py
│   └── tests/
│       ├── test_models.py
│       └── test_services.py
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Chart.jsx
│   │   │   ├── InstrumentSelector.jsx
│   │   │   └── ForecastPanel.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   └── App.js
│   └── package.json
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Database Schema

### Collections

#### 1. historical_data
```json
{
  "_id": ObjectId,
  "symbol": "BTC-USD",
  "timestamp": ISODate,
  "open": 45000.0,
  "high": 45500.0,
  "low": 44800.0,
  "close": 45200.0,
  "volume": 1234567890,
  "interval": "1h"
}
```

#### 2. predictions
```json
{
  "_id": ObjectId,
  "symbol": "BTC-USD",
  "model": "ensemble",
  "forecast_horizon": "24h",
  "prediction_time": ISODate,
  "predictions": [
    {
      "timestamp": ISODate,
      "predicted_close": 45300.0,
      "confidence_lower": 45000.0,
      "confidence_upper": 45600.0
    }
  ],
  "metrics": {
    "rmse": 123.45,
    "mae": 98.76,
    "mape": 0.0023
  }
}
```

#### 3. model_metadata
```json
{
  "_id": ObjectId,
  "model_name": "lstm",
  "symbol": "BTC-USD",
  "training_date": ISODate,
  "parameters": {},
  "performance": {
    "rmse": 150.0,
    "mae": 120.0,
    "mape": 0.0025
  }
}
```

## Forecasting Models

### Traditional Models
1. **ARIMA**: Auto-regressive Integrated Moving Average for univariate time series
2. **Moving Averages**: Simple and Exponential Moving Averages
3. **VAR**: Vector Auto-Regression for multivariate analysis

### Neural Models
1. **LSTM**: Long Short-Term Memory networks for sequence learning
2. **GRU**: Gated Recurrent Units for efficient sequence processing
3. **Transformer**: Attention-based model for complex patterns

### Ensemble
Weighted average of all models based on validation performance.

## API Endpoints

- `GET /api/instruments` - List available financial instruments
- `GET /api/historical/:symbol` - Get historical data
- `POST /api/forecast` - Generate forecast
  ```json
  {
    "symbol": "BTC-USD",
    "horizon": "24h"
  }
  ```
- `GET /api/models` - List model performance metrics

## Usage

1. **Select Instrument**: Choose from stocks (AAPL, GOOGL), crypto (BTC-USD, ETH-USD), or forex (EURUSD=X)
2. **Choose Horizon**: Select forecast period (1hr, 3hrs, 24hrs, 72hrs)
3. **View Forecast**: Interactive candlestick chart shows historical + predicted values
4. **Compare Models**: View performance metrics for different models

## Testing

```bash
# Run unit tests
pytest backend/tests/ -v

# Run with coverage
pytest backend/tests/ --cov=backend
```

## Performance Metrics

Models are evaluated using:
- **RMSE** (Root Mean Squared Error): Penalizes large errors
- **MAE** (Mean Absolute Error): Average prediction error
- **MAPE** (Mean Absolute Percentage Error): Percentage-based error

## Future Enhancements

- Real-time streaming predictions
- Multi-step ahead forecasting
- Sentiment analysis integration
- Portfolio optimization
- Mobile app

## License

MIT

## Author

Student ID: i222699
Course: NLP Assignment 02
