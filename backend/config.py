"""
Configuration settings for the Financial Forecasting Application
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Base configuration"""

    # Flask
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    DEBUG = os.getenv('FLASK_DEBUG', 'True') == 'True'

    # API
    API_HOST = os.getenv('API_HOST', '0.0.0.0')
    API_PORT = int(os.getenv('API_PORT', 5000))

    # MongoDB
    MONGODB_URI = os.getenv('MONGODB_URI', 'mongodb://localhost:27017/')
    MONGODB_DB = os.getenv('MONGODB_DB', 'financial_forecasting')

    # Data Collection
    DATA_UPDATE_INTERVAL = int(os.getenv('DATA_UPDATE_INTERVAL', 3600))
    LOOKBACK_PERIOD = int(os.getenv('LOOKBACK_PERIOD', 90))

    # Model Configuration
    MODEL_RETRAIN_INTERVAL = int(os.getenv('MODEL_RETRAIN_INTERVAL', 86400))
    SEQUENCE_LENGTH = int(os.getenv('SEQUENCE_LENGTH', 60))

    # Forecast Settings
    FORECAST_HORIZONS = [int(h) for h in os.getenv('FORECAST_HORIZONS', '1,3,24,72').split(',')]

    # Supported Instruments
    INSTRUMENTS = {
        'stocks': ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA'],
        'crypto': ['BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD'],
        'forex': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X']
    }

    # Model Parameters
    TRAIN_SPLIT = 0.8
    VALIDATION_SPLIT = 0.1
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.001

    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'saved')
    DATA_PATH = os.path.join(BASE_DIR, 'data')

    @staticmethod
    def init_app(app):
        """Initialize application"""
        os.makedirs(Config.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(Config.DATA_PATH, exist_ok=True)


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True


class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
