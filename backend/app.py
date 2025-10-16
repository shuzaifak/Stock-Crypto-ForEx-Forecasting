"""
Flask application for Financial Forecasting API
"""
from flask import Flask
from flask_cors import CORS
import logging
from datetime import datetime

from config import config
from database import MongoDB
from services import ForecastService
from routes import api, init_api

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_app(config_name='development'):
    """
    Create and configure Flask application

    Args:
        config_name: Configuration name (development/production)

    Returns:
        Flask application instance
    """
    app = Flask(__name__)

    # Load configuration
    app.config.from_object(config[config_name])
    config[config_name].init_app(app)

    # Enable CORS
    CORS(app)

    # Initialize database
    db = MongoDB(
        uri=app.config['MONGODB_URI'],
        db_name=app.config['MONGODB_DB']
    )

    # Initialize services
    forecast_service = ForecastService(db, app.config)

    # Initialize API routes
    init_api(db, app.config, forecast_service)
    app.register_blueprint(api, url_prefix='/api')

    # Store references
    app.db = db
    app.forecast_service = forecast_service

    logger.info("Application initialized successfully")

    return app


app = create_app()


@app.route('/')
def index():
    """Root endpoint"""
    return {
        'name': 'Financial Forecasting API',
        'version': '1.0.0',
        'status': 'running',
        'timestamp': datetime.now().isoformat()
    }


@app.route('/status')
def status():
    """Status endpoint"""
    return {
        'status': 'healthy',
        'database': 'connected',
        'models': 'ready',
        'timestamp': datetime.now().isoformat()
    }


if __name__ == '__main__':
    import os

    host = os.getenv('API_HOST', '0.0.0.0')
    port = int(os.getenv('API_PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'True') == 'True'

    logger.info(f"Starting Flask server on {host}:{port}")
    app.run(host=host, port=port, debug=debug)
