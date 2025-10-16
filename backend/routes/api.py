"""
API routes for the financial forecasting application
"""
from flask import Blueprint, request, jsonify
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

api = Blueprint('api', __name__)


def init_api(db, config, forecast_service):
    """Initialize API with dependencies"""
    api.db = db
    api.config = config
    api.forecast_service = forecast_service


@api.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})


@api.route('/instruments', methods=['GET'])
def get_instruments():
    """Get list of available financial instruments"""
    try:
        from config import Config
        instruments = Config.INSTRUMENTS
        return jsonify({
            'success': True,
            'instruments': instruments
        })
    except Exception as e:
        logger.error(f"Error getting instruments: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@api.route('/historical/<symbol>', methods=['GET'])
def get_historical_data(symbol):
    """
    Get historical data for a symbol

    Query params:
        - days: Number of days (default: 30)
        - interval: Data interval (default: 1h)
    """
    try:
        days = int(request.args.get('days', 30))
        interval = request.args.get('interval', '1h')

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

        records = api.db.get_historical_data(symbol, start_date, end_date, interval)

        # Convert ObjectId to string for JSON serialization
        for record in records:
            record['_id'] = str(record['_id'])
            record['timestamp'] = record['timestamp'].isoformat()

        return jsonify({
            'success': True,
            'symbol': symbol,
            'data': records,
            'count': len(records)
        })

    except Exception as e:
        logger.error(f"Error getting historical data: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@api.route('/forecast', methods=['POST'])
def generate_forecast():
    """
    Generate forecast for a symbol

    Request body:
        {
            "symbol": "BTC-USD",
            "horizon": "24h",
            "model": "ensemble" (optional)
        }
    """
    try:
        data = request.get_json()

        if not data or 'symbol' not in data or 'horizon' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing required fields: symbol, horizon'
            }), 400

        symbol = data['symbol']
        horizon = data['horizon']
        model_name = data.get('model', 'ensemble')

        # Parse horizon (e.g., "24hrs" -> 24, "24h" -> 24, "1hr" -> 1)
        import re
        horizon_hours = int(re.sub(r'(hrs?|h)', '', horizon))

        # Check if we have a recent prediction
        latest_prediction = api.db.get_latest_prediction(symbol, model_name, horizon)

        # If prediction is less than 1 hour old, return it
        if latest_prediction and (datetime.now() - latest_prediction['prediction_time']).seconds < 3600:
            latest_prediction['_id'] = str(latest_prediction['_id'])
            latest_prediction['prediction_time'] = latest_prediction['prediction_time'].isoformat()

            for pred in latest_prediction['predictions']:
                pred['timestamp'] = pred['timestamp'].isoformat()

            return jsonify({
                'success': True,
                'cached': True,
                'forecast': latest_prediction
            })

        # Generate new forecast
        forecast_result = api.forecast_service.generate_forecast(
            symbol,
            horizon_hours,
            model_name
        )

        # In a complete implementation, save to database here

        return jsonify({
            'success': True,
            'cached': False,
            'forecast': forecast_result
        })

    except Exception as e:
        logger.error(f"Error generating forecast: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@api.route('/models', methods=['GET'])
def get_models():
    """Get performance metrics for all models"""
    try:
        symbol = request.args.get('symbol', 'BTC-USD')
        model_performance = api.db.get_all_model_performance(symbol)

        # Convert ObjectId and datetime to string
        for model in model_performance:
            model['_id'] = str(model['_id'])
            model['training_date'] = model['training_date'].isoformat()

        return jsonify({
            'success': True,
            'symbol': symbol,
            'models': model_performance
        })

    except Exception as e:
        logger.error(f"Error getting model performance: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@api.route('/train', methods=['POST'])
def train_models():
    """
    Train models for a symbol

    Request body:
        {
            "symbol": "BTC-USD"
        }
    """
    try:
        data = request.get_json()

        if not data or 'symbol' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing required field: symbol'
            }), 400

        symbol = data['symbol']

        # Train models (this can take a while)
        results = api.forecast_service.train_and_evaluate_models(symbol)

        return jsonify({
            'success': True,
            'message': f'Models trained successfully for {symbol}',
            'models_trained': list(results.keys())
        })

    except Exception as e:
        logger.error(f"Error training models: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@api.route('/update-data', methods=['POST'])
def update_data():
    """
    Update historical data for symbols

    Request body:
        {
            "symbols": ["BTC-USD", "ETH-USD"],
            "interval": "1h" (optional)
        }
    """
    try:
        data = request.get_json()

        if not data or 'symbols' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing required field: symbols'
            }), 400

        symbols = data['symbols']
        interval = data.get('interval', '1h')

        api.forecast_service.data_service.update_data(symbols, interval)

        return jsonify({
            'success': True,
            'message': f'Data updated for {len(symbols)} symbols'
        })

    except Exception as e:
        logger.error(f"Error updating data: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500
